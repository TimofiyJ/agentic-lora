"""Resolve an adapter's weights to a local path that vLLM can load.

Adapters with a ``path`` are passed through unchanged. Adapters pinned to a
Hugging Face source (``hf_repo`` + ``revision`` + ``subfolder``) are downloaded
once into ``ADAPTERS_DIR`` and served from there. vLLM must be able to read
that directory at the same absolute path (same host or shared mount).

Only ``adapter_config.json`` and ``adapter_model.safetensors`` are fetched;
pickle-based weights (``*.bin``, ``*.pt``, ``*.pkl``), tokenizer files and
training artifacts are never downloaded. When the adapter pins a ``sha256``,
the safetensors file is verified after download and a mismatching copy is
deleted.
"""

import asyncio
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

try:
    from huggingface_hub.errors import RemoteEntryNotFoundError
except ImportError:
    from huggingface_hub.errors import EntryNotFoundError as RemoteEntryNotFoundError

from .models import AdapterMeta

SourceKey = tuple[str, str | None, str | None]

CONFIG_FILE = "adapter_config.json"
WEIGHTS_FILE = "adapter_model.safetensors"
_ALLOWED_FILES = (CONFIG_FILE, WEIGHTS_FILE)
_HASH_CHUNK = 8 * 1024 * 1024


class AdapterSourceError(RuntimeError):
    """Raised when a pinned Hugging Face source cannot be downloaded or verified.

    Args:
        code: Machine-readable reason (``download_failed``, ``missing_config``,
            ``no_safetensors``, ``subfolder_not_found`` or ``sha256_mismatch``).
        message: Human-readable detail.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ResolvedSource:
    """Local weights location for one adapter.

    Attributes:
        path: ``lora_path`` to send to vLLM.
        download_ms: Time spent fetching files from the Hub, or None when
            nothing was downloaded (local path or cache hit).
    """

    path: str
    download_ms: int | None = None


@dataclass(frozen=True)
class _Digest:
    size: int
    mtime_ns: int
    sha256: str


def _stat(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_size, st.st_mtime_ns


def _sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file, reading it in chunks.

    Args:
        path: File to hash.

    Returns:
        Lowercase hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


class AdapterSourceResolver:
    """Downloads pinned HF adapter sources and caches their local paths.

    Args:
        adapters_dir: Directory that downloaded snapshots are stored under, as
            ``{adapters_dir}/{owner}/{repo}/{revision or 'main'}/{subfolder}``.
        token: Hugging Face token passed explicitly to every download, or None
            to fall back to ``huggingface_hub``'s own lookup (process
            ``HF_TOKEN`` or a stored ``huggingface-cli login`` token).
    """

    def __init__(self, adapters_dir: str | Path, token: str | None = None):
        self.adapters_dir = Path(adapters_dir).expanduser().resolve()
        self._token = token
        self._paths: dict[SourceKey, Path] = {}
        self._digests: dict[SourceKey, _Digest] = {}
        self._locks: dict[SourceKey, asyncio.Lock] = {}

    def local_dir(self, meta: AdapterMeta) -> Path:
        """Return the snapshot directory used for an adapter's HF source.

        Args:
            meta: Adapter metadata with ``hf_repo`` set.

        Returns:
            Absolute directory the repo files are downloaded into.
        """
        revision = (meta.revision or "main").replace("/", "--")
        return self.adapters_dir / meta.hf_repo / revision

    async def resolve(self, meta: AdapterMeta) -> ResolvedSource:
        """Return the ``lora_path`` to send to vLLM, downloading if necessary.

        Args:
            meta: Adapter metadata.

        Returns:
            ``meta.path`` if set, otherwise the absolute local directory of the
            downloaded files (including the subfolder), with ``download_ms``
            set when files were fetched from the Hub.

        Raises:
            AdapterSourceError: If the download fails, the adapter has no
                config or safetensors weights, or the sha256 does not match.
        """
        if meta.path or not meta.hf_repo:
            return ResolvedSource(meta.path)
        key: SourceKey = (meta.hf_repo, meta.revision, meta.subfolder)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            download_ms = None
            target = self._paths.get(key)
            if target is None:
                target, download_ms = await asyncio.to_thread(self._download, meta)
                self._paths[key] = target
            if meta.sha256:
                await self._verify(key, meta, target)
            return ResolvedSource(str(target), download_ms)

    def _download(self, meta: AdapterMeta) -> tuple[Path, int | None]:
        """Fetch the adapter config and safetensors weights into the cache.

        Args:
            meta: Adapter metadata with ``hf_repo`` set.

        Returns:
            The local adapter directory and the download time in ms, or None
            if both files were already present and unchanged.

        Raises:
            AdapterSourceError: On download failure or missing files.
        """
        local_dir = self.local_dir(meta)
        target = local_dir / meta.subfolder if meta.subfolder else local_dir
        source = f"{meta.hf_repo}@{meta.revision or 'main'}" + (f"/{meta.subfolder}" if meta.subfolder else "")
        before = [_stat(target / name) for name in _ALLOWED_FILES]
        start = time.monotonic()
        for name in _ALLOWED_FILES:
            try:
                hf_hub_download(
                    repo_id=meta.hf_repo,
                    filename=name,
                    subfolder=meta.subfolder,
                    revision=meta.revision,
                    local_dir=str(local_dir),
                    token=self._token,
                )
            except RemoteEntryNotFoundError as e:
                if name == WEIGHTS_FILE:
                    raise AdapterSourceError(
                        "no_safetensors", f"adapter has no safetensors weights ({WEIGHTS_FILE} missing in {source})"
                    ) from e
                raise AdapterSourceError("missing_config", f"{CONFIG_FILE} not found in {source}") from e
            except Exception as e:
                raise AdapterSourceError("download_failed", f"download of {name} from {source} failed: {e}") from e
        elapsed = int((time.monotonic() - start) * 1000)
        if not target.is_dir():
            raise AdapterSourceError("subfolder_not_found", f"subfolder '{meta.subfolder}' not found in {source}")
        self._prune(target)
        changed = before != [_stat(target / name) for name in _ALLOWED_FILES]
        return target.absolute(), elapsed if changed else None

    @staticmethod
    def _prune(target: Path) -> None:
        """Remove stray files (e.g. from older full-subfolder downloads) next to the adapter files.

        Args:
            target: Adapter directory; subdirectories are left alone.
        """
        for entry in target.iterdir():
            if entry.is_file() and entry.name not in _ALLOWED_FILES:
                entry.unlink(missing_ok=True)

    async def _verify(self, key: SourceKey, meta: AdapterMeta, target: Path) -> None:
        """Check the cached safetensors file against ``meta.sha256``.

        The computed digest is cached per source and reused while the file's
        size and mtime are unchanged.

        Args:
            key: Source cache key.
            meta: Adapter metadata with ``sha256`` set.
            target: Local adapter directory.

        Raises:
            AdapterSourceError: ``sha256_mismatch`` after deleting the cached
                files, or ``no_safetensors`` if the weights file is gone.
        """
        weights = target / WEIGHTS_FILE
        stat = _stat(weights)
        if stat is None:
            self._paths.pop(key, None)
            raise AdapterSourceError("no_safetensors", f"adapter has no safetensors weights ({weights} missing)")
        cached = self._digests.get(key)
        if cached is None or (cached.size, cached.mtime_ns) != stat:
            cached = _Digest(*stat, sha256=await asyncio.to_thread(_sha256_file, weights))
            self._digests[key] = cached
        if cached.sha256 == meta.sha256:
            return
        self._paths.pop(key, None)
        self._digests.pop(key, None)
        for name in _ALLOWED_FILES:
            (target / name).unlink(missing_ok=True)
        raise AdapterSourceError(
            "sha256_mismatch",
            f"{meta.hf_repo}@{meta.revision or 'main'} {WEIGHTS_FILE} has sha256 {cached.sha256}, "
            f"expected {meta.sha256}; cached copy deleted",
        )
