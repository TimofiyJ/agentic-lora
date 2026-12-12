"""Resolve an adapter's weights to a local path that vLLM can load.

Adapters with a ``path`` are passed through unchanged. Adapters pinned to a
Hugging Face source (``hf_repo`` + ``revision`` + ``subfolder``) are downloaded
once into ``ADAPTERS_DIR`` and served from there. vLLM must be able to read
that directory at the same absolute path (same host or shared mount).
"""

import asyncio
from pathlib import Path

from huggingface_hub import snapshot_download

from .models import AdapterMeta

SourceKey = tuple[str, str | None, str | None]


class AdapterSourceError(RuntimeError):
    """Raised when a pinned Hugging Face source cannot be downloaded or is incomplete."""


class AdapterSourceResolver:
    """Downloads pinned HF adapter sources and caches their local paths.

    Args:
        adapters_dir: Directory that downloaded snapshots are stored under, as
            ``{adapters_dir}/{owner}/{repo}/{revision or 'main'}/{subfolder}``.
    """

    def __init__(self, adapters_dir: str | Path):
        self.adapters_dir = Path(adapters_dir).expanduser().resolve()
        self._cache: dict[SourceKey, str] = {}
        self._locks: dict[SourceKey, asyncio.Lock] = {}

    def local_dir(self, meta: AdapterMeta) -> Path:
        """Return the snapshot directory used for an adapter's HF source.

        Args:
            meta: Adapter metadata with ``hf_repo`` set.

        Returns:
            Absolute directory the repo snapshot is downloaded into.
        """
        revision = (meta.revision or "main").replace("/", "--")
        return self.adapters_dir / meta.hf_repo / revision

    async def resolve(self, meta: AdapterMeta) -> str:
        """Return the ``lora_path`` to send to vLLM, downloading if necessary.

        Args:
            meta: Adapter metadata.

        Returns:
            ``meta.path`` if set, otherwise the absolute local path of the
            downloaded snapshot including the subfolder.

        Raises:
            AdapterSourceError: If the download fails or the subfolder is missing.
        """
        if meta.path or not meta.hf_repo:
            return meta.path
        key: SourceKey = (meta.hf_repo, meta.revision, meta.subfolder)
        if key in self._cache:
            return self._cache[key]
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            if key in self._cache:
                return self._cache[key]
            local_dir = self.local_dir(meta)
            try:
                snapshot = await asyncio.to_thread(
                    snapshot_download,
                    repo_id=meta.hf_repo,
                    revision=meta.revision,
                    allow_patterns=[f"{meta.subfolder}/*"] if meta.subfolder else None,
                    local_dir=str(local_dir),
                )
            except Exception as e:
                raise AdapterSourceError(
                    f"download of {meta.hf_repo}@{meta.revision or 'main'} failed: {e}"
                ) from e
            target = Path(snapshot) / meta.subfolder if meta.subfolder else Path(snapshot)
            if not target.is_dir():
                raise AdapterSourceError(
                    f"subfolder '{meta.subfolder}' not found in {meta.hf_repo}@{meta.revision or 'main'}"
                )
            self._cache[key] = str(target.absolute())
            return self._cache[key]
