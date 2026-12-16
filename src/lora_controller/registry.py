"""Adapter registry backed by a YAML config file.

Reads and writes go through ruamel.yaml round-trip mode so comments, key
order and quoting in the hand-maintained adapters.yaml survive programmatic
edits. Every change is validated in full before it replaces the file or the
in-memory registry, so a bad edit never leaves the controller half-updated.
"""

import io
import os
import re
import stat
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import YAMLError
from ruamel.yaml.scalarstring import DoubleQuotedScalarString, ScalarString

from .models import AdapterMeta

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_QUOTED_KEYS = {"description", "system_prompt", "prompt_template", "sha256"}


class RegistryError(ValueError):
    """Raised when registry content (file or a single entry) is invalid."""


class RegistryConflict(Exception):
    """Raised when a write precondition (expected path, create-only) fails."""


def _round_trip_yaml() -> YAML:
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml


def _styled(key: str, value, old):
    """Return ``value`` wrapped so ruamel emits it in the file's existing style.

    Args:
        key: AdapterMeta field name.
        value: New plain value from ``AdapterMeta.model_dump``.
        old: Existing value for this key in the document, if any.

    Returns:
        The value, possibly wrapped in a ruamel scalar/sequence type.
    """
    if isinstance(value, list):
        seq = CommentedSeq(value)
        seq.fa.set_flow_style()
        return seq
    if isinstance(value, str):
        if isinstance(old, ScalarString):
            return type(old)(value)
        if key in _QUOTED_KEYS:
            return DoubleQuotedScalarString(value)
    return value


class AdapterRegistry:
    """YAML-backed registry mapping adapter names to their metadata.

    The expected config structure is::

        adapters:
          sql_adapter:
            path: /path/to/adapter
            description: "Generates SQL from natural language"
            rank: 16
            base_model: meta-llama/Llama-3.2-3B-Instruct
            tags: [sql, code]

    Args:
        config_path: Path to the adapters YAML file.
        max_lora_rank: If set, non-passthrough adapters with a larger rank are
            rejected. Should match vLLM's ``--max-lora-rank``.

    Raises:
        FileNotFoundError: If the config file does not exist at startup.
        RegistryError: If the config file is invalid at startup.
    """

    def __init__(self, config_path: str | Path, max_lora_rank: int | None = None):
        self._path = Path(config_path)
        self._max_lora_rank = max_lora_rank
        self._lock = threading.RLock()
        self._adapters: dict[str, AdapterMeta] = self._validate_doc(self._read_doc())

    @property
    def path(self) -> Path:
        """Path of the backing YAML file."""
        return self._path

    @property
    def max_lora_rank(self) -> int | None:
        """Largest rank accepted for non-passthrough adapters, or None for no limit."""
        return self._max_lora_rank

    def _read_doc(self) -> CommentedMap:
        if not self._path.exists():
            raise FileNotFoundError(f"Adapter config not found: {self._path}")
        try:
            doc = _round_trip_yaml().load(self._path.read_text(encoding="utf-8"))
        except YAMLError as e:
            raise RegistryError(f"invalid YAML in {self._path}: {e}") from e
        if doc is None:
            return CommentedMap()
        if not isinstance(doc, Mapping):
            raise RegistryError(f"{self._path}: top level must be a mapping")
        return doc

    def _validate_doc(self, doc: Mapping) -> dict[str, AdapterMeta]:
        """Validate every entry under ``adapters`` and return the parsed registry.

        Args:
            doc: Parsed YAML document.

        Returns:
            Mapping of adapter name to validated metadata.

        Raises:
            RegistryError: If any entry is malformed or violates the rank limit.
        """
        raw = doc.get("adapters")
        if raw is None:
            return {}
        if not isinstance(raw, Mapping):
            raise RegistryError("'adapters' must be a mapping of name -> adapter")
        adapters: dict[str, AdapterMeta] = {}
        for name, entry in raw.items():
            if not isinstance(entry, Mapping):
                raise RegistryError(f"adapter '{name}': entry must be a mapping")
            try:
                meta = AdapterMeta.model_validate(dict(entry))
            except ValidationError as e:
                raise RegistryError(f"adapter '{name}': {e}") from e
            self.check_rank(str(name), meta)
            adapters[str(name)] = meta
        return adapters

    def check_rank(self, name: str, meta: AdapterMeta) -> None:
        """Reject a non-passthrough adapter whose rank exceeds ``max_lora_rank``.

        Args:
            name: Adapter name, used in the error message.
            meta: Adapter metadata to check.

        Raises:
            RegistryError: If the rank is above the configured limit.
        """
        if self._max_lora_rank is not None and not meta.passthrough and meta.rank > self._max_lora_rank:
            raise RegistryError(
                f"adapter '{name}': rank {meta.rank} exceeds max_lora_rank {self._max_lora_rank} "
                "(vLLM --max-lora-rank); it could never be loaded"
            )

    def _write_doc(self, doc: CommentedMap) -> dict[str, AdapterMeta]:
        """Validate the serialized document, then atomically replace the file.

        Args:
            doc: Round-trip document to persist.

        Returns:
            The validated registry parsed back from the serialized text.

        Raises:
            RegistryError: If the serialized document does not validate.
        """
        buf = io.StringIO()
        _round_trip_yaml().dump(doc, buf)
        text = buf.getvalue()
        adapters = self._validate_doc(YAML(typ="safe").load(text) or {})

        target = self._path.resolve()
        fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            if target.exists():
                os.chmod(tmp, stat.S_IMODE(target.stat().st_mode))
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return adapters

    def _check_expected_path(self, name: str, entry, expected_path: str | None) -> None:
        if expected_path is None or entry is None:
            return
        current = str(entry.get("path", "") or "")
        if current != expected_path:
            raise RegistryConflict(
                f"adapter '{name}' has path '{current}', expected '{expected_path}'"
            )

    def reload(self) -> int:
        """Re-read the YAML file, swapping the registry only if all of it validates.

        Returns:
            Number of adapters in the new registry.

        Raises:
            FileNotFoundError: If the config file is missing (registry unchanged).
            RegistryError: If the file is invalid (registry unchanged).
        """
        with self._lock:
            adapters = self._validate_doc(self._read_doc())
            self._adapters = adapters
            return len(adapters)

    def upsert(
        self,
        name: str,
        meta: AdapterMeta,
        expected_path: str | None = None,
        create_only: bool = False,
    ) -> AdapterMeta | None:
        """Create or replace an adapter entry and persist it to the YAML file.

        An existing entry is edited in place, so its comments and key order are
        kept; unknown keys on it are left untouched.

        Args:
            name: Adapter name.
            meta: New metadata for the adapter.
            expected_path: If set and the adapter exists, its current ``path``
                must equal this value.
            create_only: If True, fail when the adapter already exists.

        Returns:
            The previous metadata, or None if the adapter was created.

        Raises:
            RegistryError: If the name, entry, or resulting file is invalid.
            RegistryConflict: If a precondition fails.
        """
        if not _NAME_RE.match(name):
            raise RegistryError(
                f"invalid adapter name '{name}': use letters, digits, '.', '_' or '-' (max 128)"
            )
        self.check_rank(name, meta)
        with self._lock:
            doc = self._read_doc()
            adapters_node = doc.get("adapters")
            if adapters_node is None:
                adapters_node = CommentedMap()
                doc["adapters"] = adapters_node
            elif not isinstance(adapters_node, CommentedMap):
                raise RegistryError("'adapters' must be a mapping of name -> adapter")
            adapters_node.fa.set_block_style()

            existing = adapters_node.get(name)
            if existing is not None and create_only:
                raise RegistryConflict(f"adapter '{name}' already exists")
            self._check_expected_path(name, existing, expected_path)
            previous = self._adapters.get(name)

            data = meta.model_dump(exclude_defaults=True)
            if isinstance(existing, CommentedMap):
                for key in [k for k in existing if k in AdapterMeta.model_fields and k not in data]:
                    del existing[key]
                for key, value in data.items():
                    existing[key] = _styled(key, value, existing.get(key))
            else:
                entry = CommentedMap()
                for key, value in data.items():
                    entry[key] = _styled(key, value, None)
                is_new = existing is None
                adapters_node[name] = entry
                if is_new and len(adapters_node) > 1:
                    adapters_node.yaml_set_comment_before_after_key(name, before="\n", indent=2)

            self._adapters = self._write_doc(doc)
            return previous

    def delete(self, name: str, expected_path: str | None = None) -> AdapterMeta | None:
        """Remove an adapter entry and persist the change.

        Args:
            name: Adapter name to remove.
            expected_path: If set, the entry's current ``path`` must equal this value.

        Returns:
            The removed adapter's metadata as last loaded, or None if it was
            only present in the file (hand-edited since the last reload).

        Raises:
            KeyError: If the adapter is not registered.
            RegistryConflict: If the precondition fails.
            RegistryError: If the resulting file is invalid.
        """
        with self._lock:
            doc = self._read_doc()
            adapters_node = doc.get("adapters")
            if not isinstance(adapters_node, Mapping) or name not in adapters_node:
                raise KeyError(name)
            self._check_expected_path(name, adapters_node[name], expected_path)
            previous = self._adapters.get(name)
            del adapters_node[name]
            self._adapters = self._write_doc(doc)
            return previous

    def get(self, name: str) -> AdapterMeta | None:
        """Return metadata for an adapter, or None if not registered.

        Args:
            name: Adapter name as defined in the YAML config.

        Returns:
            AdapterMeta if found, None otherwise.
        """
        return self._adapters.get(name)

    def all(self) -> dict[str, AdapterMeta]:
        """Return a snapshot of all registered adapters."""
        return dict(self._adapters)

    def __contains__(self, name: str) -> bool:
        return name in self._adapters
