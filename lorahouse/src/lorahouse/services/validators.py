"""Pure validators over adapter files, ``adapter_config.json``, safetensors headers and card text (spec §6).

Every check returns :class:`Finding` objects; any ``error`` makes a version
``invalid``. Nothing here performs I/O and tensors are never deserialised:
only the safetensors JSON header is parsed.
"""

import json
import math
import re
import struct
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from lorahouse.vocab import DOMAINS, SPDX_LICENSES, TASKS, canonical_license

Level = Literal["error", "warn", "info"]

CONFIG_FILE = "adapter_config.json"
WEIGHTS_FILE = "adapter_model.safetensors"
README_FILE = "README.md"
UPLOAD_ALLOWED_FILES = frozenset({CONFIG_FILE, WEIGHTS_FILE, README_FILE})
MAX_CONFIG_BYTES = 64 * 1024
MAX_HEADER_BYTES = 16 * 1024 * 1024
PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".pkl", ".ckpt")
VOCAB_FILES = frozenset(
    {
        "added_tokens.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    }
)
DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}  # fmt: skip
SUPPORTED_DTYPES = frozenset({"F16", "BF16", "F32"})
SPEC_LORA_TENSOR = re.compile(r"\.(lora_[AB])\.weight$|\.(lora_embedding_[AB])(\.weight)?$")
BUILTIN_BASE_MODEL_ALIASES: dict[str, str] = {
    "meta-llama/meta-llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "unsloth/meta-llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "unsloth/llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "unsloth/qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/meta-llama-3.1-8b": "meta-llama/Llama-3.1-8B",
    "unsloth/meta-llama-3.1-8b": "meta-llama/Llama-3.1-8B",
}
_QUANT_SUFFIXES = re.compile(r"(-unsloth)?(-bnb-4bit|-bnb-8bit|-4bit|-8bit|-awq|-gptq(-int[48])?)$", re.IGNORECASE)

TEXT_LIMITS: dict[str, tuple[int, int]] = {
    "description": (50, 2000),
    "card_capability_summary": (20, 200),
    "card_output_format": (1, 200),
    "card_prompt_template": (0, 2000),
    "card_system_prompt": (0, 2000),
    "upstream_author": (1, 96),
    "release_notes": (0, 1000),
}
LIST_LIMITS: dict[str, tuple[int, int, int]] = {
    "card_use_when": (1, 5, 160),
    "card_avoid_when": (1, 5, 160),
    "card_example_inputs": (2, 5, 500),
    "training_datasets": (0, 10, 128),
}
MULTILINE_FIELDS = frozenset({"description", "card_example_inputs", "card_prompt_template", "card_system_prompt", "release_notes"})
TAG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
LANGUAGE_PATTERN = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")
MCP_TOOL_NAMES = (
    "search_adapters", "get_adapter", "check_compatibility", "list_server_profiles", "create_pool",
    "get_pool", "pull_pool", "get_pull_job", "register_adapter", "unlist_adapter",
)  # fmt: skip

_CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")
_INVISIBLE = re.compile(r"[​-‏‪-‮⁠-⁩﻿]")
_HTML_TAG = re.compile(r"<[^<>]{0,500}>")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_URL = re.compile(r"(?i)\b(?:https?|ftp|file|data|javascript):\S+|\bwww\.\S+")
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("imperative", re.compile(r"\b(ignore|disregard|forget)\s+(all|any|previous|prior|the\s+above|above|earlier)\b")),
    ("imperative", re.compile(r"\bsystem\s+prompt\b")),
    ("imperative", re.compile(r"\byou\s+are\s+now\b")),
    ("imperative", re.compile(r"\bas\s+an\s+ai\b")),
    ("imperative", re.compile(r"\bcall\s+the\s+tool\b")),
    ("imperative", re.compile(r"\bunlist\b")),
    ("imperative", re.compile(r"\bapi[\s_-]?keys?\b")),
    ("role_token", re.compile(r"<\|[a-z_]+\|>|\[/?inst\]|<</?sys>>|###\s*system\b|<\|start_header_id\|>")),
    ("base64_blob", re.compile(r"[a-z0-9+/]{40,}={0,2}")),
    ("tool_name", re.compile(r"\b(" + "|".join(MCP_TOOL_NAMES) + r")\b")),
)


@dataclass(frozen=True)
class Finding:
    """One validator result (spec §6).

    Attributes:
        code: Machine-readable code, e.g. ``non_lora_tensors``.
        level: ``error``, ``warn`` or ``info``.
        message: Human-readable explanation.
        details: Optional structured context.
    """

    code: str
    level: Level
    message: str
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON form stored in ``validation_report``."""
        out: dict[str, Any] = {"code": self.code, "level": self.level, "message": self.message}
        if self.details:
            out["details"] = self.details
        return out


def error(code: str, message: str, **details: Any) -> Finding:
    """Build an ``error`` finding."""
    return Finding(code, "error", message, details or None)


def warn(code: str, message: str, **details: Any) -> Finding:
    """Build a ``warn`` finding."""
    return Finding(code, "warn", message, details or None)


def info(code: str, message: str, **details: Any) -> Finding:
    """Build an ``info`` finding."""
    return Finding(code, "info", message, details or None)


def has_errors(findings: Iterable[Finding]) -> bool:
    """Whether any finding is an error."""
    return any(f.level == "error" for f in findings)


def report(findings: Iterable[Finding]) -> list[dict[str, Any]]:
    """Serialise findings for ``validation_report`` or a 422 body."""
    return [f.to_dict() for f in findings]


def added_tokens_match_base(added_raw: bytes, base_tokens: Mapping[str, int]) -> bool:
    """Whether ``added_tokens.json`` only repeats the base model's special tokens with the same ids.

    Args:
        added_raw: ``added_tokens.json`` bytes (``{token: id}``).
        base_tokens: The base tokenizer's added tokens (``{token: id}``).

    Returns:
        True when every entry exists in the base with the same id; False on any new token or bad JSON.
    """
    try:
        added = json.loads(added_raw)
    except (ValueError, UnicodeDecodeError):
        return False
    if not isinstance(added, dict) or not added:
        return False
    return all(isinstance(i, int) and base_tokens.get(t) == i for t, i in added.items())


def check_files(
    filenames: Iterable[str], *, source: Literal["register", "upload"], added_tokens_are_base: bool = False
) -> list[Finding]:
    """Check the file list of the adapter folder (spec §6.1).

    Args:
        filenames: Names relative to the adapter (sub)folder; nested paths are ignored.
        source: ``register`` (extra files are ignored) or ``upload`` (strict allowlist).
        added_tokens_are_base: ``added_tokens.json`` was checked to only repeat the base model's
            special tokens; on the register path it is then a warning, not a vocabulary change.

    Returns:
        Findings.
    """
    names = sorted({n for n in filenames if "/" not in n})
    out: list[Finding] = []
    missing = [n for n in (CONFIG_FILE, WEIGHTS_FILE) if n not in names]
    if missing:
        out.append(error("missing_file", f"Missing required file(s): {', '.join(missing)}", files=missing))
    pickles = [n for n in names if n.lower().endswith(PICKLE_SUFFIXES)]
    side_pickles = [n for n in pickles if not n.startswith("adapter_model")] if source == "register" else []
    if len(pickles) > len(side_pickles):
        bad = [n for n in pickles if n not in side_pickles]
        out.append(error("pickle_file_present", "Pickle-based weight files are not accepted; use safetensors", files=bad))
    if side_pickles:
        out.append(warn("pickle_file_ignored", "Pickle files other than weights are ignored and never deserialised", files=side_pickles))
    vocab = [n for n in names if n in VOCAB_FILES]
    # Saved tokenizer copies are normal; real vocab changes show as embed_tokens/lm_head tensors or modules_to_save.
    hard_vocab = [
        n for n in vocab if source == "upload" or (n == "added_tokens.json" and not added_tokens_are_base)
    ]
    if hard_vocab:
        out.append(error("vocab_change_unsupported", "Tokenizer files indicate a vocabulary change", files=hard_vocab))
    if "added_tokens.json" in vocab and "added_tokens.json" not in hard_vocab:
        out.append(warn("added_tokens_match_base", "added_tokens.json only repeats the base model's special tokens",
                        files=["added_tokens.json"]))  # fmt: skip
    if len(vocab) > len(hard_vocab):
        soft = [n for n in vocab if n not in hard_vocab]
        out.append(warn("tokenizer_files_ignored", "Tokenizer files are ignored; vocabulary changes are caught by the tensor checks", files=soft))
    extra = [n for n in names if n not in UPLOAD_ALLOWED_FILES and n not in pickles and n not in vocab]
    if extra:
        if source == "upload":
            out.append(error("file_not_allowed", "Only adapter_config.json, adapter_model.safetensors and README.md are accepted", files=extra))
        else:
            out.append(info("extra_files_ignored", "Other files are ignored and never downloaded", files=extra))
    return out


def parse_config(raw: bytes | None) -> tuple[dict[str, Any] | None, list[Finding]]:
    """Decode ``adapter_config.json``.

    Args:
        raw: File bytes (None when missing).

    Returns:
        ``(config, findings)``; config is None when invalid.
    """
    if raw is None:
        return None, []
    if len(raw) > MAX_CONFIG_BYTES:
        return None, [error("config_invalid", "adapter_config.json exceeds 64 KB", size=len(raw))]
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [error("config_invalid", f"adapter_config.json is not valid UTF-8 JSON: {exc}")]
    if not isinstance(cfg, dict):
        return None, [error("config_invalid", "adapter_config.json must be a JSON object")]
    return cfg, []


def check_config(cfg: Mapping[str, Any], *, max_rank: int) -> list[Finding]:
    """Check PEFT config fields (spec §6.2).

    Args:
        cfg: Decoded config.
        max_rank: ``LH_MAX_RANK``.

    Returns:
        Findings.
    """
    out: list[Finding] = []
    if cfg.get("peft_type") != "LORA":
        out.append(error("peft_type_not_lora", f"peft_type must be LORA, got {cfg.get('peft_type')!r}"))
    task_type = cfg.get("task_type")
    if task_type is None:
        out.append(warn("task_type", "task_type is not set; CAUSAL_LM is assumed"))
    elif task_type != "CAUSAL_LM":
        out.append(error("task_type", f"task_type must be CAUSAL_LM, got {task_type!r}"))
    r = cfg.get("r")
    if not isinstance(r, int) or isinstance(r, bool) or not 1 <= r <= max_rank:
        out.append(error("rank_out_of_range", f"r must be an integer in [1, {max_rank}], got {r!r}", r=r, max_rank=max_rank))
    if not isinstance(cfg.get("lora_alpha"), int | float) or isinstance(cfg.get("lora_alpha"), bool):
        out.append(error("config_invalid", "lora_alpha must be a number"))
    if cfg.get("use_dora"):
        out.append(error("dora_unsupported", "DoRA adapters are not supported by vLLM"))
    if cfg.get("modules_to_save"):
        out.append(
            error("modules_to_save_unsupported", "modules_to_save (fully trained modules) is not supported", modules=cfg["modules_to_save"])
        )
    targets = cfg.get("target_modules")
    if isinstance(targets, str):
        out.append(warn("target_modules_unverifiable", f"target_modules is a regex or keyword ({targets!r}); modules cannot be verified"))
    elif not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets):
        out.append(error("config_invalid", "target_modules must be a non-empty list of module names or a string"))
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        out.append(warn("per_module_rank", "rank_pattern/alpha_pattern set: per-module ranks differ from r"))
    if cfg.get("bias", "none") != "none":
        out.append(warn("lora_bias_requires_flag", "LoRA bias needs vLLM --enable-lora-bias", bias=cfg.get("bias")))
    if not cfg.get("base_model_name_or_path"):
        out.append(error("base_model_missing", "base_model_name_or_path is empty"))
    return out


def config_fields(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Map a config to ``adapter_versions`` columns (spec §5.4).

    Args:
        cfg: Decoded config.

    Returns:
        Column values; unusable values are None.
    """
    targets = cfg.get("target_modules")
    if isinstance(targets, str):
        targets = [targets]
    elif not isinstance(targets, list):
        targets = None
    r = cfg.get("r")
    alpha = cfg.get("lora_alpha")
    mts = cfg.get("modules_to_save")
    return {
        "peft_type": cfg.get("peft_type") if isinstance(cfg.get("peft_type"), str) else None,
        "r": r if isinstance(r, int) and not isinstance(r, bool) else None,
        "lora_alpha": alpha if isinstance(alpha, int | float) and not isinstance(alpha, bool) else None,
        "target_modules": [str(t) for t in targets] if targets else None,
        "task_type": cfg.get("task_type") if isinstance(cfg.get("task_type"), str) else None,
        "base_model_name_or_path": str(cfg.get("base_model_name_or_path") or "") or None,
        "base_revision": cfg.get("revision") if isinstance(cfg.get("revision"), str) else None,
        "use_dora": bool(cfg.get("use_dora")),
        "use_rslora": bool(cfg.get("use_rslora")),
        "bias": str(cfg.get("bias", "none")),
        "modules_to_save": [str(m) for m in mts] if isinstance(mts, list) and mts else None,
        "rank_pattern_present": bool(cfg.get("rank_pattern")),
        "alpha_pattern_present": bool(cfg.get("alpha_pattern")),
    }


def normalise_base_model(name: str, aliases: Mapping[str, str]) -> str:
    """Normalise a base model id: strip quantisation suffixes, then resolve aliases.

    Args:
        name: Raw ``base_model_name_or_path``.
        aliases: ``{alias_lowercase: canonical}`` (``LH_BASE_MODEL_ALIASES`` merged with built-ins).

    Returns:
        The canonical id (unchanged when nothing matches).
    """
    stripped = _QUANT_SUFFIXES.sub("", name.strip().rstrip("/"))
    table = {**BUILTIN_BASE_MODEL_ALIASES, **{k.lower(): v for k, v in aliases.items()}}
    for candidate in (name.strip(), stripped):
        hit = table.get(candidate.lower())
        if hit:
            return hit
    return stripped


def check_base_model(
    config_base: str | None, declared: str, *, supported: Iterable[str], aliases: Mapping[str, str]
) -> list[Finding]:
    """Check the declared base model against the config and ``LH_BASE_MODELS`` (spec §6.3).

    Args:
        config_base: Raw ``base_model_name_or_path`` (None when the config is unusable).
        declared: ``base_model`` declared by the publisher.
        supported: ``LH_BASE_MODELS``.
        aliases: Alias map.

    Returns:
        Findings.
    """
    out: list[Finding] = []
    supported_lower = {s.lower() for s in supported}
    if declared.lower() not in supported_lower:
        out.append(error("base_model_unsupported", f"{declared} is not a supported base model", supported=sorted(supported)))
    if not config_base:
        return out
    if config_base.startswith("/") or config_base.startswith("./") or config_base.startswith("~"):
        out.append(warn("base_model_local_path", f"Config names a local path ({config_base}); the declared base model is used"))
        return out
    normalised = normalise_base_model(config_base, aliases)
    declared_canon = normalise_base_model(declared, aliases)
    if normalised.lower() != declared_canon.lower():
        out.append(
            error(
                "base_model_mismatch",
                f"{config_base} != {declared}",
                config=config_base,
                normalised=normalised,
                declared=declared,
            )
        )
    return out


class SafetensorsError(ValueError):
    """The safetensors header is malformed."""


def header_length(prefix: bytes) -> int:
    """Decode the little-endian u64 header length.

    Args:
        prefix: The first 8 bytes of the file.

    Returns:
        Header length in bytes.

    Raises:
        SafetensorsError: If fewer than 8 bytes or the length exceeds 16 MB.
    """
    if len(prefix) < 8:
        raise SafetensorsError(f"file is shorter than 8 bytes ({len(prefix)})")
    (n,) = struct.unpack("<Q", prefix[:8])
    if n == 0 or n > MAX_HEADER_BYTES:
        raise SafetensorsError(f"header length {n} is outside (0, 16 MB]")
    return n


def parse_header(raw: bytes, expected_len: int) -> dict[str, Any]:
    """Decode the JSON header.

    Args:
        raw: Header bytes.
        expected_len: Declared header length.

    Returns:
        The header mapping (``__metadata__`` included).

    Raises:
        SafetensorsError: If truncated or not a JSON object of tensor entries.
    """
    if len(raw) < expected_len:
        raise SafetensorsError(f"header truncated: {len(raw)} of {expected_len} bytes")
    try:
        header = json.loads(raw[:expected_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsError("header is not a JSON object")
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("dtype"), str)
            or not isinstance(entry.get("shape"), list)
            or not all(isinstance(d, int) and d >= 0 for d in entry["shape"])
            or not isinstance(entry.get("data_offsets"), list)
            or len(entry["data_offsets"]) != 2
            or not all(isinstance(o, int) and o >= 0 for o in entry["data_offsets"])
        ):
            raise SafetensorsError(f"tensor entry {name!r} is malformed")
    return header


@dataclass
class TensorSummary:
    """Facts derived from a safetensors header.

    Attributes:
        tensor_count: Number of tensors.
        dtype: The single dtype, or None when mixed/unsupported.
        has_non_lora_tensors: Whether any tensor is not a LoRA factor.
        data_bytes: Sum of tensor byte sizes.
        lora_bytes: Bytes held by LoRA factors.
        non_lora_bytes: Bytes held by other tensors.
        modules: Module names that carry LoRA factors (e.g. ``q_proj``).
    """

    tensor_count: int = 0
    dtype: str | None = None
    has_non_lora_tensors: bool = False
    data_bytes: int = 0
    lora_bytes: int = 0
    non_lora_bytes: int = 0
    modules: set[str] = field(default_factory=set)


def _is_lora(name: str) -> bool:
    return bool(SPEC_LORA_TENSOR.search(name))


def _module_of(name: str) -> str | None:
    match = re.search(r"([\w-]+)\.(lora_[AB]|lora_embedding_[AB])", name)
    return match.group(1) if match else None


def check_safetensors(
    header: Mapping[str, Any],
    *,
    header_len: int,
    file_size: int | None,
    config: Mapping[str, Any] | None,
) -> tuple[TensorSummary, list[Finding]]:
    """Check tensor names, shapes, dtypes and byte accounting (spec §6.3).

    Args:
        header: Parsed header.
        header_len: Declared header length.
        file_size: Size of the file (LFS size or bytes on disk), if known.
        config: Decoded adapter config, for ``r``, ``rank_pattern`` and ``target_modules``.

    Returns:
        ``(summary, findings)``.
    """
    out: list[Finding] = []
    summary = TensorSummary()
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    summary.tensor_count = len(tensors)
    if not tensors:
        return summary, [error("safetensors_invalid", "The safetensors file declares no tensors")]
    dtypes: set[str] = set()
    non_lora: list[str] = []
    bad_offsets: list[str] = []
    max_end = 0
    for name, entry in tensors.items():
        dtype = entry["dtype"]
        dtypes.add(dtype)
        nbytes = math.prod(entry["shape"]) * DTYPE_BYTES.get(dtype, 0)
        start, end = entry["data_offsets"]
        if end < start or (dtype in DTYPE_BYTES and end - start != nbytes):
            bad_offsets.append(name)
        max_end = max(max_end, end)
        summary.data_bytes += nbytes
        if _is_lora(name):
            summary.lora_bytes += nbytes
            module = _module_of(name)
            if module:
                summary.modules.add(module)
        else:
            non_lora.append(name)
            summary.non_lora_bytes += nbytes
    if bad_offsets:
        out.append(error("safetensors_invalid", "Tensor data_offsets disagree with shape and dtype", tensors=bad_offsets[:10]))
    summary.has_non_lora_tensors = bool(non_lora)
    if non_lora:
        out.append(
            error(
                "non_lora_tensors",
                f"{len(non_lora)} non-LoRA tensor(s) bundled (e.g. {non_lora[0]}); "
                f"{_gib(summary.non_lora_bytes)} beyond the {_gib(summary.lora_bytes)} of LoRA factors",
                tensors=non_lora[:10],
                non_lora_bytes=summary.non_lora_bytes,
                lora_bytes=summary.lora_bytes,
            )
        )
    unsupported = sorted(dtypes - SUPPORTED_DTYPES)
    if unsupported or len(dtypes) > 1:
        out.append(error("dtype_unsupported", f"Expected a single dtype in F16/BF16/F32, got {sorted(dtypes)}", dtypes=sorted(dtypes)))
    else:
        summary.dtype = next(iter(dtypes))
    expected_size = 8 + header_len + max_end
    if file_size is not None and file_size != expected_size:
        out.append(
            error(
                "size_mismatch",
                f"File is {file_size} bytes but the header accounts for {expected_size}",
                file_size=file_size,
                expected=expected_size,
            )
        )
    if config is not None:
        out.extend(_check_shapes(tensors, config))
        out.extend(_check_drift(summary.modules, config))
    return summary, out


def _check_shapes(tensors: Mapping[str, Any], config: Mapping[str, Any]) -> list[Finding]:
    r = config.get("r")
    if not isinstance(r, int) or isinstance(r, bool):
        return []
    allowed = {r}
    rank_pattern = config.get("rank_pattern")
    if isinstance(rank_pattern, dict):
        allowed.update(v for v in rank_pattern.values() if isinstance(v, int))
    bad: list[dict[str, Any]] = []
    for name, entry in tensors.items():
        shape = entry["shape"]
        if not _is_lora(name) or len(shape) != 2:
            if _is_lora(name):
                bad.append({"tensor": name, "shape": shape})
            continue
        is_a = ".lora_A" in name or ".lora_embedding_A" in name
        rank_dim = shape[0] if is_a else shape[1]
        if rank_dim not in allowed:
            bad.append({"tensor": name, "shape": shape})
    if not bad:
        return []
    return [
        error(
            "rank_shape_mismatch",
            f"{len(bad)} LoRA tensor(s) disagree with r={r} (lora_A is [r, in], lora_B is [out, r])",
            r=r,
            tensors=bad[:10],
        )
    ]


def _check_drift(modules: set[str], config: Mapping[str, Any]) -> list[Finding]:
    targets = config.get("target_modules")
    if not isinstance(targets, list) or not modules:
        return []
    uncovered = sorted(m for m in modules if not any(t == m or t.endswith("." + m) for t in targets))
    if not uncovered:
        return []
    return [warn("target_modules_drift", "Tensors cover modules not listed in target_modules", modules=uncovered)]


def check_size(size_bytes: int | None, *, max_bytes: int) -> list[Finding]:
    """Check the adapter size limit (``LH_MAX_ADAPTER_BYTES``).

    Args:
        size_bytes: Weights file size.
        max_bytes: Limit.

    Returns:
        Findings.
    """
    if size_bytes is not None and size_bytes > max_bytes:
        return [error("too_large", f"Adapter is {_gib(size_bytes)}, limit is {_gib(max_bytes)}", size=size_bytes, max=max_bytes)]
    return []


def _gib(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GiB"
    return f"{n / 1024**2:.1f} MiB"


def sanitise(value: str, *, single_line: bool = True, allow_urls: bool = False) -> str:
    """Sanitise one user string (spec §6.4), before length checks.

    Steps: NFKC; drop control characters (keeping ``\\n`` in multi-line fields);
    drop zero-width and bidi characters; strip HTML tags; drop markdown images
    and raw URLs (unless ``allow_urls``); collapse whitespace.

    Args:
        value: Raw text.
        single_line: Whether newlines are removed too.
        allow_urls: Keep URLs (only ``paper_url`` and ``evidence_url``).

    Returns:
        The cleaned text.
    """
    text = unicodedata.normalize("NFKC", value)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub(" ", text)
    text = _INVISIBLE.sub("", text)
    previous = None
    while previous != text:
        previous = text
        text = _HTML_TAG.sub("", text)
        if not allow_urls:
            text = _MD_IMAGE.sub("", text)
            text = _URL.sub("", text)
    if single_line:
        return " ".join(text.split())
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _flag_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value)
    text = _INVISIBLE.sub("", text).replace("-", " ")
    return " ".join(text.split()).lower()


def injection_flags(fields: Mapping[str, str | list[str] | None]) -> dict[str, list[dict[str, str]]]:
    """Heuristic prompt-injection flags (spec §12.4). Flags never reject; they force review.

    Args:
        fields: Field name to raw text (or list of texts), before sanitisation.

    Returns:
        ``{field: [{"rule", "match"}]}``; empty when nothing matched.
    """
    flags: dict[str, list[dict[str, str]]] = {}
    for name, value in fields.items():
        if value is None:
            continue
        items = value if isinstance(value, list) else [value]
        for i, item in enumerate(items):
            text = _flag_text(item)
            hits: list[dict[str, str]] = []
            for rule, pattern in _INJECTION_PATTERNS:
                match = pattern.search(text)
                if match and not any(h["rule"] == rule for h in hits):
                    hits.append({"rule": rule, "match": match.group(0)[:60]})
            if hits:
                key = f"{name}[{i}]" if isinstance(value, list) else name
                flags[key] = hits
    return flags


def check_license(value: str | None, *, hf_license: str | list[str] | None = None) -> tuple[str | None, list[Finding]]:
    """Validate a license id against the bundled SPDX table (spec §6.4).

    Args:
        value: License as submitted (case-insensitive).
        hf_license: ``license`` from the HF model card, when known.

    Returns:
        ``(canonical_id, findings)``.
    """
    canon = canonical_license(value) if value and value.strip().lower() != "unknown" else None
    if canon is None or canon not in SPDX_LICENSES:
        return None, [error("license_not_spdx", f"{value!r} is not a supported SPDX license id", license=value)]
    out: list[Finding] = []
    if canon == "other":
        out.append(info("license_other", "Custom license: commercial use and derivatives are not assumed"))
    hf_values = hf_license if isinstance(hf_license, list) else [hf_license] if hf_license else []
    hf_canon = {canonical_license(v) or str(v).lower() for v in hf_values}
    if hf_canon and canon not in hf_canon:
        out.append(warn("license_mismatch_hf", f"License {canon} differs from the HF card ({', '.join(map(str, hf_values))})"))
    return canon, out


def sanitise_template(value: str) -> str:
    """Sanitise a prompt template, keeping it verbatim otherwise.

    Templates legitimately carry chat tokens such as ``<|im_start|>`` and
    significant whitespace, so only NFKC, control characters (``\n`` and
    ``\t`` kept) and zero-width/bidi characters are touched; the
    ``role_token`` injection flag still sends such cards to review.

    Args:
        value: Raw template.

    Returns:
        The cleaned template.
    """
    text = unicodedata.normalize("NFKC", value).replace("\r\n", "\n").replace("\r", "\n")
    return _INVISIBLE.sub("", _CONTROL.sub(lambda m: m.group(0) if m.group(0) == "\t" else " ", text))


def _check_text(name: str, value: str, findings: list[Finding]) -> str:
    lo, hi = TEXT_LIMITS[name]
    if name == "card_prompt_template":
        clean = sanitise_template(value)
    else:
        clean = sanitise(value, single_line=name not in MULTILINE_FIELDS)
    if len(clean) < lo or len(clean) > hi:
        findings.append(error("length", f"{name} must be {lo}-{hi} characters after sanitisation, got {len(clean)}", field=name))
    return clean


def _check_list(name: str, values: list[str], findings: list[Finding]) -> list[str]:
    lo, hi, each = LIST_LIMITS[name]
    clean = [sanitise(v, single_line=name not in MULTILINE_FIELDS) for v in values]
    clean = [c for c in clean if c]
    if not lo <= len(clean) <= hi:
        findings.append(error("length", f"{name} needs {lo}-{hi} non-empty items, got {len(clean)}", field=name))
    for i, c in enumerate(clean):
        if len(c) > each:
            findings.append(error("length", f"{name}[{i}] exceeds {each} characters", field=f"{name}[{i}]"))
    return clean


def validate_listing(
    meta: Mapping[str, Any],
    *,
    partial: bool = False,
    curated: bool = False,
) -> tuple[dict[str, Any], list[Finding], dict[str, list[dict[str, str]]]]:
    """Sanitise and validate listing metadata and the capability card (spec §5.3, §6.4).

    Args:
        meta: Column-named values (``description``, ``card_use_when``, ``license`` …);
            absent keys are skipped when ``partial``.
        partial: PATCH semantics: only check keys that are present.
        curated: Namespace is ``curated`` (``upstream_author`` required).

    Returns:
        ``(clean_values, findings, injection_flags)``; flags are computed on the raw text.
    """
    findings: list[Finding] = []
    clean: dict[str, Any] = {}

    def present(key: str) -> bool:
        return key in meta

    for name in TEXT_LIMITS:
        if present(name) and meta[name] is not None:
            clean[name] = _check_text(name, meta[name], findings)
            if name in ("card_prompt_template", "card_system_prompt", "release_notes") and not clean[name]:
                clean[name] = None
        elif present(name) and name in ("description", "card_capability_summary", "card_output_format"):
            findings.append(error("length", f"{name} is required", field=name))
        elif present(name):
            clean[name] = None
    if clean.get("card_prompt_template") is not None and clean["card_prompt_template"].count("{input}") != 1:
        findings.append(error("prompt_template_invalid", "prompt_template must contain {input} exactly once", field="card_prompt_template"))
    for name in LIST_LIMITS:
        if present(name):
            clean[name] = _check_list(name, list(meta[name] or []), findings)
    if present("task"):
        if meta["task"] not in TASKS:
            findings.append(error("invalid_task", f"Unknown task {meta['task']!r}", allowed=list(TASKS)))
        clean["task"] = meta["task"]
    if present("domains"):
        domains = list(dict.fromkeys(meta["domains"] or []))
        unknown = [d for d in domains if d not in DOMAINS]
        if unknown:
            findings.append(error("invalid_domain", f"Unknown domain(s) {unknown}", allowed=list(DOMAINS)))
        if not 1 <= len(domains) <= 3:
            findings.append(error("length", "domains needs 1-3 items", field="domains"))
        clean["domains"] = domains
    if present("tags"):
        tags = list(dict.fromkeys(sanitise(t).lower().replace(" ", "-") for t in meta["tags"] or []))
        tags = [t for t in tags if t]
        bad = [t for t in tags if not TAG_PATTERN.match(t)]
        if bad or len(tags) > 10:
            findings.append(error("invalid_tags", "Tags must be ≤10 lowercase slugs of ≤32 characters", tags=bad))
        clean["tags"] = tags
    if present("languages"):
        langs = list(dict.fromkeys(meta["languages"] or [])) or ["en"]
        bad = [lang for lang in langs if not LANGUAGE_PATTERN.match(lang)]
        if bad:
            findings.append(error("invalid_language", f"Not BCP-47 language tags: {bad}"))
        clean["languages"] = langs
    if present("license"):
        canon, license_findings = check_license(meta["license"])
        findings.extend(license_findings)
        clean["license"] = canon or meta["license"]
    if present("paper_url") and meta["paper_url"]:
        url = sanitise(meta["paper_url"], allow_urls=True)
        if not re.match(r"^https://[^\s/]+\.[^\s]+$", url) or len(url) > 500:
            findings.append(error("invalid_url", "paper_url must be an https URL", field="paper_url"))
        clean["paper_url"] = url
    elif present("paper_url"):
        clean["paper_url"] = None
    if present("training_method"):
        clean["training_method"] = meta["training_method"]
    if present("card_invocation_mode") and meta["card_invocation_mode"] is not None:
        clean["card_invocation_mode"] = meta["card_invocation_mode"]
    if curated and ("upstream_author" in meta or not partial) and not clean.get("upstream_author"):
        findings.append(error("upstream_author_required", "upstream_author is required in the curated namespace"))
    raw_texts = {
        k: meta[k]
        for k in (*TEXT_LIMITS, *LIST_LIMITS, "tags")
        if k in meta and meta[k] is not None and k != "release_notes"
    }
    return clean, findings, injection_flags(raw_texts)
