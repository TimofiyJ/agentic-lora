"""Builds the synthetic adapter fixtures in this directory (run ``python -m tests.fixtures.adapters.factory``).

Each case is a folder with ``adapter_config.json`` and a tiny safetensors file whose
header is hand-written; tensor data is zero bytes. ``bundled_lm_head`` is header-only:
it declares ~2.3 GiB of tensors (a dense ``lm_head`` and ``embed_tokens`` next to the
LoRA factors), and the fake Hub reports that size, so only the header is ever read.
"""

import json
import math
import struct
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DTYPE_BYTES = {"F16": 2, "BF16": 2, "F32": 4}
QWEN = "Qwen/Qwen2.5-7B-Instruct"
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"


def safetensors_bytes(tensors: dict[str, tuple[str, list[int]]], *, header_only: bool = False) -> bytes:
    """Serialise ``{name: (dtype, shape)}`` as safetensors with zeroed data.

    Args:
        tensors: Tensor declarations in file order.
        header_only: Omit the data section (for oversized declarations).

    Returns:
        File bytes.
    """
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        n = math.prod(shape) * DTYPE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + (b"" if header_only else b"\0" * offset)


def declared_size(data: bytes) -> int:
    """File size implied by a (possibly header-only) safetensors blob."""
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + n])
    return 8 + n + max(t["data_offsets"][1] for k, t in header.items() if k != "__metadata__")


def lora_tensors(
    r: int, layers: int, modules: dict[str, tuple[int, int]], dtype: str = "F16"
) -> dict[str, tuple[str, list[int]]]:
    """PEFT-style LoRA factor declarations.

    Args:
        r: Rank used in the shapes.
        layers: Number of decoder layers.
        modules: ``{module: (in_features, out_features)}``.
        dtype: Tensor dtype.

    Returns:
        ``{name: (dtype, shape)}``.
    """
    out: dict[str, tuple[str, list[int]]] = {}
    for layer in range(layers):
        for module, (fan_in, fan_out) in modules.items():
            parent = "mlp" if module in ("gate_proj", "up_proj", "down_proj") else "self_attn"
            stem = f"base_model.model.model.layers.{layer}.{parent}.{module}"
            out[f"{stem}.lora_A.weight"] = (dtype, [r, fan_in])
            out[f"{stem}.lora_B.weight"] = (dtype, [fan_out, r])
    return out


def config(base: str, r: int, targets: list[str] | str, **extra: Any) -> dict[str, Any]:
    """A PEFT ``adapter_config.json``."""
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base,
        "r": r,
        "lora_alpha": 2 * r,
        "lora_dropout": 0.05,
        "target_modules": targets,
        "bias": "none",
        "use_dora": False,
        "use_rslora": False,
        "modules_to_save": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "revision": None,
    }
    cfg.update(extra)
    return cfg


TINY = {"q_proj": (16, 16), "v_proj": (16, 16)}
LLAMA_8B = {
    "q_proj": (4096, 4096), "k_proj": (4096, 1024), "v_proj": (4096, 1024), "o_proj": (4096, 4096),
    "gate_proj": (4096, 14336), "up_proj": (4096, 14336), "down_proj": (14336, 4096),
}  # fmt: skip


def cases() -> dict[str, dict[str, bytes]]:
    """Every fixture case as ``{case: {filename: bytes}}``."""
    good = lora_tensors(4, 2, TINY)
    out: dict[str, dict[str, bytes]] = {}

    def case(name: str, cfg: dict[str, Any], weights: bytes | None, **extra: bytes) -> None:
        files = {"adapter_config.json": json.dumps(cfg, indent=2).encode()}
        if weights is not None:
            files["adapter_model.safetensors"] = weights
        files.update({k.replace("__", "."): val for k, val in extra.items()})
        out[name] = files

    case("good", config(QWEN, 4, ["q_proj", "v_proj"]), safetensors_bytes(good))
    case("unsloth_llama", config("unsloth/meta-llama-3.1-8b-instruct-bnb-4bit", 4, ["q_proj", "v_proj"]), safetensors_bytes(good))
    dora = dict(good)
    for layer in range(2):
        for module in TINY:
            parent = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            dora[f"{parent}.lora_magnitude_vector"] = ("F16", [16])
    case("dora", config(QWEN, 4, ["q_proj", "v_proj"], use_dora=True), safetensors_bytes(dora))
    mts = {**good, "base_model.model.lm_head.weight": ("F16", [32, 16])}
    case("modules_to_save", config(QWEN, 4, ["q_proj", "v_proj"], modules_to_save=["lm_head"]), safetensors_bytes(mts))
    bundled = {
        **lora_tensors(256, 8, LLAMA_8B, "BF16"),
        "base_model.model.lm_head.weight": ("BF16", [128256, 4096]),
        "base_model.model.model.embed_tokens.weight": ("BF16", [128256, 4096]),
    }
    case("bundled_lm_head", config(LLAMA, 256, list(LLAMA_8B)), safetensors_bytes(bundled, header_only=True))
    case("rank_mismatch", config(QWEN, 8, ["q_proj", "v_proj"]), safetensors_bytes(good))
    case("truncated", config(QWEN, 4, ["q_proj", "v_proj"]), struct.pack("<Q", 4096) + b'{"base_model.model.lay')
    case("pickle", config(QWEN, 4, ["q_proj", "v_proj"]), None, adapter_model__bin=b"\x80\x04\x95PK-pickle-not-loaded")
    case("vocab_change", config(QWEN, 4, ["q_proj", "v_proj"]), safetensors_bytes(good), added_tokens__json=b'{"<sql>": 151665}')
    return out


def write_all(root: Path = HERE) -> None:
    """Write every case below ``root``."""
    for name, files in cases().items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for filename, data in files.items():
            (folder / filename).write_bytes(data)


def load(name: str) -> dict[str, bytes]:
    """Read one case from disk as ``{filename: bytes}``."""
    folder = HERE / name
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


if __name__ == "__main__":
    write_all()
