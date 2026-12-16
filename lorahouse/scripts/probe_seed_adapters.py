"""Probe draft Adaptive Minds adapters on a live vLLM and record behaviour against the base model.

Runs on the GPU box. For each ``card: draft`` entry in the seed YAML it downloads the
adapter folder at the pinned revision, loads it into vLLM as ``probe_<name>``, runs the
card's example inputs plus one off-domain prompt on the adapter and on the base model
(temperature 0), unloads it, and writes one JSON file per adapter to ``--out``.

Only adapters named ``probe_*`` are ever loaded or unloaded, and at most ``--concurrency``
(default 2) are resident at once, so other vLLM users are not disturbed.

Usage:
    .venv/bin/python scripts/probe_seed_adapters.py [--only bash_v2,cron_gen] [--prompts extra.json]
"""

import argparse
import asyncio
import difflib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

SEED = Path(__file__).resolve().parents[1] / "src/lorahouse/seed/adaptive_minds.yaml"
HF_BIN = "/root/vllm-venv/bin/hf"
TOKEN_FILE = Path("/root/secrets/hf_token")
OFF_DOMAIN = "Write a two-sentence friendly email inviting a colleague to lunch on Friday."
KNOWN_INVALID = {"qwen25_pii", "qwen25-smiles-cpt"}
MAX_RANK = 64


def slug(folder: str) -> str:
    """Return a vLLM-safe probe name for a folder.

    Args:
        folder: Folder name under ``qwen2.5-7b/``.

    Returns:
        ``probe_<sanitised folder>``.
    """
    return "probe_" + re.sub(r"[^a-z0-9]+", "_", folder.lower()).strip("_")


def download(repo: str, revision: str, subfolder: str, dest: Path) -> Path:
    """Download config, weights and README of one subfolder with the hf CLI.

    Args:
        repo: HF repo id.
        revision: Pinned commit.
        subfolder: Path inside the repo.
        dest: Local directory root.

    Returns:
        The local adapter directory.

    Raises:
        RuntimeError: If the download fails.
    """
    env = dict(os.environ)
    if TOKEN_FILE.exists():
        env["HF_TOKEN"] = TOKEN_FILE.read_text().strip()
    cmd = [HF_BIN, "download", repo, "--revision", revision, "--local-dir", str(dest)]
    for f in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
        cmd += ["--include", f"{subfolder}/{f}"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-500:])
    return dest / subfolder


async def chat(client: httpx.AsyncClient, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    """Run one chat completion at temperature 0.

    Args:
        client: HTTP client bound to vLLM.
        model: Served model or adapter name.
        prompt: User message.
        max_tokens: Generation cap.

    Returns:
        ``{"text", "finish_reason", "latency_s"}`` or ``{"error"}``.
    """
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens}
    t0 = time.monotonic()
    try:
        r = await client.post("/v1/chat/completions", json=body)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        return {"text": choice["message"]["content"], "finish_reason": choice["finish_reason"],
                "latency_s": round(time.monotonic() - t0, 2)}  # fmt: skip
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}


async def probe_one(
    client: httpx.AsyncClient,
    entry: dict[str, Any],
    prompts: list[str],
    base_cache: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    source: dict[str, Any],
) -> dict[str, Any]:
    """Download, load, query, compare and unload one adapter.

    Args:
        client: HTTP client bound to vLLM.
        entry: Seed YAML entry.
        prompts: Prompts to run (examples plus off-domain).
        base_cache: Shared base-model outputs keyed by prompt.
        args: CLI arguments.
        source: Seed ``source`` block (repo and revision).

    Returns:
        The result record.
    """
    folder = entry["subfolder"].rsplit("/", 1)[-1]
    name = slug(folder)
    rec: dict[str, Any] = {"folder": folder, "entry": entry["name"], "probe_name": name, "prompts": prompts}
    try:
        path = await asyncio.to_thread(download, source["hf_repo"], source["revision"], entry["subfolder"], Path(args.adapters_dir))
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "download_failed"
        rec["error"] = str(exc)
        return rec
    cfg_path = path / "adapter_config.json"
    rec["adapter_config"] = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    readme = path / "README.md"
    rec["readme"] = readme.read_text()[:4000] if readme.exists() else None
    weights = path / "adapter_model.safetensors"
    rec["weights_bytes"] = weights.stat().st_size if weights.exists() else 0
    load = await client.post("/v1/load_lora_adapter", json={"lora_name": name, "lora_path": str(path)})
    if load.status_code != 200:
        rec["status"] = "load_failed"
        rec["error"] = load.text[:500]
        return rec
    try:
        rec["runs"] = []
        for p in prompts:
            if p not in base_cache:
                base_cache[p] = await chat(client, args.base_model, p, args.max_tokens)
            out = await chat(client, name, p, args.max_tokens)
            base = base_cache[p]
            sim = difflib.SequenceMatcher(None, out.get("text") or "", base.get("text") or "").ratio()
            rec["runs"].append({"prompt": p, "adapter": out, "base": base, "similarity_to_base": round(sim, 3)})
        rec["status"] = "ok"
    finally:
        await client.post("/v1/unload_lora_adapter", json={"lora_name": name})
        if not args.keep:
            shutil.rmtree(path, ignore_errors=True)
    return rec


async def main() -> None:
    """Probe every selected draft entry and write per-adapter JSON results."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", default=str(SEED))
    ap.add_argument("--vllm", default="http://localhost:8000")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/probe-results")
    ap.add_argument("--adapters-dir", default="/root/probe-adapters")
    ap.add_argument("--only", default="", help="comma-separated folder names")
    ap.add_argument("--prompts", default="", help="JSON {folder: [prompt, ...]} overriding the card examples")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=2, choices=[1, 2])
    ap.add_argument("--keep", action="store_true", help="keep downloaded adapters")
    ap.add_argument("--force", action="store_true", help="re-probe folders that already have results")
    args = ap.parse_args()

    doc = yaml.safe_load(Path(args.seed).read_text())
    only = {s for s in args.only.split(",") if s}
    overrides = json.loads(Path(args.prompts).read_text()) if args.prompts else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = []
    for e in doc["adapters"]:
        folder = e["subfolder"].rsplit("/", 1)[-1]
        if only and folder not in only:
            continue
        if not only and e.get("card") != "draft":
            continue
        rank = (e.get("observed") or {}).get("r") or 0
        reason = e.get("skip") or ("known invalid" if folder in KNOWN_INVALID or e["name"] in KNOWN_INVALID else None)
        reason = reason or (f"rank {rank} > {MAX_RANK}" if rank > MAX_RANK else None)
        if reason:
            (out / f"{folder}.json").write_text(json.dumps({"folder": folder, "entry": e["name"], "status": "skipped", "reason": reason}, indent=2))
            continue
        if (out / f"{folder}.json").exists() and not args.force:
            continue
        prompts = list(overrides.get(folder) or (e.get("example_inputs") or [])[:2]) + [OFF_DOMAIN]
        todo.append((e, prompts))
    print(f"probing {len(todo)} adapters")

    base_cache: dict[str, dict[str, Any]] = {}
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(base_url=args.vllm, timeout=300) as client:

        async def run(e: dict[str, Any], prompts: list[str]) -> None:
            async with sem:
                rec = await probe_one(client, e, prompts, base_cache, args, doc["source"])
            (out / f"{rec['folder']}.json").write_text(json.dumps(rec, indent=2))
            sims = [r["similarity_to_base"] for r in rec.get("runs", [])]
            print(f"{rec['folder']}: {rec['status']} sims={sims} {rec.get('error', '')[:120]}", flush=True)

        await asyncio.gather(*(run(e, p) for e, p in todo))


if __name__ == "__main__":
    asyncio.run(main())
