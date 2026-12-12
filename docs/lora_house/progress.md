# LoRA House: progress checkpoint (2026-12-12)

Spec: `technical_spec.md` · Competitors: `competitors.md` · UI direction: `designs/option-b-console.html` (Option B, Agent Console) · Code: `lorahouse/` (ownership map and run commands in `lorahouse/AGENTS.md`).

## Status

| Area | State | Verified |
|---|---|---|
| Phase 1 foundation (schema, migration 0001, auth, API keys + scopes, audit, job queue, compose) | Done | 319 tests passed (before the no-unit-tests rule) |
| Controller v0.2.0 (`src/lora_controller`): registry write API, pinned HF sources, atomic reload, load lock, `max_lora_rank`, `prompt_template` in `/infer` | Done | 26 controller tests passed before `prompt_template`; template change only lint/import-checked |
| A: ingest, validators, uploads, review queue, evals, migration 0002 | Done | Lint/import only |
| B: embeddings (fastembed bge-small), hybrid search, compat engine, server profiles | Done | Its API tests and a live bge check passed before the testing stop |
| C: pools, manifests, pull jobs, runner protocol, runner service | Done | Its API and contract tests passed before the testing stop |
| D: MCP server (10 tools, untrusted wrapping, stdio + HTTP) | Done | Lint/import only |
| E: Web UI (Jinja + HTMX, Option B) | Done | Lint/import only; never rendered |
| F: seed import (Adaptive Minds @ `9fd248f`, 100 folders, 7 full cards, two curators, `--profile-owner`) | Done | Dry-run only |
| Rate limits (in-process GCRA) + 20 GiB/day upload cap | Done | Lint/import only |

Nothing after Phase 1 has been run end to end against a live database.

## Smoke run (2026-12-12): passed

Full stack ran end to end: Postgres, api, worker with real fastembed, seed of the 7 full cards against real HF, REST, MCP over stdio, all 21 web pages, a pool pull, re-pull and unload through the real controller with a fake vLLM, and `docker compose up`. Three bugs were fixed:
- `validators.py`: `training_args.bin` and saved tokenizer files are now warnings on the register path.
- `principal.py`: the detached `ApiKey` row no longer crashes the access log.
- Default images now include fastembed.

Numbers:
- **Search:** about 50 ms warm; 7 s for the first query (model load).
- **Validation:** about 2 s per adapter.
- **Pull:** about 60 s per 323 MB adapter (HF download); a re-pull takes 0.9 s.

## Done since the checkpoint
- **Cards:** 92 cards written and merged into `seed/adaptive_minds.yaml`, giving 39 full and 61 draft. Curator flags are in `notes`.
- **Seed builder:** keeps hand-written cards on rebuild.
- **Provenance:** `register_body` passes `paper_url` (default arXiv 2510.15416) and `training_datasets` (11 entries, each ID verified on HF).
- **Pull limit:** max 2 unfinished pull jobs per profile is enforced (`LH_MAX_CONCURRENT_PULLS`).
- **`local-qwen`:** the seed profile lists the 7 projection modules, so compat no longer returns `warn` everywhere.
- **Uploads in compose:** containers pin `LH_UPLOAD_DIR=/data/uploads`.
- **Audit log:** kept admin-only (decided).
- **Validator change approved:** `training_args.bin` and tokenizer files are warnings on the register path (spec Appendix B).

## Open
1. **Controller:**
   - downloads the whole subfolder, including tokenizer files and `training_args.bin`;
   - doesn't verify the sha256 of the safetensors against the pinned value;
   - always reports `download_ms` as null;
   - `load_dotenv()` picks up `HF_TOKEN` from the repo-root `.env`.
2. **Search outliers:** occasional 2–3 s searches, not reproduced.
3. **Testing policy:** no unit tests; integration, regression or live tests only, once testing resumes. The old test files in `lorahouse/tests/` have not been run against the merged code.
4. **Later:** E2E on Vast.ai (vLLM 0.28 + controller); full 99-adapter seed run; optional untrusted wrapping in `src/orchestrator/planner.py` (changes benchmark results).
