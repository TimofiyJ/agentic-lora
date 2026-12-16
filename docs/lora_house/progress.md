# LoRA House: progress checkpoint (2026-12-16)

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

## Full seed run (2026-12-12)
- All 99 validated in about 3 min (32/min, no HF 429s). Result: 94 valid, 5 invalid; 37 listed, 62 pending review.
- Fixed: the license check now reads the subfolder README (`ingest.py`).
- Decided and implemented afterwards:
  - `added_tokens.json` that only repeats the base special tokens is accepted. This makes qwen25-regex, qwen25-regex-v1-step50 and Med-REFL valid. Checked live against the real files.
  - The 17 subfolder-Apache adapters are recorded as Apache-2.0.
- Truly invalid, as expected:
  - qwen25-pii: empty weights.
  - qwen25-smiles-cpt: lm_head saved in full, mixed dtype, 2.67 GiB.
- Valid but incompatible: qwen25-smiles-midtrain (rank 128 > 64).

## Open
1. ~~Controller hardening~~ (done 2026-12-12): only `adapter_config.json` and `adapter_model.safetensors` are downloaded; optional `sha256` is verified (LoRA House sends `safetensors_sha256`); `download_ms` is reported; `HF_TOKEN` is no longer read from `.env` (use `CONTROLLER_HF_TOKEN`).
2. ~~Search~~ (done 2026-12-13):
   - **Outliers:** caused by waiting for a DB connection under concurrency. The pool size is now `LH_DB_POOL_SIZE`, default 40.
   - **Startup:** a background warm-up embeds one query, then runs `gc.freeze()`.
   - **Multi-word queries:** now match lexically (OR tsquery).
   - **Docker:** the fastembed cache is persisted (`FASTEMBED_CACHE_PATH`).
   - **Latency (one at a time):** p99 259 → 198 ms; first query on an empty cache 10.8 s → 0.27 s, once the warm-up has finished.
3. **Testing policy:** no unit tests; integration, regression or live tests only, once testing resumes. The old test files in `lorahouse/tests/` have not been run against the merged code.
4. **Later:** E2E on Vast.ai (vLLM 0.28 + controller); full 99-adapter seed run; optional untrusted wrapping in `src/orchestrator/planner.py` (changes benchmark results).

## Live validation (2026-12-15/16, Vast.ai, Qwen2.5-7B-Instruct, vLLM 0.28, `--dtype float16` on Turing)

- **Tests:** 448 passed, 0 failed, 12 skipped (10 public-route scope-matrix cases, 2 live tests behind `LH_LIVE=1`). Unit tests were removed (`test_crypto.py`) or rewritten as API tests; new integration tests: `test_uploads`, `test_mcp`, `test_web`, `test_ratelimit`.
- **MCP-only agent run (exit criterion):** `scripts/e2e_mcp_live.py` passed: search, compat, create pool, pull (3 adapters, ~4-6 s each incl. HF download) and `/infer` on all three. Search picked sql, legal and medicine as top hits.
- **`prompt_template`:** `scripts/prompt_template_live.py` passed (card template reaches the controller, `/infer` renders it and returns `text_completion`). Fixes: `{input}` to `{prompt}` translation in `services/pools.py`; verbatim sanitiser for templates in `services/validators.py`.
- **Upload (US2):** `scripts/upload_live.py` passed against real HF with a write token (consent gate, namespace gate, file allow-list, private repo, README in the same commit, commit SHA pinned, token absent from logs, pull and infer). Fixes: `hf_revision` set before `_apply_result` (`services/ingest.py`), mixed-case namespaces in refs.
- **User stories (2026-12-16):** `scripts/verify_user_stories_live.py` passed 134/134 criteria for US1 and US3-US10 against the live stack (REST + MCP + controller + HF). It found a race: the session dependency commits after the response is sent (FastAPI 0.167), so a revoked key could still work for one request; `POST/DELETE /v1/api-keys` now commit before replying. Other mutation routes still commit after the reply (read-your-writes race of a few ms).
- **Not done:** curation of the 61 draft cards (`scripts/probe_seed_adapters.py` is unfinished; yaml untouched), 10k-adapter load test (skipped by decision), real HF OAuth login (only dev login was exercised; no OAuth client configured). Pull overhead measured: re-pull 0.5-1.5 s, job pickup 0.4-1.0 s.
- **Runbook:** the Vast box has no docker; services run as nohup scripts (`start_vllm.sh`, `start_controller.sh`, `start_lh.sh api|worker|mcp|runner`) with Postgres 16 + pgvector from apt. Controller adapter dir and `adapters.yaml` live under `/root/lh-data`.
