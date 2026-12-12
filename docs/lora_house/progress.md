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

## Not done / next

1. **Smoke run.** Postgres, API, worker, seed the 7 full cards, REST/MCP/web pages, then pull a pool through the real controller with a fake vLLM. It was stopped before it got going; restart from scratch.
2. **92 draft cards.** Not written. The first attempt was cut off. Batch lists are in the session scratchpad, so regenerate them from the seed file. Evidence found so far:
   - About 42 folders have real READMEs.
   - Likely broken: `qwen25_pii` (40-byte weights), `qwen25-smiles-cpt` (lm_head/embed_tokens saved in full), and the `qed-optim` hacked/stuck runs.
   - Several v23 READMEs report regressions against the base model.
   - 17 subfolder READMEs say apache-2.0 while the repo says MIT.
3. **Builder.** `scripts/build_seed_adaptive_minds.py` regenerates draft entries on rebuild, so it would overwrite hand-written draft cards. `seed.register_body` ignores `paper_url` and `training_datasets`.
4. **Max 2 concurrent pull jobs per profile** (§12.5) is not enforced (`services/pull_jobs.py`).
5. **Open decision:** the audit log page is admin-only (it matches REST). Should curators see it too?
6. **Testing policy:** no unit tests. Use integration, regression or live tests only, once testing resumes. Test files written before the stop are still in `lorahouse/tests/` and haven't been run against the merged code.
7. **Later:** E2E on Vast.ai (vLLM 0.28 + controller); optional untrusted wrapping in `src/orchestrator/planner.py` (it would change benchmark results).
