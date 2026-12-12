# LoRA House: ownership map for parallel workstreams

Spec: `../docs/lora_house/technical_spec.md` (source of truth). UI direction: `../docs/lora_house/designs/option-b-console.html`.
Never edit outside `lorahouse/` (in particular `src/lora_controller`, `adapters.yaml`, root `requirements.txt`).

## Conventions
- Google-style docstrings; comments rare and one line; no `# ---` separators; typed code, small modules.
- Routes stay thin: parse, authorise, call `lorahouse/services/*`, return a schema.
- Errors: raise `lorahouse.errors.APIError(status, code, message, details)` (or `not_found`, `forbidden`, `unauthenticated`). Never return ad-hoc error JSON.
- Auth: every `/v1` route declares exactly one guard as a parameter: `principal = Depends(require_scopes("write"))`, `public_or_scopes("read")`, `require_principal()`, `require_session()` or `require_role(Role.curator)`. Use `ensure_owner(principal, owner_id)` for ownership and `principal.allowed_profile(id)` for key `profile_ids`. `tests/test_scope_matrix.py` fails if a route has no guard.
- Audit every mutation with `lorahouse.audit.record(session, "area.verb", principal=..., target_type=..., target_id=..., request=..., details=...)`.
- Request DB access: `session: Session = Depends(lorahouse.db.get_session)` (commits on success). Settings: `Depends(lorahouse.auth.deps.get_settings_dep)`.
- Background work: `lorahouse.worker.queue.enqueue(session, kind, payload)`; handlers via `@lorahouse.worker.registry.handler("kind")` with signature `(session, job) -> None`. Raise to retry (max 3, exponential backoff), raise `PermanentJobError` to fail now. The handler's module must be listed in `registry.HANDLER_MODULES` (already lists `services.ingest`, `services.embeddings`, `services.seed`).
- Readiness: `lorahouse.readiness.register_check("embeddings", fn)`.
- Rate limits (§12.5, `api/ratelimit.py`): router-level dependencies on the `/v1` and `/auth` includes in `api/factory.py`, not guards; don't add per-route limiters. In-process GCRA (single api replica). Bucket = `read`/`write`/`pull` (POST …/pull only)/`delete` (delete-scoped routes)/`upload` (`/v1/uploads*`)/`runner` (`/v1/runner/*`) per key prefix or session user, `anonymous` per IP, `auth` (OAuth login/callback) per IP. 429 `rate_limited` + `Retry-After`; `LH_RATE_LIMITS`, `LH_TRUSTED_PROXIES`. Upload PUTs also check `services.upload_quota` (`LH_UPLOAD_DAILY_BYTES`, 429 `upload_quota_exceeded`).

## Shared files (additive changes only; coordinate before renaming or removing anything)
- `src/lorahouse/models/*` and `src/lorahouse/migrations/versions/*`: add columns/tables in a NEW migration `00NN_<area>_<slug>.py` chained on the current head. Never edit `0001`. Rebase your `down_revision` if another workstream merged first. `alembic check` must stay clean (`tests/test_migrations.py`).
- `src/lorahouse/schemas/*`: add fields and models; do not change existing field names or types.
- `src/lorahouse/api/factory.py`, `api/routes/__init__.py`, `auth/*`, `errors.py`, `logging.py`, `audit.py`, `config.py`, `db.py`, `tests/conftest.py`, `tests/helpers.py`.
- `vocab.py`: workstream A may extend `SPDX_LICENSES`; others read only.
- `pyproject.toml`: add dependencies only (put heavy ones in an extra).

## Workstreams and the files they own
| WS | Scope | Owns |
|---|---|---|
| A | Ingest, validators, uploads, worker handlers | `services/ingest.py`, `services/validators.py`, `api/routes/adapters.py` (register, PATCH, unlist/restore, evals, version detail), `api/routes/uploads.py`, `api/routes/admin.py` (review queue, approve/reject, trusted, audit viewer), `tests/test_ingest*.py`, `tests/test_validators*.py`, `tests/test_uploads*.py`, `tests/fixtures/adapters/` |
| B | Search, embeddings, compat, server profiles | `services/search.py`, `services/embeddings.py`, `services/compat.py`, `api/routes/compat.py`, `GET /v1/adapters` (search) and `GET /v1/adapters/{ns}/{name}` (detail) handlers in `api/routes/adapters.py` (coordinate with A: B owns `search_adapters` and `get_adapter`), `tests/test_search*.py`, `tests/test_compat*.py`, `tests/test_profiles*.py` |
| C | Pools, runner, controller integration | `services/pools.py`, `api/routes/pools.py`, `api/routes/runner.py`, `src/lorahouse/runner/*`, `deploy/controller.Dockerfile`, `tests/test_pools*.py`, `tests/test_runner*.py`, `tests/contract/` |
| D | MCP server | `src/lorahouse/mcp/*`, `tests/test_mcp*.py` |
| E | Web UI (HTMX + Jinja) | `src/lorahouse/web/*` (router, templates, static), `tests/test_web*.py` |
| F | Seed import (Adaptive Minds) | `services/seed.py`, `src/lorahouse/seed/` (data files), `scripts/` under `lorahouse/`, `tests/test_seed*.py` |

Decisions already made: pools load through the runner service. The controller (`src/lora_controller`, v0.2.0) now has a write API, so the runner never edits adapters.yaml: `PUT /registry/adapters/{name}` (AdapterMeta incl. `hf_repo`, `revision`, `subfolder`, `prompt_template`; controller downloads pinned HF sources into `ADAPTERS_DIR` itself), `DELETE /registry/adapters/{name}`, `GET /registry/adapters[/{name}]`, `POST /adapters/{name}/load` (no body), `/health` reports `max_loras`, `max_lora_rank`, `adapters_dir`. Reload is atomic and loads are serialized. Only workstream C (with coordinator approval) may touch controller code. The repo `adapters.yaml` has no duplicate key any more (the Qwen passthrough entry is `summarizer_qwen`).

## Running tests
```bash
cd lorahouse
.venv/bin/pytest -q                       # Docker must be running (pgvector/pgvector:pg16 testcontainer)
.venv/bin/pytest -q tests/test_scope_matrix.py
uvx ruff check src tests --select F,E9,I
```
Fixtures (`tests/conftest.py`): `pg_url`, `engine`, `settings` (dev login on), `db_session` (rolled back after each test; app commits release savepoints), `app`, `client` (TestClient, 500s become envelopes), `make_user(username=None, role=Role.user)`, `make_api_key(user, scopes=None, profile_ids=..., expires_in_days=...) -> (row, full_key)`, `login_as(username, role) -> csrf_headers`. Helpers (`tests/helpers.py`): `bearer(key)`, `assert_envelope(resp, status, code)`, `fill_path(path)`.
Tests that need real commits (e.g. the job queue) use `make_sessionmaker(engine)` and clean up the tables they touch.

## Workstream B contracts (search, embeddings, compat)
- **`embed_card` job**: `enqueue(session, "embed_card", {"adapter_id": "<uuid>", "version_id": "<uuid>|null"})` after a version becomes valid or a card is edited. The handler embeds the adapter's *current* card (§11 text) into `adapters.embedding` and nothing else: status transitions (`pending_review`/`listed`) stay with the ingest flow. Kind `embed` (spec §5.8 name) is an alias of the same handler. Sync alternative: `services.embeddings.embed_adapter(adapter)`.
- **Embedder**: `services.embeddings.get_embedder(settings)`; `LH_EMBED_BACKEND=fastembed` (default; extra `embed`) or `fake`. Tests use the fake everywhere (`settings.embed_backend="fake"` plus an autouse override in `conftest.py`).
- **Compat**: `services.compat.check(Subject.of(adapter, version), ProfileSpec.from_row(profile), aliases)` is the Python engine; `sql_predicate(profile, aliases, Adapter, version_alias)` is its SQL twin (true exactly when the verdict is not `fail`). `resolve_ref(session, "ns/name@N", principal)`, `parse_ref`, `load_profile` (owner-only, 404 otherwise), `base_model_aliases(settings)` (YAML `canonical: [alias, ...]` or `alias: canonical`) are reusable by pools (C) and MCP (D).
- **Untrusted text**: REST cards carry `"trust": "untrusted_user_content"`. For MCP use `services.untrusted.wrap_untrusted(ref, fields, nonce)` (nonce-fenced text) and `envelope(system, untrusted)` (structured form, §8.3).
- **Search semantics**: `@latest` and search use the highest *valid* version (not `latest_version_id`). Seeding helper for tests: `tests.helpers.seed_listed_adapter(session, owner, name, **kw)`.

## Workstream D: MCP server (`src/lorahouse/mcp/`)
- Built on the `mcp` 2.x SDK (`mcp.server.mcpserver.MCPServer`, the renamed FastMCP); extra `mcp`. Modules: `server.py` (tools, schemas, descriptions), `client.py` (httpx REST client, error envelope → `ToolError`), `render.py` (§8.3 marking via `services.untrusted`), `__main__.py`.
- Thin adapter: each tool makes 1–2 `/v1` calls with the caller's key; no DB access. Tools: `search_adapters` (GET /adapters), `get_adapter` (GET /adapters/{ns}/{name} + /versions/{v} when `@N` or `include` evals/validation/download), `check_compatibility` (POST /compat), `list_server_profiles` (GET /server-profiles), `create_pool` (POST /pools), `get_pool` (GET /pools/{ns}/{name}), `pull_pool` (POST …/pull, `action: load`), `get_pull_job` (GET /pull-jobs/{id}), `register_adapter` (POST /adapters), `unlist_adapter` (DELETE /adapters/{ns}/{name}).
- Results: `structuredContent` with user-authored fields under `untrusted` (+ top-level `trust`), and text with nonce-fenced `<adapter_card>` blocks. If you add a user-authored field to a REST schema, route it under `untrusted` in `render.py`.

```bash
# stdio (local agents): key from env
claude mcp add lorahouse -e LORAHOUSE_URL=http://localhost:8080 -e LORAHOUSE_API_KEY=lh_xxxxxxxx_... \
  -- /path/to/lorahouse/.venv/bin/python -m lorahouse.mcp
# streamable HTTP (docker compose service `mcp`, :8090/mcp): each caller sends its own key
python -m lorahouse.mcp --http --port 8090          # LORAHOUSE_URL points at the api
claude mcp add --transport http lorahouse http://localhost:8090/mcp --header "Authorization: Bearer lh_xxxxxxxx_..."
```
In HTTP mode `LORAHOUSE_API_KEY` is ignored; requests without `Authorization: Bearer` run anonymously (public reads only). The server is stateless (`stateless_http`, JSON responses), binds `LH_MCP_HOST` (default `0.0.0.0`); put TLS in front for public use.

## Workstream F: seed import (Adaptive Minds)
- Data: `src/lorahouse/seed/adaptive_minds.yaml`, pinned to `pavan01729/adaptive-minds-loras@9fd248f7d6afe30bce9fccbc915f8f582686b268` (resolved 2026-12-11). 100 folders under `qwen2.5-7b/` (the spec's "71" is out of date): 7 `card: full` (from `benchmarks/am_catalog.yaml`), 93 `card: draft` (task/domains/tags/summary inferred from the folder name only), 1 `skip` (`qwen25_query_rewriter` ships MLX `adapters.safetensors`, not PEFT). `observed` and `notes` record config facts for curators (local base paths, rank 128 on `qwen25-smiles-midtrain`).
- Rebuild (anonymous HF reads; keeps existing `card: full` entries): `.venv/bin/python scripts/build_seed_adaptive_minds.py [--revision main]`.
- Import: `services.seed.run_import(session, settings, only=None, with_profile=True)`; job kind `seed_import` (payload `{"dataset", "only", "with_profile"}`), handler in `services/seed.py`. Every entry goes through `services.ingest.register` (same path as `POST /v1/adapters`, pinned revision + subfolder, `upstream_author: pavan01729`) inside its own savepoint; validation then runs in the queued `ingest_register` jobs. Idempotent: folders already registered at the pinned SHA are skipped; a new SHA adds a version.
- Owners: `lorahouse-curator` (role curator, `trusted_publisher=true`) owns full-card entries, which the trusted path lists once valid. `lorahouse-curator-drafts` (role curator, untrusted) owns drafts, which stay `pending_review` until a curator edits the card and approves. Both are system users (`hf_user_id = lorahouse:<name>`, no login).
- Default server profile `local-qwen` (Qwen/Qwen2.5-7B-Instruct, max_loras 4, max_lora_rank 64, controller `http://localhost:8001`, compose paths `/data/lorahouse` and `/app/adapters.yaml`) is owned by `lorahouse-curator` by default; pass `--profile-owner <hf_username>` (repeatable) to give existing users their own copy instead (profiles are owner-only; the user must have logged in once). Skip it with `--no-profile`.

```bash
cd lorahouse
docker compose up -d                                   # postgres, migrate, api, worker, mcp
docker compose run --rm migrate                        # or: .venv/bin/alembic upgrade head
docker compose exec worker python -m lorahouse.seed --dry-run   # plan (local: .venv/bin/python -m lorahouse.seed --dry-run)
docker compose exec worker python -m lorahouse.seed             # enqueue seed_import; the worker runs it
docker compose exec worker python -m lorahouse.seed --run       # or import now in-process (validation still runs in the worker)
# options: --only qwen25-sql,qwen25-legal   --no-profile   --profile-owner tim   --dataset adaptive_minds
```
