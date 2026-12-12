# LoRA House

Adapter-aware index and control plane on top of Hugging Face Hub. Spec: `../docs/lora_house/technical_spec.md`.
Phase 1 (foundation) is in place: schema, auth, audit, error envelope, job queue, app skeleton with every `/v1` route registered (most return `501 not_implemented`).

## Local setup

```bash
cd lorahouse
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
cp .env.example .env          # fill in the three secrets; set LH_DEV_LOGIN=true for local login
```

Run against a local Postgres with pgvector:

```bash
docker run -d --name lh-pg -e POSTGRES_USER=lh -e POSTGRES_PASSWORD=lh -e POSTGRES_DB=lorahouse -p 5432:5432 pgvector/pgvector:pg16
.venv/bin/alembic upgrade head
.venv/bin/uvicorn lorahouse.api:app --reload --port 8080   # http://localhost:8080/docs
.venv/bin/python -m lorahouse.worker
```

With `LH_DEV_LOGIN=true`, `GET /auth/dev-login?username=tim&role=admin` logs you in without HF OAuth.
Session-authenticated POST/PATCH/PUT/DELETE requests need the `X-CSRF-Token` header (returned by dev login and `GET /v1/me`).

## Docker

```bash
docker compose up -d --build                  # postgres, migrate, api (:8080), worker, mcp (:8090, /mcp)
docker compose --profile gpu up -d runner     # runner on the GPU host (needs LORAHOUSE_API_KEY, RUNNER_PROFILE_ID, CONTROLLER_URL)
docker compose --profile e2e up -d            # + lora-controller (built from ../src/lora_controller) and vLLM
```

The e2e profile mounts `${LH_ADAPTERS_YAML:-../adapters.yaml}` into the controller and
`${LH_ADAPTERS_DIR:-./data/adapters}` into controller and vLLM at `/data/lorahouse`. The runner needs no volumes:
it drives the controller's registry write API, and the controller downloads pinned HF sources (`HF_TOKEN` for private repos).
Images include the `embed` extra (fastembed bge-small) by default; `LH_EXTRAS` overrides the extras list.

## Tests

```bash
.venv/bin/pytest -q          # needs Docker: starts one pgvector/pgvector:pg16 testcontainer per session
```

See `AGENTS.md` for module ownership and conventions.
