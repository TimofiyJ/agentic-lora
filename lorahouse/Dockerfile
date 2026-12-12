# LoRA House image shared by api, worker, mcp, runner and migrate.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HOME=/data/hf-cache \
    FASTEMBED_CACHE_PATH=/data/hf-cache/fastembed

COPY --from=ghcr.io/astral-sh/uv:0.9.21 /uv /usr/local/bin/uv

WORKDIR /app
ARG EXTRAS="runner,mcp,embed"
COPY pyproject.toml README.md alembic.ini ./
COPY src ./src
RUN uv pip install --no-cache ".[${EXTRAS}]"

RUN useradd --create-home --uid 1000 lorahouse \
    && mkdir -p /data/uploads /data/hf-cache \
    && chown -R lorahouse /data
USER lorahouse

EXPOSE 8080 8090
CMD ["uvicorn", "lorahouse.api:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers"]
