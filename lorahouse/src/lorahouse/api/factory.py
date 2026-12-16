"""FastAPI application factory: middleware, error handlers, routers, health."""

import gc
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import structlog
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import make_asgi_app
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker
from starlette.middleware.sessions import SessionMiddleware

from lorahouse import readiness
from lorahouse.api.ratelimit import (
    enforce_api_rate_limit,
    enforce_auth_rate_limit,
    install_rate_limiter,
)
from lorahouse.api.routes import build_v1_router
from lorahouse.auth.oauth import build_router as build_auth_router
from lorahouse.auth.session import SESSION_COOKIE
from lorahouse.config import SESSION_MAX_AGE_SECONDS, Settings, get_settings
from lorahouse.db import make_engine, make_sessionmaker
from lorahouse.errors import install_error_handlers
from lorahouse.logging import RequestIdMiddleware, configure_logging
from lorahouse.services.embeddings import get_embedder
from lorahouse.web import STATIC_DIR
from lorahouse.web import router as web_router

log = structlog.get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    session_factory: sessionmaker[Session] | None = None,
) -> FastAPI:
    """Build the LoRA House API application.

    Args:
        settings: Settings; read from the environment when omitted.
        engine: Engine override (tests).
        session_factory: Session factory override (tests).

    Returns:
        The configured FastAPI app.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    engine = engine or make_engine(settings.database_url, pool_size=settings.db_pool_size)
    session_factory = session_factory or make_sessionmaker(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.http_client = httpx.AsyncClient(timeout=15)
        threading.Thread(target=_warm_up, args=(settings,), name="embed-warmup", daemon=True).start()
        try:
            yield
        finally:
            await app.state.http_client.aclose()

    app = FastAPI(
        title="LoRA House",
        version="0.1.0",
        description="Adapter-aware index and control plane on top of Hugging Face Hub.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.sessionmaker = session_factory

    install_error_handlers(app)
    install_rate_limiter(app, settings)
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret.get_secret_value(),
        session_cookie=SESSION_COOKIE,
        max_age=SESSION_MAX_AGE_SECONDS,
        same_site="lax",
        https_only=settings.session_cookie_secure,
    )
    app.add_middleware(RequestIdMiddleware)

    app.include_router(build_v1_router(), dependencies=[Depends(enforce_api_rate_limit)])
    app.include_router(build_auth_router(settings), dependencies=[Depends(enforce_auth_rate_limit)])
    app.include_router(web_router)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/metrics", make_asgi_app())

    @app.get("/healthz", tags=["health"], summary="Liveness")
    def healthz() -> dict[str, str]:
        """Process is up."""
        return {"status": "ok"}

    @app.get("/readyz", tags=["health"], summary="Readiness")
    def readyz(request: Request) -> JSONResponse:
        """DB plus registered checks (e.g. the embedding model); 503 if any fails."""
        checks: dict[str, bool] = {"database": _db_ok(request.app.state.engine)}
        for name, check in readiness.registered_checks().items():
            try:
                checks[name] = bool(check(request.app))
            except Exception:
                log.warning("readiness_check_failed", check=name, exc_info=True)
                checks[name] = False
        ok = all(checks.values())
        return JSONResponse({"status": "ok" if ok else "unavailable", "checks": checks}, status_code=200 if ok else 503)

    return app


def _warm_up(settings: Settings) -> None:
    """Load the query embedder off the request path, then freeze startup objects out of GC scans.

    Args:
        settings: Selects the embedder backend and model.
    """
    started = time.perf_counter()
    try:
        get_embedder(settings).embed_query("warm up")
    except Exception:
        log.warning("embed_warmup_failed", exc_info=True)
        return
    if not gc.get_freeze_count():
        gc.collect()
        gc.freeze()
    log.info("embed_warmup_done", seconds=round(time.perf_counter() - started, 2))


def _db_ok(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        log.warning("readiness_db_failed", exc_info=True)
        return False
