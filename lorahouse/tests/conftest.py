"""Shared fixtures: pgvector testcontainer, migrations, transactional session, app client, auth helpers.

Fixture names later phases rely on:
    pg_url, engine, settings, db_session, app, client,
    make_user, make_api_key, login_as (and tests.helpers.bearer).
"""

import base64
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session
from testcontainers.community.postgres import PostgresContainer

from lorahouse.api import create_app
from lorahouse.auth.keys import create_api_key
from lorahouse.config import Settings
from lorahouse.db import get_session, make_engine
from lorahouse.models import ApiKey, User
from lorahouse.models.enums import Role
from tests.helpers import ALL_SCOPES, TEST_PEPPER

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PG_IMAGE = "pgvector/pgvector:pg16"


def alembic_config(url: str) -> Config:
    """Alembic config pointing at ``url``."""
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


@pytest.fixture(scope="session")
def pg_container() -> Iterator[PostgresContainer]:
    """One pgvector Postgres for the whole test session."""
    with PostgresContainer(PG_IMAGE, username="lh", password="lh", dbname="lorahouse", driver="psycopg") as pg:
        yield pg


@pytest.fixture(scope="session")
def pg_url(pg_container: PostgresContainer) -> str:
    """SQLAlchemy URL of the test database (migrated)."""
    url = pg_container.get_connection_url()
    command.upgrade(alembic_config(url), "head")
    return url


@pytest.fixture(scope="session")
def engine(pg_url: str) -> Iterator[Engine]:
    """Engine bound to the migrated test database."""
    eng = make_engine(pg_url)
    yield eng
    eng.dispose()


@pytest.fixture(scope="session")
def settings(pg_url: str) -> Settings:
    """Deterministic settings with dev login enabled."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=pg_url,
        base_url="http://testserver",
        session_secret="s" * 40,
        key_pepper=TEST_PEPPER,
        token_enc_key=base64.b64encode(b"k" * 32).decode(),
        token_enc_key_id=1,
        dev_login=True,
        log_level="WARNING",
        embed_backend="fake",
    )


@pytest.fixture(scope="session", autouse=True)
def _fake_embedder() -> Iterator[None]:
    """Every embedder lookup (api and worker handlers) uses the deterministic fake."""
    from lorahouse.services.embeddings import FakeEmbedder, use_embedder

    use_embedder(FakeEmbedder())
    yield
    use_embedder(None)


@pytest.fixture
def db_session(engine: Engine) -> Iterator[Session]:
    """Session inside an outer transaction that is rolled back after the test.

    ``session.commit()`` only releases a savepoint, so app code that commits is safe.
    """
    connection = engine.connect()
    outer = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        outer.rollback()
        connection.close()


@pytest.fixture
def app(settings: Settings, engine: Engine, db_session: Session) -> FastAPI:
    """App whose request sessions all reuse ``db_session``."""
    application = create_app(settings, engine=engine)

    def _session() -> Iterator[Session]:
        # Test setup counts as committed data, so a failing request cannot roll it back.
        db_session.commit()
        try:
            yield db_session
            db_session.commit()
        except BaseException:
            db_session.rollback()
            raise

    application.dependency_overrides[get_session] = _session
    return application


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    """TestClient with lifespan; server exceptions become 500 envelopes."""
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def make_user(db_session: Session) -> Callable[..., User]:
    """Factory: ``make_user(username=None, role=Role.user, **fields)``."""

    def _make(username: str | None = None, role: Role = Role.user, **fields: object) -> User:
        name = username or f"user-{uuid.uuid4().hex[:8]}"
        user = User(hf_user_id=f"test:{name}", hf_username=name, role=role, **fields)
        db_session.add(user)
        db_session.flush()
        return user

    return _make


@pytest.fixture
def make_api_key(db_session: Session) -> Callable[..., tuple[ApiKey, str]]:
    """Factory: ``make_api_key(user, scopes=ALL_SCOPES, **kw) -> (row, full_key)``."""

    def _make(user: User, scopes: list[str] | None = None, **kwargs: object) -> tuple[ApiKey, str]:
        return create_api_key(
            db_session,
            user,
            name=str(kwargs.pop("name", "test-key")),
            scopes=list(ALL_SCOPES if scopes is None else scopes),
            pepper=TEST_PEPPER,
            **kwargs,  # type: ignore[arg-type]
        )

    return _make


@pytest.fixture
def login_as(client: TestClient) -> Callable[..., dict[str, str]]:
    """Factory: log ``client`` in through dev login; returns the CSRF header for unsafe requests."""

    def _login(username: str = "tim", role: Role = Role.user) -> dict[str, str]:
        resp = client.get("/auth/dev-login", params={"username": username, "role": role.value})
        assert resp.status_code == 200, resp.text
        return {"X-CSRF-Token": resp.json()["csrf_token"]}

    return _login
