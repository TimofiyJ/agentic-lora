"""Migration 0001 applies, matches the models and round-trips."""

import pytest
from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from lorahouse.models import Base
from lorahouse.models.audit import AuditLog
from lorahouse.models.enums import ActorType, AuditOutcome
from tests.conftest import alembic_config


def test_head_applied(engine, pg_url) -> None:
    head = ScriptDirectory.from_config(alembic_config(pg_url)).get_current_head()
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT version_num FROM alembic_version")) == head


def test_all_tables_and_extension(engine) -> None:
    tables = set(inspect(engine).get_table_names())
    assert set(Base.metadata.tables) <= tables
    assert {
        "users", "api_keys", "adapters", "adapter_versions", "eval_results", "server_profiles",
        "pools", "pool_members", "pull_jobs", "jobs", "upload_sessions", "audit_log",
    } <= tables
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))


def test_spec_indexes(engine) -> None:
    with engine.connect() as conn:
        defs = dict(conn.execute(text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'adapters'")).all())
    assert "USING hnsw (embedding vector_cosine_ops)" in defs["ix_adapters_embedding_hnsw"]
    assert "m='16'" in defs["ix_adapters_embedding_hnsw"]
    for name in ("ix_adapters_search_tsv", "ix_adapters_tags", "ix_adapters_domains"):
        assert "USING gin" in defs[name]


def test_models_match_migration(pg_url) -> None:
    command.check(alembic_config(pg_url))


def test_search_tsv_generated(db_session: Session, make_user) -> None:
    from lorahouse.models import Adapter

    owner = make_user()
    adapter = Adapter(
        namespace="curated", name="qwen25-sql", owner_id=owner.id, description="Turns questions into SQL " * 3,
        base_model="Qwen/Qwen2.5-7B-Instruct", task="text-to-sql", domains=["code"], tags=["postgres"],
        license="MIT", card_capability_summary="Translates questions into one SQL query.",
        card_use_when=["sql"], card_avoid_when=["no schema"], card_example_inputs=["a", "b"], card_output_format="SQL",
        embedding=[0.1] * 384,
    )
    db_session.add(adapter)
    db_session.flush()
    hit = db_session.scalar(
        text("SELECT count(*) FROM adapters WHERE search_tsv @@ websearch_to_tsquery('english', 'postgres query')")
    )
    assert hit == 1


def test_audit_log_is_append_only(db_session: Session) -> None:
    row = AuditLog(actor_type=ActorType.system, action="test.append", outcome=AuditOutcome.ok)
    db_session.add(row)
    db_session.flush()
    nested = db_session.begin_nested()
    with pytest.raises(DBAPIError, match="append-only"):
        db_session.execute(text("UPDATE audit_log SET action = 'x' WHERE id = :id"), {"id": row.id})
    nested.rollback()
    nested = db_session.begin_nested()
    with pytest.raises(DBAPIError, match="append-only"):
        db_session.execute(text("DELETE FROM audit_log WHERE id = :id"), {"id": row.id})
    nested.rollback()


def test_roundtrip_on_scratch_database(pg_url) -> None:
    admin = create_engine(pg_url, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text("DROP DATABASE IF EXISTS lh_migration_roundtrip"))
        conn.execute(text("CREATE DATABASE lh_migration_roundtrip"))
    scratch = make_url(pg_url).set(database="lh_migration_roundtrip").render_as_string(hide_password=False)
    cfg = alembic_config(scratch)
    try:
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "base")
        eng = create_engine(scratch)
        with eng.connect() as conn:
            remaining = set(inspect(conn).get_table_names()) - {"alembic_version"}
        eng.dispose()
        assert remaining == set()
        command.upgrade(cfg, "head")
    finally:
        with admin.connect() as conn:
            conn.execute(text("DROP DATABASE IF EXISTS lh_migration_roundtrip WITH (FORCE)"))
        admin.dispose()
