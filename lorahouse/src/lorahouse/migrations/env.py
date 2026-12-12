"""Alembic environment: URL from ``sqlalchemy.url``, a passed connection, or ``DATABASE_URL``."""

from alembic import context
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Connection, create_engine, pool

from lorahouse.models import Base

config = context.config
target_metadata = Base.metadata


class _DatabaseSettings(BaseSettings):
    """Only ``DATABASE_URL``, from the environment or ``.env`` like the app settings."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field("postgresql+psycopg://lh:lh@localhost:5432/lorahouse", alias="DATABASE_URL")


def _url() -> str:
    return config.get_main_option("sqlalchemy.url") or _DatabaseSettings().database_url


def _run(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_offline() -> None:
    """Emit SQL to stdout without a database connection."""
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations on a live connection."""
    connection = config.attributes.get("connection")
    if connection is not None:
        _run(connection)
        return
    engine = create_engine(_url(), poolclass=pool.NullPool)
    with engine.connect() as conn:
        _run(conn)


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
