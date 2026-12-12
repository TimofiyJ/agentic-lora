"""Database engine, session factory and the FastAPI session dependency."""

from collections.abc import Iterator

from fastapi import Request
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker


def make_engine(database_url: str, **kwargs: object) -> Engine:
    """Create a SQLAlchemy engine with sane pool defaults.

    Args:
        database_url: SQLAlchemy URL, e.g. ``postgresql+psycopg://…``.
        **kwargs: Extra ``create_engine`` keyword arguments.

    Returns:
        The engine.
    """
    kwargs.setdefault("pool_pre_ping", True)
    return create_engine(database_url, **kwargs)  # type: ignore[arg-type]


def make_sessionmaker(engine: Engine) -> sessionmaker[Session]:
    """Create the session factory used by the api and the worker.

    Args:
        engine: Engine to bind.

    Returns:
        A sessionmaker with ``expire_on_commit=False``.
    """
    return sessionmaker(bind=engine, expire_on_commit=False)


def get_session(request: Request) -> Iterator[Session]:
    """FastAPI dependency yielding a request-scoped session.

    Commits when the handler succeeds and rolls back on any exception.

    Args:
        request: Current request; the factory lives on ``app.state.sessionmaker``.

    Yields:
        An open session.
    """
    session: Session = request.app.state.sessionmaker()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()
