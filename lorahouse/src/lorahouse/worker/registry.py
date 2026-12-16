"""Job handler registry: maps a job ``kind`` to a callable."""

import importlib
from collections.abc import Callable

from sqlalchemy.orm import Session

from lorahouse.models import Job

JobHandler = Callable[[Session, Job], None]

HANDLER_MODULES: tuple[str, ...] = (
    "lorahouse.services.ingest",
    "lorahouse.services.embeddings",
    "lorahouse.services.seed",
)

_HANDLERS: dict[str, JobHandler] = {}


class PermanentJobError(Exception):
    """Raised by a handler to fail a job without further retries."""


def handler(kind: str) -> Callable[[JobHandler], JobHandler]:
    """Decorator registering a handler for a job kind.

    The handler runs inside a transaction that commits on success. Raise any
    exception to retry (up to ``max_attempts``) or :class:`PermanentJobError`
    to fail immediately.

    Args:
        kind: Job kind, e.g. ``ingest_register``.

    Returns:
        The decorator.

    Raises:
        ValueError: If a different handler is already registered for ``kind``.
    """

    def decorate(fn: JobHandler) -> JobHandler:
        existing = _HANDLERS.get(kind)
        if existing is not None and existing is not fn:
            raise ValueError(f"handler for {kind!r} already registered")
        _HANDLERS[kind] = fn
        return fn

    return decorate


def register(kind: str, fn: JobHandler) -> None:
    """Register a handler imperatively (same rules as :func:`handler`)."""
    handler(kind)(fn)


def unregister(kind: str) -> None:
    """Remove a handler (tests)."""
    _HANDLERS.pop(kind, None)


def get_handler(kind: str) -> JobHandler | None:
    """Return the handler for ``kind``, if any."""
    return _HANDLERS.get(kind)


def registered_kinds() -> list[str]:
    """Return every registered kind."""
    return sorted(_HANDLERS)


def load_handler_modules(modules: tuple[str, ...] = HANDLER_MODULES) -> None:
    """Import the modules whose import registers handlers; missing ones are skipped.

    Args:
        modules: Dotted module names.
    """
    for name in modules:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
