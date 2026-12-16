"""Pluggable readiness checks for ``/readyz`` (spec §7.7).

The DB check is built in; workstream B registers the embedding-model check
with :func:`register_check`.
"""

from collections.abc import Callable

from fastapi import FastAPI

ReadinessCheck = Callable[[FastAPI], bool]

_CHECKS: dict[str, ReadinessCheck] = {}


def register_check(name: str, check: ReadinessCheck) -> None:
    """Register a named readiness check.

    Args:
        name: Key reported in the ``/readyz`` body.
        check: Callable returning True when ready; exceptions count as not ready.
    """
    _CHECKS[name] = check


def registered_checks() -> dict[str, ReadinessCheck]:
    """Return a copy of the registered checks."""
    return dict(_CHECKS)
