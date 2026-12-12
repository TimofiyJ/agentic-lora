"""Fixtures and helpers for the ingest, review and upload integration tests.

Import with ``from tests.fixtures.adapters.support import *  # noqa: F403``.
"""

import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from lorahouse.config import Settings
from lorahouse.models import Adapter, AdapterVersion, Job, User
from lorahouse.services import ingest
from lorahouse.worker import queue, registry
from tests.fixtures.adapters.factory import LLAMA, QWEN, load
from tests.fixtures.adapters.hub import ENDPOINT, FakeHub, installed
from tests.helpers import bearer

__all__ = [
    "LLAMA",
    "QWEN",
    "Publisher",
    "card",
    "hub",
    "listing",
    "publisher",
    "run_jobs",
    "settings",
    "versions_of",
]

INGEST_KINDS = [ingest.INGEST_REGISTER, ingest.INGEST_UPLOAD, ingest.UPLOAD_CLEANUP]


@pytest.fixture
def settings(settings: Settings, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Suite settings pointed at the fake Hub and a temp upload dir; the worker handlers read them too."""
    patched = settings.model_copy(update={"hf_endpoint": ENDPOINT, "upload_dir": str(tmp_path / "uploads")})
    monkeypatch.setattr(ingest, "get_settings", lambda: patched)
    return patched


@pytest.fixture
def hub() -> Iterator[FakeHub]:
    """A fresh fake Hub installed as the ``huggingface_hub`` transport."""
    with installed(FakeHub()) as fake:
        yield fake


@dataclass
class Publisher:
    """A user plus bearer headers of a key with read/write/delete."""

    user: User
    headers: dict[str, str]


@pytest.fixture
def publisher(make_user: Callable[..., User], make_api_key: Callable[..., Any]) -> Callable[..., Publisher]:
    """Factory: ``publisher(username=None, scopes=None, **user_fields)``."""

    def _make(username: str | None = None, scopes: list[str] | None = None, **fields: Any) -> Publisher:
        user = make_user(username or f"pub-{uuid.uuid4().hex[:8]}", **fields)
        _, key = make_api_key(user, scopes=scopes or ["read", "write", "delete"])
        return Publisher(user, bearer(key))

    return _make


def card(**over: Any) -> dict[str, Any]:
    """A valid capability card."""
    base = {
        "capability_summary": "Translates natural-language questions plus a schema into one SQL query.",
        "use_when": ["User asks a question answerable from relational tables"],
        "avoid_when": ["No schema available", "Non-SQL query languages"],
        "example_inputs": ["Schema: users(id, name). Question: how many users?", "List all orders from 2024"],
        "output_format": "A single SQL statement, no prose",
        "system_prompt": "You write correct, executable SQL. Use the schema provided.",
    }
    base.update(over)
    return base


def listing(name: str = "qwen25-sql", **over: Any) -> dict[str, Any]:
    """A valid register/upload-complete body without the ``hf_*`` fields."""
    body: dict[str, Any] = {
        "name": name,
        "base_model": QWEN,
        "task": "text-to-sql",
        "domains": ["code"],
        "tags": ["sql", "postgres"],
        "license": "MIT",
        "description": "Turns a natural-language question and a relational schema into a single SQL query.",
        "card": card(),
    }
    body.update(over)
    return body


def run_jobs(session: Session, kinds: list[str] | None = None) -> list[Job]:
    """Claim and run queued ingest jobs through the real queue and handlers, inside the test transaction.

    Args:
        session: The test session.
        kinds: Job kinds to run (default: the ingest kinds).

    Returns:
        The processed jobs, refreshed.
    """
    done: list[Job] = []
    while (job := queue.claim(session, "test-worker", kinds=kinds or INGEST_KINDS)) is not None:
        fn = registry.get_handler(job.kind)
        assert fn is not None, job.kind
        try:
            with session.begin_nested():
                fn(session, job)
        except registry.PermanentJobError as exc:
            queue.fail(session, job, str(exc), permanent=True)
        except Exception as exc:
            queue.fail(session, job, f"{type(exc).__name__}: {exc}")
        else:
            queue.complete(session, job)
        done.append(job)
    session.expire_all()
    return done


def versions_of(session: Session, ref: str) -> list[AdapterVersion]:
    """All versions of ``ns/name``, oldest first."""
    ns, name = ref.split("@")[0].split("/")
    adapter = session.scalar(select(Adapter).where(Adapter.namespace == ns, Adapter.name == name))
    assert adapter is not None
    return list(session.scalars(select(AdapterVersion).where(AdapterVersion.adapter_id == adapter.id).order_by(AdapterVersion.version)))


def fixture_files(case: str) -> dict[str, bytes]:
    """Files of one fixture case."""
    return load(case)
