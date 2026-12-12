"""The ``embed_card`` job through the real worker loop, then search over HTTP; readiness of the embedder."""

import pytest
from sqlalchemy import delete

from lorahouse.db import make_sessionmaker
from lorahouse.models import Adapter, AdapterVersion, Job, User
from lorahouse.models.enums import JobStatus
from lorahouse.services import embeddings
from lorahouse.worker import queue
from lorahouse.worker.loop import run_once
from lorahouse.worker.registry import HANDLER_MODULES, get_handler
from tests.helpers import seed_listed_adapter


@pytest.fixture
def committed(engine):  # type: ignore[no-untyped-def]
    factory = make_sessionmaker(engine)
    created: dict[str, list] = {"users": [], "adapters": [], "jobs": []}
    yield factory, created
    with factory() as s:
        s.execute(delete(Job).where(Job.id.in_(created["jobs"])))
        s.execute(delete(AdapterVersion).where(AdapterVersion.adapter_id.in_(created["adapters"])))
        s.execute(delete(Adapter).where(Adapter.id.in_(created["adapters"])))
        s.execute(delete(User).where(User.id.in_(created["users"])))
        s.commit()


def test_handler_is_registered() -> None:
    assert "lorahouse.services.embeddings" in HANDLER_MODULES
    assert get_handler("embed_card") is embeddings.handle_embed_card
    assert get_handler("embed") is embeddings.handle_embed_card


def test_embed_card_job_makes_adapter_searchable(committed, client, app, settings) -> None:
    factory, created = committed
    with factory() as s:
        user = User(hf_user_id="test:embed-job", hf_username="embed-job")
        s.add(user)
        s.flush()
        adapter, version = seed_listed_adapter(
            s, user, "embed-job-sql", summary="Writes PostgreSQL window function queries from questions.",
            embed=False,
        )
        job = queue.enqueue(s, "embed_card", {"adapter_id": str(adapter.id), "version_id": str(version.id)})
        bad = queue.enqueue(s, "embed_card", {"adapter_id": "not-a-uuid"})
        s.commit()
        created["users"].append(user.id)
        created["adapters"].append(adapter.id)
        created["jobs"] += [job.id, bad.id]

    app.state.settings = settings.model_copy(update={"min_similarity": 0.3})
    q = {"q": "postgresql window function queries"}
    assert "curated/embed-job-sql@1" not in [i["ref"] for i in client.get("/v1/adapters", params=q).json()["items"]]

    while run_once(factory, "test-worker", kinds=["embed_card"]) is not None:
        pass
    with factory() as s:
        stored = s.get(Adapter, created["adapters"][0])
        assert stored.embedding is not None and len(stored.embedding) == 384
        assert s.get(Job, job.id).status == JobStatus.succeeded
        failed = s.get(Job, bad.id)
        assert failed.status == JobStatus.failed and "invalid embed_card payload" in failed.last_error

    items = client.get("/v1/adapters", params=q).json()["items"]
    assert items[0]["ref"] == "curated/embed-job-sql@1" and items[0]["score"]["cosine"] >= 0.3


def test_readiness_reports_embeddings(client) -> None:
    body = client.get("/readyz").json()
    assert body["checks"]["embeddings"] is True
