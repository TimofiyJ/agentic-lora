"""Postgres job queue: claim, SKIP LOCKED concurrency, retry and dispatch."""

import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from lorahouse.db import make_sessionmaker
from lorahouse.models import Job
from lorahouse.models.enums import JobStatus
from lorahouse.worker import queue, registry
from lorahouse.worker.loop import run_once


@pytest.fixture
def factory(engine: Engine) -> Iterator[sessionmaker[Session]]:
    """Real committing sessions; the jobs table is emptied afterwards."""
    sm = make_sessionmaker(engine)
    with sm() as s:
        s.execute(text("DELETE FROM jobs"))
        s.commit()
    yield sm
    with sm() as s:
        s.execute(text("DELETE FROM jobs"))
        s.commit()


def _enqueue(sm: sessionmaker[Session], n: int, kind: str = "test_kind") -> list:
    with sm() as s:
        ids = [queue.enqueue(s, kind, {"i": i}).id for i in range(n)]
        s.commit()
    return ids


def test_open_claim_is_skipped(factory) -> None:
    first, second = _enqueue(factory, 2)
    a, b = factory(), factory()
    try:
        job_a = queue.claim(a, "worker-a")
        job_b = queue.claim(b, "worker-b")
        assert job_a is not None and job_b is not None
        assert {job_a.id, job_b.id} == {first, second}
        assert queue.claim(factory(), "worker-c") is None
        a.commit()
        b.commit()
    finally:
        a.close()
        b.close()
    with factory() as s:
        rows = s.query(Job).all()
        assert {r.status for r in rows} == {JobStatus.running}
        assert {r.locked_by for r in rows} == {"worker-a", "worker-b"} and all(r.attempts == 1 for r in rows)


def test_two_concurrent_claimers_never_double_claim(factory) -> None:
    ids = set(_enqueue(factory, 40))
    claimed: dict[str, list] = {"a": [], "b": []}
    barrier = threading.Barrier(2)

    def worker(name: str) -> None:
        barrier.wait()
        while True:
            with factory() as s:
                job = queue.claim(s, name)
                s.commit()
            if job is None:
                return
            claimed[name].append(job.id)

    threads = [threading.Thread(target=worker, args=(n,)) for n in claimed]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    everything = claimed["a"] + claimed["b"]
    assert len(everything) == len(set(everything)) == 40
    assert set(everything) == ids


def test_run_after_and_kind_filter(factory) -> None:
    with factory() as s:
        queue.enqueue(s, "later", run_after=datetime.now(UTC) + timedelta(hours=1))
        queue.enqueue(s, "other")
        s.commit()
    with factory() as s:
        assert queue.claim(s, "w", kinds=["later"]) is None
        assert queue.claim(s, "w", kinds=[]) is None
        job = queue.claim(s, "w", kinds=["other", "later"])
        assert job is not None and job.kind == "other"
        s.commit()


def test_retry_with_backoff_then_fail(factory) -> None:
    calls: list[int] = []

    def flaky(session: Session, job: Job) -> None:
        calls.append(job.attempts)
        raise RuntimeError("hf down")

    registry.register("flaky", flaky)
    try:
        (job_id,) = _enqueue(factory, 1, "flaky")
        assert run_once(factory, "w", kinds=["flaky"]) is not None
        with factory() as s:
            job = s.get(Job, job_id)
            assert job.status == JobStatus.queued and job.attempts == 1
            assert "hf down" in job.last_error and job.run_after > datetime.now(UTC)
            s.execute(text("UPDATE jobs SET run_after = now() - interval '1 second'"))
            s.commit()
        run_once(factory, "w", kinds=["flaky"])
        with factory() as s:
            s.execute(text("UPDATE jobs SET run_after = now() - interval '1 second'"))
            s.commit()
        run_once(factory, "w", kinds=["flaky"])
        with factory() as s:
            job = s.get(Job, job_id)
            assert job.status == JobStatus.failed and job.attempts == 3 and job.finished_at is not None
        assert calls == [1, 2, 3]
        assert run_once(factory, "w", kinds=["flaky"]) is None
    finally:
        registry.unregister("flaky")


def test_success_commits_handler_work(factory) -> None:
    def ok(session: Session, job: Job) -> None:
        session.execute(text("SELECT 1"))

    registry.register("ok_kind", ok)
    try:
        (job_id,) = _enqueue(factory, 1, "ok_kind")
        run_once(factory, "w")
        with factory() as s:
            job = s.get(Job, job_id)
            assert job.status == JobStatus.succeeded and job.locked_until is None
    finally:
        registry.unregister("ok_kind")


def test_permanent_error_and_missing_handler(factory) -> None:
    def bad(session: Session, job: Job) -> None:
        raise registry.PermanentJobError("invalid payload")

    registry.register("bad_kind", bad)
    try:
        bad_id, orphan_id = _enqueue(factory, 1, "bad_kind")[0], _enqueue(factory, 1, "orphan_kind")[0]
        run_once(factory, "w")
        run_once(factory, "w")
        with factory() as s:
            assert s.get(Job, bad_id).status == JobStatus.failed
            orphan = s.get(Job, orphan_id)
            assert orphan.status == JobStatus.failed and "no handler" in orphan.last_error
    finally:
        registry.unregister("bad_kind")


def test_expired_lease_is_reclaimed_then_reaped(factory) -> None:
    (job_id,) = _enqueue(factory, 1)
    now = datetime.now(UTC)
    with factory() as s:
        queue.claim(s, "dead-worker", lease=timedelta(seconds=1), now=now)
        s.commit()
    with factory() as s:
        assert queue.claim(s, "w2", now=now) is None
        job = queue.claim(s, "w2", now=now + timedelta(seconds=5))
        assert job is not None and job.id == job_id and job.attempts == 2
        s.execute(text("UPDATE jobs SET attempts = max_attempts"))
        s.commit()
    with factory() as s:
        assert queue.reap_expired(s, now=now + timedelta(hours=1)) == 1
        s.commit()
        assert s.get(Job, job_id).status == JobStatus.failed


def test_duplicate_handler_rejected() -> None:
    def a(session: Session, job: Job) -> None: ...

    def b(session: Session, job: Job) -> None: ...

    registry.register("dup", a)
    try:
        registry.register("dup", a)
        with pytest.raises(ValueError):
            registry.register("dup", b)
    finally:
        registry.unregister("dup")
