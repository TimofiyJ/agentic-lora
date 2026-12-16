"""Worker loop: claim a job, dispatch to its handler, commit or retry."""

import os
import socket
import threading
import traceback
from datetime import timedelta

import structlog
from sqlalchemy.orm import Session, sessionmaker

from lorahouse.models import Job
from lorahouse.worker import queue
from lorahouse.worker.registry import PermanentJobError, get_handler

log = structlog.get_logger(__name__)


def default_worker_id() -> str:
    """Return ``host:pid`` for ``locked_by``."""
    return f"{socket.gethostname()}:{os.getpid()}"


def run_once(
    session_factory: sessionmaker[Session],
    worker_id: str,
    *,
    kinds: list[str] | None = None,
    lease: timedelta = queue.DEFAULT_LEASE,
) -> Job | None:
    """Claim and process at most one job.

    The claim commits first (so the lease is visible), the handler then runs in
    its own transaction, and success or failure is recorded in a third one.

    Args:
        session_factory: Session factory.
        worker_id: Identifier stored on claimed jobs.
        kinds: Restrict to these kinds.
        lease: Claim lease length.

    Returns:
        The processed job, or None when nothing was runnable.
    """
    with session_factory() as session:
        job = queue.claim(session, worker_id, kinds=kinds, lease=lease)
        session.commit()
    if job is None:
        return None
    bound = log.bind(job_id=str(job.id), kind=job.kind, attempt=job.attempts)
    fn = get_handler(job.kind)
    error: str | None = None
    permanent = False
    if fn is None:
        error, permanent = f"no handler registered for kind {job.kind!r}", True
    else:
        with session_factory() as session:
            try:
                fn(session, job)
                session.commit()
            except PermanentJobError as exc:
                session.rollback()
                error, permanent = f"{type(exc).__name__}: {exc}", True
            except Exception as exc:
                session.rollback()
                error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}"
    with session_factory() as session:
        if error is None:
            queue.complete(session, job)
            bound.info("job_succeeded")
        else:
            status = queue.fail(session, job, error, permanent=permanent)
            bound.warning("job_failed", status=status.value, error=error.splitlines()[0])
        session.commit()
    return job


def run_forever(
    session_factory: sessionmaker[Session],
    *,
    worker_id: str | None = None,
    kinds: list[str] | None = None,
    poll_interval: float = 1.0,
    stop: threading.Event | None = None,
) -> None:
    """Process jobs until ``stop`` is set, sleeping ``poll_interval`` when idle.

    Args:
        session_factory: Session factory.
        worker_id: Defaults to ``host:pid``.
        kinds: Restrict to these kinds.
        poll_interval: Idle sleep in seconds.
        stop: Event that ends the loop.
    """
    worker_id = worker_id or default_worker_id()
    stop = stop or threading.Event()
    log.info("worker_started", worker_id=worker_id, kinds=kinds)
    idle_rounds = 0
    while not stop.is_set():
        try:
            job = run_once(session_factory, worker_id, kinds=kinds)
        except Exception:
            log.exception("worker_iteration_failed")
            job = None
        if job is None:
            idle_rounds += 1
            if idle_rounds % 60 == 1:
                with session_factory() as session:
                    reaped = queue.reap_expired(session)
                    session.commit()
                if reaped:
                    log.warning("jobs_reaped", count=reaped)
            stop.wait(poll_interval)
        else:
            idle_rounds = 0
    log.info("worker_stopped", worker_id=worker_id)
