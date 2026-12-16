"""Generic job queue operations on the ``jobs`` table.

All functions take a session and leave committing to the caller, so a claim
can be held open in a transaction (``SKIP LOCKED`` keeps other claimers off it).
"""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from lorahouse.models import Job
from lorahouse.models.enums import JobStatus

DEFAULT_LEASE = timedelta(minutes=5)
BACKOFF_BASE_SECONDS = 10


def enqueue(
    session: Session,
    kind: str,
    payload: dict[str, Any] | None = None,
    *,
    run_after: datetime | None = None,
    max_attempts: int | None = None,
) -> Job:
    """Insert a queued job.

    Args:
        session: Open session.
        kind: Job kind (must have a registered handler by the time it runs).
        payload: JSON payload.
        run_after: Earliest start time; defaults to now.
        max_attempts: Override of the default 3 attempts.

    Returns:
        The flushed job.
    """
    job = Job(kind=kind, payload=payload or {}, status=JobStatus.queued)
    if run_after is not None:
        job.run_after = run_after
    if max_attempts is not None:
        job.max_attempts = max_attempts
    session.add(job)
    session.flush()
    return job


def claim(
    session: Session,
    worker_id: str,
    *,
    kinds: list[str] | None = None,
    lease: timedelta = DEFAULT_LEASE,
    now: datetime | None = None,
) -> Job | None:
    """Atomically claim the next runnable job.

    Runnable means queued with ``run_after <= now``, or running with an expired
    lease and attempts left. Uses ``FOR UPDATE SKIP LOCKED`` so concurrent
    claimers never get the same row.

    Args:
        session: Open session; the caller commits.
        worker_id: Identifier stored in ``locked_by``.
        kinds: Restrict to these kinds; an empty list claims nothing.
        lease: How long the claim is held before another worker may take it.
        now: Clock override for tests.

    Returns:
        The claimed job (status ``running``, attempts incremented) or None.
    """
    now = now or datetime.now(UTC)
    runnable = or_(
        and_(Job.status == JobStatus.queued, Job.run_after <= now),
        and_(Job.status == JobStatus.running, Job.locked_until < now, Job.attempts < Job.max_attempts),
    )
    candidate = select(Job.id).where(runnable).order_by(Job.run_after, Job.created_at).limit(1)
    if kinds is not None:
        candidate = candidate.where(Job.kind.in_(kinds))
    candidate = candidate.with_for_update(skip_locked=True)
    stmt = (
        update(Job)
        .where(Job.id == candidate.scalar_subquery())
        .values(
            status=JobStatus.running,
            attempts=Job.attempts + 1,
            locked_until=now + lease,
            locked_by=worker_id,
            updated_at=now,
        )
        .returning(Job)
        .execution_options(synchronize_session=False)
    )
    return session.scalars(stmt).one_or_none()


def complete(session: Session, job: Job, now: datetime | None = None) -> None:
    """Mark a job succeeded.

    Args:
        session: Open session; the caller commits.
        job: The claimed job.
        now: Clock override.
    """
    now = now or datetime.now(UTC)
    _set(session, job.id, status=JobStatus.succeeded, locked_until=None, finished_at=now, last_error=None)


def fail(session: Session, job: Job, error: str, *, permanent: bool = False, now: datetime | None = None) -> JobStatus:
    """Record a failure and either requeue with exponential backoff or fail for good.

    Args:
        session: Open session; the caller commits.
        job: The claimed job (its ``attempts`` already counts this run).
        error: Error text stored in ``last_error`` (truncated to 2000 chars).
        permanent: Skip remaining attempts.
        now: Clock override.

    Returns:
        The resulting status (``queued`` or ``failed``).
    """
    now = now or datetime.now(UTC)
    error = error[:2000]
    if permanent or job.attempts >= job.max_attempts:
        _set(session, job.id, status=JobStatus.failed, locked_until=None, finished_at=now, last_error=error)
        return JobStatus.failed
    delay = timedelta(seconds=BACKOFF_BASE_SECONDS * 2 ** (job.attempts - 1))
    _set(session, job.id, status=JobStatus.queued, locked_until=None, run_after=now + delay, last_error=error)
    return JobStatus.queued


def reap_expired(session: Session, now: datetime | None = None) -> int:
    """Fail running jobs whose lease expired after their last allowed attempt.

    Args:
        session: Open session; the caller commits.
        now: Clock override.

    Returns:
        Number of jobs failed.
    """
    now = now or datetime.now(UTC)
    result = session.execute(
        update(Job)
        .where(Job.status == JobStatus.running, Job.locked_until < now, Job.attempts >= Job.max_attempts)
        .values(status=JobStatus.failed, locked_until=None, finished_at=now, last_error="lease expired", updated_at=now)
        .execution_options(synchronize_session=False)
    )
    return result.rowcount or 0


def _set(session: Session, job_id: uuid.UUID, **values: Any) -> None:
    session.execute(
        update(Job)
        .where(Job.id == job_id)
        .values(updated_at=datetime.now(UTC), **values)
        .execution_options(synchronize_session=False)
    )
