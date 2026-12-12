"""Pull jobs: creation, expiry, status, and the runner protocol (spec §7.5, §7.6, §10.2).

Owner: workstream C.
"""

import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import Request
from sqlalchemy import func, or_, select, update
from sqlalchemy.orm import Session

from lorahouse import audit
from lorahouse.auth.principal import Principal
from lorahouse.config import Settings
from lorahouse.errors import APIError, not_found
from lorahouse.models import Pool, PullJob, ServerProfile
from lorahouse.models.enums import ActorType, PoolStatus, PullAction, PullJobStatus
from lorahouse.models.server_profile import ALLOWED_MAX_LORA_RANKS
from lorahouse.schemas.common import Notice
from lorahouse.schemas.pools import (
    Manifest,
    PullJobOut,
    PullMemberResult,
    PullRequest,
    RunnerComplete,
    RunnerEvent,
    RunnerJob,
)
from lorahouse.services import compat
from lorahouse.services import pools as pool_service

TERMINAL = frozenset({PullJobStatus.succeeded, PullJobStatus.partial, PullJobStatus.failed, PullJobStatus.expired})
ACTIVE = (PullJobStatus.claimed, PullJobStatus.running)
MAX_EVENTS = 1000
POLL_INTERVAL = 0.5


def _now() -> datetime:
    return datetime.now(UTC)


def runner_online(profile: ServerProfile, settings: Settings, now: datetime | None = None) -> bool:
    """Whether the profile's runner sent a heartbeat within ``LH_RUNNER_OFFLINE_AFTER``.

    Args:
        profile: Server profile.
        settings: App settings.
        now: Clock override.

    Returns:
        True when the runner is considered online.
    """
    if profile.runner_last_seen_at is None:
        return False
    return (now or _now()) - profile.runner_last_seen_at <= timedelta(seconds=settings.runner_offline_after)


def expire_stale_jobs(session: Session, settings: Settings, profile_id: uuid.UUID | None = None) -> int:
    """Expire queued jobs older than ``LH_PULL_JOB_TTL`` and active jobs silent for as long.

    Args:
        session: Open session.
        settings: App settings.
        profile_id: Restrict to one profile.

    Returns:
        Number of expired jobs.
    """
    now = _now()
    cutoff = now - timedelta(seconds=settings.pull_job_ttl)
    stmt = (
        update(PullJob)
        .where(
            or_(
                (PullJob.status == PullJobStatus.queued) & (PullJob.created_at < cutoff),
                PullJob.status.in_(ACTIVE) & (PullJob.updated_at < cutoff),
            )
        )
        .values(status=PullJobStatus.expired, error_code="expired", finished_at=now)
        .execution_options(synchronize_session=False)
    )
    if profile_id is not None:
        stmt = stmt.where(PullJob.server_profile_id == profile_id)
    count = session.execute(stmt).rowcount or 0
    if count:
        session.expire_all()
    return count


def _check_concurrency(session: Session, profile: ServerProfile, settings: Settings) -> None:
    """Enforce ``LH_MAX_CONCURRENT_PULLS`` unfinished jobs per profile (spec §12.5).

    Locks the profile row so concurrent pull requests are counted one at a time.

    Args:
        session: Open session.
        profile: Target server profile.
        settings: App settings.

    Raises:
        APIError: 429 ``too_many_pull_jobs`` when the profile already has the maximum queued or active jobs.
    """
    session.execute(select(ServerProfile.id).where(ServerProfile.id == profile.id).with_for_update())
    expire_stale_jobs(session, settings, profile.id)
    active = session.scalar(
        select(func.count()).select_from(PullJob).where(
            PullJob.server_profile_id == profile.id, PullJob.status.in_((PullJobStatus.queued, *ACTIVE))
        )
    ) or 0
    if active >= settings.max_concurrent_pulls:
        raise APIError(
            429, "too_many_pull_jobs",
            f"Profile '{profile.name}' already has {active} unfinished pull jobs (limit {settings.max_concurrent_pulls})",
            {"active": active, "limit": settings.max_concurrent_pulls}, headers={"Retry-After": "30"},
        )  # fmt: skip


def create_pull_job(
    session: Session, principal: Principal, pool: Pool, body: PullRequest, settings: Settings, request: Request | None = None
) -> PullJob:
    """Validate a pull request and queue a job for the profile's runner.

    The manifest is frozen into the job so a later pool edit does not change it.

    Args:
        session: Open session.
        principal: Caller with ``pull``.
        pool: Readable pool.
        body: Pull request.
        settings: App settings.
        request: Current request, for the audit row.

    Returns:
        The flushed job.

    Raises:
        APIError: 404 profile, 403 ``profile_not_allowed``, 409 ``pool_archived``/``runner_offline``,
            422 ``pool_empty``/``compat_failed``, 429 ``too_many_pull_jobs``.
    """
    profile = pool_service.owned_profile(session, principal, body.profile_id)
    if pool.status == PoolStatus.archived:
        raise APIError(409, "pool_archived", f"Pool '{pool.ref}' is archived")
    resolved = pool_service.resolve_members(session, pool)
    if not resolved:
        raise APIError(422, "pool_empty", f"Pool '{pool.ref}' has no members")
    if body.action == "load":
        failures = pool_service.compat_failures(session, pool, profile, compat.base_model_aliases(settings))
        if failures:
            raise APIError(422, "compat_failed", "Pool is not compatible with the server profile", {"members": failures})
    _check_concurrency(session, profile, settings)
    online = runner_online(profile, settings)
    if body.require_runner and not online:
        raise APIError(409, "runner_offline", f"No runner heartbeat for profile '{profile.name}' in the last "
                       f"{settings.runner_offline_after} s")
    if isinstance(body.preload, list):
        unknown = sorted(set(body.preload) - {r.member.alias for r in resolved})
        if unknown:
            raise APIError(422, "member_not_found", f"Unknown preload aliases: {unknown}", {"aliases": unknown})
    warnings = pool_service.fit_warnings(pool, resolved, [profile]) if body.action == "load" else []
    if not online:
        warnings.append(Notice(code="runner_offline", message="No recent runner heartbeat; the job waits in the queue"))
    manifest = pool_service.build_manifest(session, pool)
    job = PullJob(
        pool_id=pool.id,
        pool_revision=pool.revision,
        server_profile_id=profile.id,
        action=PullAction(body.action),
        options={
            "preload": body.preload,
            "evict_non_pool": body.evict_non_pool,
            "on_alias_conflict": body.on_alias_conflict,
            "controller_url": profile.controller_url,
            "manifest": manifest.model_dump(mode="json"),
        },
        requested_by_user=principal.user.id,
        requested_by_key=principal.api_key.id if principal.api_key else None,
        result={"warnings": [w.model_dump() for w in warnings]},
    )
    session.add(job)
    session.flush()
    audit.record(
        session,
        "pool.pull",
        principal=principal,
        target_type="pull_job",
        target_id=job.id,
        request=request,
        details={"pool": pool.ref, "revision": pool.revision, "profile_id": str(profile.id), "action": body.action},
    )
    return job


def wait_for_job(session: Session, job: PullJob, wait_seconds: int, settings: Settings) -> PullJob:
    """Commit, then poll until the job is terminal or ``wait_seconds`` elapse.

    Args:
        session: Request session (committed between polls so the runner's writes are visible).
        job: The job.
        wait_seconds: Maximum wait.
        settings: App settings.

    Returns:
        The refreshed job.
    """
    session.commit()
    deadline = time.monotonic() + wait_seconds
    while job.status not in TERMINAL and time.monotonic() < deadline:
        time.sleep(min(POLL_INTERVAL, max(deadline - time.monotonic(), 0)))
        expire_stale_jobs(session, settings, job.server_profile_id)
        session.commit()
        session.refresh(job)
    return job


def get_pull_job(session: Session, principal: Principal, job_id: uuid.UUID, settings: Settings) -> PullJob:
    """Return a job visible to its requester (or a curator).

    Args:
        session: Open session.
        principal: Caller.
        job_id: Job id.
        settings: App settings.

    Returns:
        The job.

    Raises:
        APIError: 404 when missing or not requested by the caller.
    """
    job = session.get(PullJob, job_id)
    if job is None or not principal.can_manage(job.requested_by_user):
        raise not_found("Pull job")
    if expire_stale_jobs(session, settings, job.server_profile_id):
        session.refresh(job)
    return job


def pull_job_out(session: Session, job: PullJob) -> PullJobOut:
    """Render a job as the pull response / job status (spec §7.5).

    Args:
        session: Open session.
        job: The job.

    Returns:
        The response schema.
    """
    result = job.result or {}
    pool = session.get(Pool, job.pool_id)
    profile = session.get(ServerProfile, job.server_profile_id)
    health = result.get("controller_health") or {}
    return PullJobOut(
        job_id=job.id,
        status=job.status.value,
        pool_revision=job.pool_revision,
        max_loras=health.get("max_loras", profile.max_loras if profile else None),
        members=[PullMemberResult.model_validate(m) for m in result.get("members", [])],
        warnings=[Notice.model_validate(w) for w in result.get("warnings", [])],
        error_code=job.error_code,
        created_at=job.created_at,
        finished_at=job.finished_at,
        action=job.action.value,
        pool=pool.ref if pool else None,
        profile_id=job.server_profile_id,
        events=job.events or [],
    )


def _as_runner(principal: Principal) -> Principal:
    principal.actor_type = ActorType.runner
    return principal


def heartbeat(session: Session, principal: Principal, profile_id: uuid.UUID) -> ServerProfile:
    """Authorise a runner for a profile and record its heartbeat.

    Args:
        session: Open session.
        principal: Runner key (``pull``; ``profile_ids`` must allow the profile).
        profile_id: Profile served by the runner.

    Returns:
        The profile.

    Raises:
        APIError: 404 when missing or not owned, 403 ``profile_not_allowed``.
    """
    profile = pool_service.owned_profile(session, _as_runner(principal), profile_id)
    profile.runner_last_seen_at = _now()
    session.flush()
    return profile


def claim_next_job(session: Session, principal: Principal, profile: ServerProfile, settings: Settings) -> PullJob | None:
    """Atomically claim the oldest queued job of a profile (``FOR UPDATE SKIP LOCKED``).

    Args:
        session: Open session.
        principal: Runner principal.
        profile: Profile being served.
        settings: App settings.

    Returns:
        The claimed job, or None.
    """
    expire_stale_jobs(session, settings, profile.id)
    job = session.scalar(
        select(PullJob)
        .where(PullJob.server_profile_id == profile.id, PullJob.status == PullJobStatus.queued)
        .order_by(PullJob.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if job is None:
        return None
    job.status = PullJobStatus.claimed
    job.claimed_by_key = principal.api_key.id if principal.api_key else None
    job.started_at = _now()
    session.flush()
    audit.record(session, "pull_job.claim", principal=principal, target_type="pull_job", target_id=job.id)
    return job


def long_poll(
    session: Session, principal: Principal, profile_id: uuid.UUID, wait: int, settings: Settings
) -> PullJob | None:
    """Heartbeat, then claim a job, retrying until ``wait`` seconds elapse.

    Args:
        session: Request session (committed between attempts).
        principal: Runner principal.
        profile_id: Profile served by the runner.
        wait: Long-poll window in seconds.
        settings: App settings.

    Returns:
        The claimed job, or None when the window closed empty.
    """
    profile = heartbeat(session, principal, profile_id)
    deadline = time.monotonic() + wait
    while True:
        job = claim_next_job(session, principal, profile, settings)
        if job is not None or time.monotonic() >= deadline:
            return job
        session.commit()
        time.sleep(min(1.0, max(deadline - time.monotonic(), 0)))


def runner_job(job: PullJob) -> RunnerJob:
    """Build the payload handed to the runner.

    Args:
        job: Claimed job.

    Returns:
        Job id, action, options (without the manifest) and the frozen manifest.
    """
    options = {k: v for k, v in job.options.items() if k != "manifest"}
    return RunnerJob(
        job_id=job.id, action=job.action.value, options=options, manifest=Manifest.model_validate(job.options["manifest"])
    )


def _claimed_job(session: Session, principal: Principal, job_id: uuid.UUID) -> PullJob:
    job = session.scalar(select(PullJob).where(PullJob.id == job_id).with_for_update())
    if job is None:
        raise not_found("Pull job")
    pool_service.owned_profile(session, _as_runner(principal), job.server_profile_id)
    claimer = principal.api_key.id if principal.api_key else None
    if job.status not in ACTIVE or job.claimed_by_key != claimer:
        raise APIError(
            409, "job_not_claimable", f"Job is {job.status.value} and not held by this runner", {"status": job.status.value}
        )
    return job


def append_event(session: Session, principal: Principal, job_id: uuid.UUID, event: RunnerEvent) -> None:
    """Append a runner progress event and mark the job running.

    Args:
        session: Open session.
        principal: Runner principal holding the claim.
        job_id: Job id.
        event: The event.

    Raises:
        APIError: 404, 403 ``profile_not_allowed``, 409 ``job_not_claimable``.
    """
    job = _claimed_job(session, principal, job_id)
    job.status = PullJobStatus.running
    if len(job.events or []) < MAX_EVENTS:
        job.events = [*(job.events or []), {"ts": _now().isoformat(), **event.model_dump(exclude_none=True)}]
    profile = session.get(ServerProfile, job.server_profile_id)
    if profile is not None:
        profile.runner_last_seen_at = _now()
    session.flush()


def complete_job(
    session: Session, principal: Principal, job_id: uuid.UUID, body: RunnerComplete, request: Request | None = None
) -> None:
    """Store the runner's result and refresh the profile's capacity from controller health.

    Args:
        session: Open session.
        principal: Runner principal holding the claim.
        job_id: Job id.
        body: Completion report.
        request: Current request, for the audit row.

    Raises:
        APIError: 404, 403 ``profile_not_allowed``, 409 ``job_not_claimable``.
    """
    job = _claimed_job(session, principal, job_id)
    previous: dict[str, Any] = job.result or {}
    warnings = [*previous.get("warnings", []), *[w.model_dump() for w in body.warnings]]
    job.result = {
        "members": [m.model_dump(mode="json") for m in body.members],
        "controller_health": body.controller_health.model_dump() if body.controller_health else None,
        "warnings": warnings,
    }
    job.status = PullJobStatus(body.status)
    job.error_code = body.error_code
    job.finished_at = _now()
    profile = session.get(ServerProfile, job.server_profile_id)
    if profile is not None:
        profile.runner_last_seen_at = _now()
        health = body.controller_health
        if health is not None and health.max_loras >= 1 and health.max_loras != profile.max_loras:
            profile.max_loras = health.max_loras
        if health is not None and health.max_lora_rank in ALLOWED_MAX_LORA_RANKS:
            profile.max_lora_rank = health.max_lora_rank
    session.flush()
    audit.record(
        session,
        "pull_job.complete",
        principal=principal,
        target_type="pull_job",
        target_id=job.id,
        request=request,
        details={"status": body.status, "error_code": body.error_code, "members": len(body.members)},
    )

