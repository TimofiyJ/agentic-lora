"""Runner protocol: long-poll jobs, events, completion (spec §7.6). Owner: workstream C."""

import uuid

from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy.orm import Session

from lorahouse.auth import Principal, require_scopes
from lorahouse.auth.deps import get_settings_dep
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.schemas.common import ERROR_RESPONSES
from lorahouse.schemas.pools import RunnerComplete, RunnerEvent, RunnerJob
from lorahouse.services import pull_jobs

router = APIRouter(prefix="/runner", tags=["runner"], responses=ERROR_RESPONSES)


@router.get(
    "/jobs/next",
    response_model=RunnerJob,
    responses={204: {"description": "No job within the wait window"}},
    summary="Long-poll the next pull job (also the heartbeat)",
)
def next_job(
    profile_id: uuid.UUID = Query(...),
    wait: int = Query(30, ge=0, le=60),
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> RunnerJob | Response:
    """Claims a queued job for the key's profile; actor type ``runner``."""
    job = pull_jobs.long_poll(session, principal, profile_id, wait, settings)
    if job is None:
        return Response(status_code=204)
    return pull_jobs.runner_job(job)


@router.post("/jobs/{job_id}/events", status_code=204, summary="Report a job event")
def job_event(
    job_id: uuid.UUID,
    body: RunnerEvent,
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
) -> Response:
    """Append to ``pull_jobs.events``."""
    pull_jobs.append_event(session, principal, job_id, body)
    return Response(status_code=204)


@router.post("/jobs/{job_id}/complete", status_code=204, summary="Complete a job")
def complete_job(
    job_id: uuid.UUID,
    body: RunnerComplete,
    request: Request,
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
) -> Response:
    """Store the result and refresh ``server_profiles.max_loras``."""
    pull_jobs.complete_job(session, principal, job_id, body, request)
    return Response(status_code=204)
