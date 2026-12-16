"""The runner's outbound-only long-poll loop."""

import threading
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import structlog

from lorahouse.runner.clients import ControllerClient, JobGone, LoRAHouseAPI
from lorahouse.runner.executor import JobExecutor

log = structlog.get_logger(__name__)

ControllerFactory = Callable[[dict[str, Any]], ControllerClient]


def process_job(api: LoRAHouseAPI, controller: ControllerClient, job: dict[str, Any]) -> dict[str, Any] | None:
    """Execute a claimed job and report its completion.

    Args:
        api: LoRA House runner API.
        controller: Controller client for the job's profile.
        job: ``RunnerJob`` payload.

    Returns:
        The completion report, or None when the claim was lost mid-job.
    """
    job_id = str(job["job_id"])
    bound = log.bind(job_id=job_id, action=job.get("action"))

    def emit(step: str, alias: str | None = None, status: str = "ok", ms: int | None = None, message: str | None = None) -> None:
        bound.info("runner_step", step=step, alias=alias, status=status, ms=ms, message=message)
        event = {"step": step, "status": status, "alias": alias, "ms": ms, "message": message[:1000] if message else None}
        api.event(job_id, {k: v for k, v in event.items() if v is not None})

    try:
        report = JobExecutor(controller, emit).run(job)
    except JobGone:
        bound.warning("runner_job_gone")
        return None
    except Exception as exc:
        bound.exception("runner_job_crashed")
        report = {"status": "failed", "members": [], "warnings": [], "error_code": "runner_error"}
        try:
            emit("runner", status="error", message=f"{type(exc).__name__}: {exc}")
        except JobGone:
            return None
    if not api.complete(job_id, report):
        bound.error("runner_complete_not_accepted")
    bound.info("runner_job_done", status=report["status"], error_code=report.get("error_code"))
    return report


def run_once(api: LoRAHouseAPI, controller_for: ControllerFactory, profile_id: uuid.UUID, wait: int) -> dict[str, Any] | None:
    """Long-poll once and process at most one job.

    Args:
        api: LoRA House runner API.
        controller_for: Builds the controller client for a job.
        profile_id: Profile served by this runner.
        wait: Long-poll window in seconds.

    Returns:
        The completion report, or None when no job arrived.
    """
    job = api.next_job(profile_id, wait)
    if job is None:
        return None
    return process_job(api, controller_for(job), job)


def run_forever(
    api: LoRAHouseAPI,
    controller_for: ControllerFactory,
    profile_id: uuid.UUID,
    wait: int,
    stop: threading.Event | None = None,
) -> None:
    """Poll until ``stop`` is set, backing off exponentially on API errors.

    Args:
        api: LoRA House runner API.
        controller_for: Builds the controller client for a job.
        profile_id: Profile served by this runner.
        wait: Long-poll window in seconds.
        stop: Optional stop flag.
    """
    stop = stop or threading.Event()
    backoff = 1.0
    while not stop.is_set():
        try:
            run_once(api, controller_for, profile_id, wait)
            backoff = 1.0
        except httpx.HTTPStatusError as exc:
            log.error("runner_poll_rejected", status=exc.response.status_code, body=exc.response.text[:300])
            stop.wait(backoff)
            backoff = min(backoff * 2, 60.0)
        except httpx.HTTPError as exc:
            log.warning("runner_poll_failed", error=str(exc))
            stop.wait(backoff)
            backoff = min(backoff * 2, 60.0)
        if wait == 0:
            stop.wait(1.0)
