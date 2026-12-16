"""Pools, manifests, controller-config export and pull (spec §7.5, §10). Owner: workstream C."""

import json
import uuid
from typing import Annotated, Literal

import yaml
from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy.orm import Session

from lorahouse.auth import Principal, public_or_scopes, require_scopes
from lorahouse.auth.deps import get_settings_dep
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.errors import APIError
from lorahouse.schemas.common import ERROR_RESPONSES, StatusResponse
from lorahouse.schemas.pools import (
    PoolCreate,
    PoolListQuery,
    PoolListResponse,
    PoolOut,
    PoolPatch,
    PullJobOut,
    PullRequest,
)
from lorahouse.services import compat, pull_jobs
from lorahouse.services import pools as pool_service

router = APIRouter(tags=["pools"], responses=ERROR_RESPONSES)

_YAML = {
    200: {
        "content": {
            "application/yaml": {"schema": {"type": "string"}},
            "application/json": {"schema": {"type": "object"}},
        }
    }
}


def _yaml_response(document: dict) -> Response:
    return Response(yaml.safe_dump(document, sort_keys=False, allow_unicode=True), media_type="application/yaml")


@router.get("/pools", response_model=PoolListResponse, summary="List pools")
def list_pools(
    params: Annotated[PoolListQuery, Query()],
    principal: Principal | None = Depends(public_or_scopes("read")),
    session: Session = Depends(get_session),
) -> PoolListResponse:
    """Public pools, plus the caller's private ones."""
    return PoolListResponse(items=pool_service.list_pools(session, principal, params))


@router.post("/pools", response_model=PoolOut, status_code=201, summary="Create a pool")
def create_pool(
    body: PoolCreate,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
) -> PoolOut:
    """Create a pool with pinned members (public by default from the UI, private via API keys)."""
    pool = pool_service.create_pool(session, principal, body, request)
    return pool_service.pool_out(session, principal, pool)


@router.get("/pools/{ns}/{name}", response_model=PoolOut, summary="Get a pool")
def get_pool(
    ns: str,
    name: str,
    profile_id: uuid.UUID | None = Query(None, description="Add per-member compat against one of your profiles"),
    principal: Principal | None = Depends(public_or_scopes("read")),
    session: Session = Depends(get_session),
) -> PoolOut:
    """Pool with members, cards, compat summary and fit warnings."""
    pool = pool_service.get_readable_pool(session, principal, ns, name)
    profile = pool_service.owned_profile(session, principal, profile_id) if profile_id else None
    return pool_service.pool_out(session, principal, pool, profile)


@router.patch("/pools/{ns}/{name}", response_model=PoolOut, summary="Edit a pool")
def patch_pool(
    ns: str,
    name: str,
    body: PoolPatch,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
) -> PoolOut:
    """Add/remove members, reprioritise; bumps ``revision``."""
    pool = pool_service.get_owned_pool(session, principal, ns, name)
    pool = pool_service.update_pool(session, principal, pool, body, request)
    return pool_service.pool_out(session, principal, pool)


@router.delete("/pools/{ns}/{name}", response_model=StatusResponse, summary="Archive a pool")
def archive_pool(
    ns: str,
    name: str,
    request: Request,
    principal: Principal = Depends(require_scopes("delete")),
    session: Session = Depends(get_session),
) -> StatusResponse:
    """Archive (reversible via PATCH ``{"status":"active"}``)."""
    pool = pool_service.get_owned_pool(session, principal, ns, name)
    pool_service.archive_pool(session, principal, pool, request)
    return StatusResponse(status="archived")


@router.get("/pools/{ns}/{name}/manifest", response_class=Response, responses=_YAML, summary="Pool manifest (YAML)")
def get_manifest(
    ns: str,
    name: str,
    request: Request,
    format: Literal["yaml", "json"] | None = Query(None, description="Defaults to YAML unless Accept asks for JSON"),
    principal: Principal | None = Depends(public_or_scopes("read")),
    session: Session = Depends(get_session),
) -> Response:
    """Pinned manifest (spec §10.1)."""
    pool = pool_service.get_readable_pool(session, principal, ns, name)
    document = pool_service.manifest_document(pool_service.build_manifest(session, pool))
    wants_json = format == "json" or (format is None and "application/json" in request.headers.get("accept", ""))
    if wants_json:
        return Response(json.dumps(document), media_type="application/json")
    return _yaml_response(document)


@router.get(
    "/pools/{ns}/{name}/controller-config",
    response_class=Response,
    responses=_YAML,
    summary="adapters.yaml fragment for a manual merge",
)
def get_controller_config(
    ns: str,
    name: str,
    profile_id: uuid.UUID = Query(...),
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> Response:
    """Controller entries per spec §10.3 (pinned HF sources; the controller downloads them)."""
    pool = pool_service.get_readable_pool(session, principal, ns, name)
    profile = pool_service.owned_profile(session, principal, profile_id)
    failures = pool_service.compat_failures(session, pool, profile, compat.base_model_aliases(settings))
    if failures:
        raise APIError(422, "compat_failed", "Pool is not compatible with the server profile", {"members": failures})
    return _yaml_response(pool_service.controller_config(pool_service.build_manifest(session, pool)))


@router.post(
    "/pools/{ns}/{name}/pull",
    response_model=PullJobOut,
    responses={202: {"model": PullJobOut, "description": "Still running"}},
    summary="Pull a pool to a server",
)
def pull_pool(
    ns: str,
    name: str,
    body: PullRequest,
    request: Request,
    response: Response,
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> PullJobOut:
    """Queue a pull job for the runner; waits up to ``wait_seconds`` (200 when finished, else 202)."""
    pool = pool_service.get_readable_pool(session, principal, ns, name)
    job = pull_jobs.create_pull_job(session, principal, pool, body, settings, request)
    job = pull_jobs.wait_for_job(session, job, body.wait_seconds, settings)
    response.status_code = 200 if job.status in pull_jobs.TERMINAL else 202
    return pull_jobs.pull_job_out(session, job)


@router.get("/pull-jobs/{job_id}", response_model=PullJobOut, summary="Get a pull job")
def get_pull_job(
    job_id: uuid.UUID,
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> PullJobOut:
    """Requester only; includes the runner's per-step events."""
    return pull_jobs.pull_job_out(session, pull_jobs.get_pull_job(session, principal, job_id, settings))
