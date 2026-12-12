"""Compatibility checks and server profiles (spec §7.4). Owner: workstream B."""

import uuid

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session

from lorahouse import audit
from lorahouse.auth import Principal, public_or_scopes, require_scopes
from lorahouse.auth.deps import get_settings_dep
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.errors import APIError
from lorahouse.schemas.common import ERROR_RESPONSES
from lorahouse.schemas.compat import (
    CompatRequest,
    CompatResponse,
    ServerProfileCreate,
    ServerProfileOut,
    ServerProfilePatch,
)
from lorahouse.services import compat as compat_service

router = APIRouter(responses=ERROR_RESPONSES)


@router.post("/compat", response_model=CompatResponse, tags=["compat"], summary="Check adapters against a profile")
def check_compat(
    body: CompatRequest,
    principal: Principal | None = Depends(public_or_scopes("read")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> CompatResponse:
    """Per-adapter pass/warn/fail plus a pool-level summary."""
    if (body.profile is None) == (body.profile_id is None):
        raise APIError(400, "invalid_request", "Give exactly one of 'profile' or 'profile_id'")
    if body.profile_id is not None:
        spec = compat_service.ProfileSpec.from_row(compat_service.load_profile(session, principal, body.profile_id))
    else:
        assert body.profile is not None
        spec = compat_service.ProfileSpec.from_inline(body.profile)
    return compat_service.run_compat(session, principal, body.adapters, spec, settings)


@router.get(
    "/server-profiles", response_model=list[ServerProfileOut], tags=["server-profiles"], summary="List my profiles"
)
def list_profiles(
    principal: Principal = Depends(require_scopes("pull")), session: Session = Depends(get_session)
) -> list[ServerProfileOut]:
    """Own profiles only."""
    return [ServerProfileOut.model_validate(r) for r in compat_service.list_profiles(session, principal)]


@router.post(
    "/server-profiles",
    response_model=ServerProfileOut,
    status_code=201,
    tags=["server-profiles"],
    summary="Create a profile",
)
def create_profile(
    body: ServerProfileCreate,
    request: Request,
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
) -> ServerProfileOut:
    """Create a server profile."""
    row = compat_service.create_profile(session, principal, body)
    audit.record(
        session, "server_profile.create", principal=principal, target_type="server_profile", target_id=row.id,
        request=request, details={"name": row.name, "base_model": row.base_model},
    )
    return ServerProfileOut.model_validate(row)


@router.get(
    "/server-profiles/{profile_id}", response_model=ServerProfileOut, tags=["server-profiles"], summary="Get a profile"
)
def get_profile(
    profile_id: uuid.UUID,
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
) -> ServerProfileOut:
    """Owner only."""
    return ServerProfileOut.model_validate(compat_service.load_profile(session, principal, profile_id, "not_found"))


@router.patch(
    "/server-profiles/{profile_id}", response_model=ServerProfileOut, tags=["server-profiles"], summary="Edit a profile"
)
def patch_profile(
    profile_id: uuid.UUID,
    body: ServerProfilePatch,
    request: Request,
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
) -> ServerProfileOut:
    """Owner only."""
    row = compat_service.load_profile(session, principal, profile_id, "not_found")
    changes = compat_service.update_profile(session, row, body)
    audit.record(
        session, "server_profile.update", principal=principal, target_type="server_profile", target_id=row.id,
        request=request, details={"fields": sorted(changes)},
    )
    return ServerProfileOut.model_validate(row)


@router.delete("/server-profiles/{profile_id}", status_code=204, tags=["server-profiles"], summary="Delete a profile")
def delete_profile(
    profile_id: uuid.UUID,
    request: Request,
    principal: Principal = Depends(require_scopes("pull")),
    session: Session = Depends(get_session),
) -> Response:
    """409 ``profile_in_use`` while pull jobs are queued."""
    row = compat_service.load_profile(session, principal, profile_id, "not_found")
    removed_jobs = compat_service.delete_profile(session, row)
    audit.record(
        session, "server_profile.delete", principal=principal, target_type="server_profile", target_id=profile_id,
        request=request, details={"name": row.name, "removed_pull_jobs": removed_jobs},
    )
    return Response(status_code=204)
