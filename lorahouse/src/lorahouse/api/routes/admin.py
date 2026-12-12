"""Curator/admin endpoints and the public vocabulary (spec §7.7)."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from lorahouse.auth import Principal, public_or_scopes, require_role
from lorahouse.auth.deps import get_settings_dep
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.models.enums import Role
from lorahouse.schemas.admin import (
    AuditPage,
    AuditQuery,
    RejectRequest,
    ReviewQueueResponse,
    TrustedRequest,
    VocabOut,
)
from lorahouse.schemas.common import ERROR_RESPONSES, StatusResponse
from lorahouse.services import ingest
from lorahouse.vocab import DOMAINS, SPDX_LICENSES, TASKS

router = APIRouter(responses=ERROR_RESPONSES)


@router.get("/admin/review-queue", response_model=ReviewQueueResponse, tags=["admin"], summary="Review queue")
def review_queue(
    principal: Principal = Depends(require_role(Role.curator)), session: Session = Depends(get_session)
) -> ReviewQueueResponse:
    """Pending adapters with injection flags and validation summary."""
    return ingest.review_queue(session)


@router.post(
    "/admin/adapters/{ns}/{name}/approve", response_model=StatusResponse, tags=["admin"], summary="Approve an adapter"
)
def approve(
    ns: str,
    name: str,
    request: Request,
    principal: Principal = Depends(require_role(Role.curator)),
    session: Session = Depends(get_session),
) -> StatusResponse:
    """Set status ``listed``."""
    return StatusResponse(status=ingest.review(session, principal, ns, name, "approve", request=request))


@router.post(
    "/admin/adapters/{ns}/{name}/reject", response_model=StatusResponse, tags=["admin"], summary="Reject an adapter"
)
def reject(
    ns: str,
    name: str,
    body: RejectRequest,
    request: Request,
    principal: Principal = Depends(require_role(Role.curator)),
    session: Session = Depends(get_session),
) -> StatusResponse:
    """Set status ``rejected``."""
    return StatusResponse(status=ingest.review(session, principal, ns, name, "reject", body.reason, request))


@router.post("/admin/users/{user_id}/trusted", response_model=StatusResponse, tags=["admin"], summary="Set trusted")
def set_trusted(
    user_id: uuid.UUID,
    body: TrustedRequest,
    request: Request,
    principal: Principal = Depends(require_role(Role.admin)),
    session: Session = Depends(get_session),
) -> StatusResponse:
    """Toggle ``trusted_publisher``."""
    return StatusResponse(status=ingest.set_trusted(session, principal, user_id, body.trusted, request))


@router.get("/admin/audit", response_model=AuditPage, tags=["admin"], summary="Audit log")
def audit_log(
    params: Annotated[AuditQuery, Query()],
    principal: Principal = Depends(require_role(Role.admin)),
    session: Session = Depends(get_session),
) -> AuditPage:
    """Paginated audit entries, newest first."""
    return ingest.audit_page(session, params)


@router.get("/vocab", response_model=VocabOut, tags=["vocab"], summary="Controlled vocabularies")
def vocab(
    request: Request,
    principal: Principal | None = Depends(public_or_scopes()),
    settings: Settings = Depends(get_settings_dep),
) -> VocabOut:
    """Tasks, domains, supported base models and SPDX licenses."""
    return VocabOut(
        tasks=list(TASKS), domains=list(DOMAINS), base_models=settings.base_models, licenses=sorted(SPDX_LICENSES)
    )
