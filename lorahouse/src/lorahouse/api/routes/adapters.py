"""Adapter search, detail, register, edit, unlist and evals (spec §7.2). Owner: workstreams A/B."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Query, Request, Response
from sqlalchemy.orm import Session

from lorahouse.auth import Principal, public_or_scopes, require_scopes
from lorahouse.auth.deps import get_settings_dep
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.schemas.adapters import (
    AdapterDetail,
    AdapterPatch,
    AdapterRegister,
    AdapterSearchQuery,
    AdapterSearchResponse,
    EvalCreated,
    EvalIn,
    RegisterAccepted,
    UnlistRequest,
    UnlistResponse,
    VersionDetail,
)
from lorahouse.schemas.common import ERROR_RESPONSES, StatusResponse
from lorahouse.services import ingest
from lorahouse.services import search as search_service

router = APIRouter(tags=["adapters"], responses=ERROR_RESPONSES)


@router.get("/adapters", response_model=AdapterSearchResponse, summary="Search and list adapters")
def search_adapters(
    params: Annotated[AdapterSearchQuery, Query()],
    principal: Principal | None = Depends(public_or_scopes("read")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> AdapterSearchResponse:
    """Hybrid semantic + lexical search with hard filters (spec §11)."""
    return search_service.search(session, params, principal, settings)


@router.post("/adapters", response_model=RegisterAccepted, status_code=202, summary="Register an HF repo")
def register_adapter(
    body: AdapterRegister,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> RegisterAccepted:
    """Create an adapter (or a new version) and enqueue ``ingest_register``."""
    return ingest.register(session, principal, body, settings, request)


@router.get("/adapters/{ns}/{name}", response_model=AdapterDetail, summary="Get an adapter")
def get_adapter(
    ns: str,
    name: str,
    principal: Principal | None = Depends(public_or_scopes("read")),
    session: Session = Depends(get_session),
) -> AdapterDetail:
    """Full adapter with card, provenance and versions."""
    return search_service.adapter_detail(session, ns, name, principal)


@router.patch("/adapters/{ns}/{name}", response_model=AdapterDetail, summary="Edit an adapter")
def patch_adapter(
    ns: str,
    name: str,
    body: AdapterPatch,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
) -> AdapterDetail:
    """Update mutable fields; bumps ``card_revision`` and re-embeds."""
    ingest.patch(session, principal, ns, name, body, request)
    return search_service.adapter_detail(session, ns, name, principal)


@router.delete("/adapters/{ns}/{name}", response_model=UnlistResponse, summary="Unlist an adapter")
def unlist_adapter(
    ns: str,
    name: str,
    request: Request,
    body: Annotated[UnlistRequest | None, Body()] = None,
    principal: Principal = Depends(require_scopes("delete")),
    session: Session = Depends(get_session),
) -> UnlistResponse:
    """Hide from search and new pools; never touches HF. Idempotent."""
    return ingest.unlist(session, principal, ns, name, body.reason if body else None, request)


@router.post("/adapters/{ns}/{name}/restore", response_model=StatusResponse, summary="Restore an unlisted adapter")
def restore_adapter(
    ns: str,
    name: str,
    request: Request,
    principal: Principal = Depends(require_scopes("delete")),
    session: Session = Depends(get_session),
) -> StatusResponse:
    """Reverse an unlist."""
    return StatusResponse(status=ingest.restore(session, principal, ns, name, request))


@router.get("/adapters/{ns}/{name}/versions/{v}", response_model=VersionDetail, summary="Get a version")
def get_version(
    ns: str,
    name: str,
    v: str,
    principal: Principal | None = Depends(public_or_scopes("read")),
    session: Session = Depends(get_session),
) -> VersionDetail:
    """Version fields, validation report, evals and download block. ``v`` is an integer or ``latest``."""
    return ingest.version_detail(session, principal, ns, name, v)


@router.post(
    "/adapters/{ns}/{name}/versions/{v}/evals", response_model=EvalCreated, status_code=201, summary="Add an eval"
)
def add_eval(
    ns: str,
    name: str,
    v: str,
    body: EvalIn,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
) -> EvalCreated:
    """Attach a self-reported eval to a version."""
    return ingest.add_eval(session, principal, ns, name, v, body, request)


@router.delete("/evals/{eval_id}", status_code=204, summary="Delete an eval")
def delete_eval(
    eval_id: uuid.UUID,
    request: Request,
    principal: Principal = Depends(require_scopes("write")),
    session: Session = Depends(get_session),
) -> Response:
    """Delete an eval the caller owns."""
    ingest.delete_eval(session, principal, eval_id, request)
    return Response(status_code=204)
