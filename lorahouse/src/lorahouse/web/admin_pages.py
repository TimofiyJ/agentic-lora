"""Curator review queue (approve/reject) and the admin audit log viewer."""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from sqlalchemy import select
from starlette.datastructures import FormData

from lorahouse.errors import APIError
from lorahouse.models import ApiKey, User
from lorahouse.models.enums import Role
from lorahouse.schemas.admin import AuditQuery, RejectRequest
from lorahouse.services import ingest
from lorahouse.web import forms
from lorahouse.web.agent_view import (
    UNTRUSTED_NOTE,
    AgentCall,
    Rail,
    preview,
    query_path,
)
from lorahouse.web.page import PageCtx, html_page, page_ctx, read_form

router = APIRouter(include_in_schema=False)

CURATOR_ONLY = "Agents cannot approve or reject: these endpoints need a curator's browser session (spec §12.2)."


@router.get("/admin/review", summary="Review queue")
@html_page
def review_page(pg: PageCtx = Depends(page_ctx)) -> Response:
    """Pending adapters with injection flags and validation counts."""
    pg.require_role(Role.curator)
    queue = ingest.review_queue(pg.session)
    first = queue.items[0].ref if queue.items else "<ns>/<name>"
    rail = Rail(
        calls=[
            AgentCall("GET", "/v1/admin/review-queue", auth="session", mcp_note=CURATOR_ONLY, result=preview(queue)),
            AgentCall("POST", f"/v1/admin/adapters/{first}/approve", auth="session", mcp_note=CURATOR_ONLY,
                      result={"status": "listed"}),
            AgentCall("POST", f"/v1/admin/adapters/{first}/reject", auth="session", body={"reason": "…"},
                      mcp_note=CURATOR_ONLY, result={"status": "rejected"}),
        ],
        notes=[UNTRUSTED_NOTE],
    )  # fmt: skip
    return pg.render("admin/review.html", active="review", rail=rail, queue=queue)


@router.post("/admin/review/{ns}/{name}/approve", summary="Approve an adapter")
@html_page
def approve(ns: str, name: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Set ``listed``."""
    pg.mutate(form)
    principal = pg.require_role(Role.curator)
    status = ingest.review(pg.session, principal, ns, name, "approve", request=pg.request)
    pg.flash(f"Approved {ns}/{name}: {status}.")
    return pg.redirect("/admin/review")


@router.post("/admin/review/{ns}/{name}/reject", summary="Reject an adapter")
@html_page
def reject(ns: str, name: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Set ``rejected`` with a reason shown to the owner."""
    pg.mutate(form)
    principal = pg.require_role(Role.curator)
    body = RejectRequest.model_validate({"reason": forms.text(form, "reason")})
    status = ingest.review(pg.session, principal, ns, name, "reject", body.reason, pg.request)
    pg.flash(f"Rejected {ns}/{name}: {status}.", "warn")
    return pg.redirect("/admin/review")


@router.get("/admin/audit", summary="Audit log")
@html_page
def audit_page(pg: PageCtx = Depends(page_ctx)) -> Response:
    """Filterable audit log, newest first (admins, like ``GET /v1/admin/audit``)."""
    pg.require_role(Role.admin)
    qp = pg.request.query_params
    since_raw = qp.get("since") or None
    try:
        since = datetime.fromisoformat(since_raw) if since_raw else None
    except ValueError as exc:
        raise APIError(400, "invalid_filter", "since must be an ISO date or datetime", {"since": since_raw}) from exc
    query = AuditQuery(actor=qp.get("actor") or None, action=qp.get("action") or None, target=qp.get("target") or None,
                       since=since, cursor=qp.get("cursor") or None)  # fmt: skip
    page = ingest.audit_page(pg.session, query)
    user_ids = {e.actor_user_id for e in page.items if e.actor_user_id}
    key_ids = {e.actor_api_key_id for e in page.items if e.actor_api_key_id}
    users = dict(pg.session.execute(select(User.id, User.hf_username).where(User.id.in_(user_ids))).all()) if user_ids else {}
    keys: dict[Any, Any] = (
        {k.id: k for k in pg.session.scalars(select(ApiKey).where(ApiKey.id.in_(key_ids)))} if key_ids else {}
    )
    filters = {"actor": query.actor, "action": query.action, "target": query.target, "since": since_raw}
    next_url = query_path("/admin/audit", {**filters, "cursor": page.next_cursor}) if page.next_cursor else None
    rail = Rail(
        calls=[
            AgentCall("GET", query_path("/v1/admin/audit", {**filters, "cursor": query.cursor}), auth="session",
                      mcp_note="Admin session only; not exposed over MCP.", result=preview(page)),
        ],
        notes=["Every mutation, login and authorisation denial is recorded here (spec §12.3)."],
    )  # fmt: skip
    return pg.render(
        "admin/audit.html", active="audit", rail=rail, page=page, users=users, keys=keys, filters=filters,
        next_url=next_url,
    )  # fmt: skip
