"""Pools: list, builder, detail with GPU slot plan and rank budget, members, manifest preview and pull."""

import string
import uuid
from typing import Any

import yaml
from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import select
from starlette.datastructures import FormData

from lorahouse.errors import APIError
from lorahouse.models import PullJob
from lorahouse.schemas.pools import (
    PoolCreate,
    PoolListQuery,
    PoolListResponse,
    PoolMemberOut,
    PoolPatch,
    PullRequest,
)
from lorahouse.services import pools as pool_service
from lorahouse.services import pull_jobs
from lorahouse.web import forms
from lorahouse.web.agent_view import (
    UNTRUSTED_NOTE,
    AgentCall,
    Rail,
    compact,
    preview,
    query_path,
)
from lorahouse.web.catalog import selected_profile
from lorahouse.web.page import PageCtx, html_page, page_ctx, read_form

router = APIRouter(include_in_schema=False)

MAX_SLOTS_SHOWN = 16
TERMINAL = frozenset(s.value for s in pull_jobs.TERMINAL)
PIN_NOTE = "Revisions are pinned SHAs: an agent pulling this pool tomorrow loads byte-identical weights."


def _slot_label(i: int) -> str:
    return string.ascii_uppercase[i] if i < 26 else f"#{i + 1}"


def slot_plan(members: list[PoolMemberOut], max_loras: int) -> dict[str, Any]:
    """Predict GPU LoRA slot use: preload by priority up to ``max_loras``; rank-0 passthroughs take no slot.

    Args:
        members: Pool members.
        max_loras: Server ``max_loras``.

    Returns:
        ``slots`` (shown slots with their member or None), ``assign`` (alias to slot label or ``lazy``),
        ``lazy`` (members registered for lazy loading), ``used`` and ``hidden_free``.
    """
    ordered = sorted(members, key=lambda m: (m.preload_priority, m.alias))
    lora = [m for m in ordered if m.rank != 0]
    shown = min(max_loras, MAX_SLOTS_SHOWN)
    slots = [{"label": _slot_label(i), "member": lora[i] if i < len(lora) else None} for i in range(shown)]
    assign = {m.alias: _slot_label(i) for i, m in enumerate(lora[:max_loras])}
    assign.update({m.alias: "lazy" for m in lora[max_loras:]})
    used = min(len(lora), max_loras)
    return {"slots": slots, "assign": assign, "lazy": lora[max_loras:], "used": used,
            "hidden_free": max(0, max_loras - max(shown, used))}  # fmt: skip


@router.get("/pools", summary="Pools")
@html_page
def pools_list(pg: PageCtx = Depends(page_ctx)) -> Response:
    """Public pools plus the caller's own."""
    qp = pg.request.query_params
    query = PoolListQuery(q=(qp.get("q") or "").strip() or None, base_model=qp.get("base_model") or None,
                          owner=qp.get("owner") or None)  # fmt: skip
    items = pool_service.list_pools(pg.session, pg.principal, query)
    rail = Rail(
        calls=[
            AgentCall(
                "GET", query_path("/v1/pools", query.model_dump()), scope="read",
                mcp_note="No MCP list tool: agents call get_pool with a ref, or build one with create_pool.",
                result=preview(PoolListResponse(items=items)),
            )  # fmt: skip
        ]
    )
    return pg.render("pools/list.html", active="pools", rail=rail, items=items, query=query)


def _new_pool_rail(values: dict[str, Any]) -> Rail:
    members = values.get("members") or [{"adapter": "curated/qwen25-sql@1", "alias": "sql", "preload_priority": 1}]
    body = {"name": values.get("name") or "my-pool", "description": values.get("description") or "",
            "base_model": values.get("base_model") or "Qwen/Qwen2.5-7B-Instruct",
            "visibility": values.get("visibility") or "public", "members": members}  # fmt: skip
    mcp_members = [compact({"ref": m["adapter"], "alias": m["alias"], "preload_priority": m.get("preload_priority")}) for m in members]
    mcp_args = {**{k: v for k, v in body.items() if k != "members"}, "members": mcp_members}
    return Rail(
        calls=[AgentCall("POST", "/v1/pools", scope="write", body=body, mcp_tool="create_pool", mcp_args=mcp_args)],
        notes=["Members are pinned at add time: @latest resolves to the highest valid version now."],
    )


@router.get("/pools/new", summary="Pool builder")
@html_page
def pool_new(pg: PageCtx = Depends(page_ctx)) -> Response:
    """Builder form; ``?add=<ref>&base_model=`` pre-fills the first member."""
    pg.require_user()
    qp = pg.request.query_params
    add = qp.get("add") or ""
    values: dict[str, Any] = {"base_model": qp.get("base_model") or "", "visibility": "public", "name": "", "description": ""}
    if add:
        values["members"] = [{"adapter": add, "alias": forms.default_alias(add), "preload_priority": 1}]
    return pg.render(
        "pools/new.html", active="pools", rail=_new_pool_rail(values), values=values, rows=forms.MEMBER_ROWS,
        base_models=pg.settings.base_models, error=None,
    )  # fmt: skip


@router.post("/pools/new", summary="Create a pool")
@html_page
def pool_create(form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Create the pool, or re-render the builder with the error."""
    principal = pg.mutate(form)
    values = {"name": forms.text(form, "name"), "description": forms.text(form, "description"),
              "base_model": forms.text(form, "base_model"), "visibility": forms.text(form, "visibility") or "public",
              "members": forms.member_rows(form)}  # fmt: skip
    try:
        pool = pool_service.create_pool(pg.session, principal, PoolCreate.model_validate(values), pg.request)
    except (APIError, ValidationError) as exc:
        pg.session.rollback()
        return pg.render(
            "pools/new.html", active="pools", rail=_new_pool_rail(values), values=values, rows=forms.MEMBER_ROWS,
            base_models=pg.settings.base_models, error=forms.form_error(exc), status=422,
        )  # fmt: skip
    pg.flash(f"Created pool {pool.ref} (revision {pool.revision}).")
    return pg.redirect(f"/p/{pool.namespace}/{pool.name}")


def _last_job(pg: PageCtx, pool_id: uuid.UUID) -> PullJob | None:
    if pg.principal is None:
        return None
    return pg.session.scalar(
        select(PullJob)
        .where(PullJob.pool_id == pool_id, PullJob.requested_by_user == pg.principal.user.id)
        .order_by(PullJob.created_at.desc())
        .limit(1)
    )


@router.get("/p/{ns}/{name}", summary="Pool detail")
@html_page
def pool_page(ns: str, name: str, pg: PageCtx = Depends(page_ctx)) -> Response:
    """Members, GPU slot plan against a profile, rank budget, warnings, manifest preview and pull."""
    principal = pg.principal
    pool = pool_service.get_readable_pool(pg.session, principal, ns, name)
    profiles = pool_service.caller_profiles(pg.session, principal, pool.base_model)
    profile = selected_profile(pg, profiles)
    out = pool_service.pool_out(pg.session, principal, pool, profile)
    manager = principal is not None and principal.can_manage(pool.owner_id)
    resolved = {r.member.alias: r for r in pool_service.resolve_members(pg.session, pool)}
    facts = {a: {"sha": r.version.hf_revision, "size": r.version.size_bytes} for a, r in resolved.items()}
    plan = slot_plan(out.members, profile.max_loras) if profile else None
    max_rank = max((m.rank or 0 for m in out.members), default=0)
    try:
        manifest = pool_service.manifest_document(pool_service.build_manifest(pg.session, pool))
        manifest_yaml = yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True)
    except APIError as exc:
        manifest_yaml = f"# manifest unavailable: {exc.message}"
    job_row = _last_job(pg, pool.id)
    job = pull_jobs.pull_job_out(pg.session, job_row) if job_row else None
    online = pull_jobs.runner_online(profile, pg.settings) if profile else False
    ref = pool.ref
    pull_body = {"profile_id": str(profile.id) if profile else "<profile id>", "action": "load", "preload": "auto",
                 "evict_non_pool": False, "on_alias_conflict": "fail", "wait_seconds": 120}  # fmt: skip
    calls = [
        AgentCall(
            "GET", query_path(f"/v1/pools/{ns}/{name}", {"profile_id": str(profile.id) if profile else None}),
            scope="read", mcp_tool="get_pool", mcp_args={"ref": ref}, result=preview(out),
        ),
        AgentCall(
            "POST", f"/v1/pools/{ns}/{name}/pull", scope="pull", body=pull_body, mcp_tool="pull_pool",
            mcp_args={"ref": ref, "profile_id": pull_body["profile_id"], "preload": "auto", "wait_seconds": 120},
            result=preview(job) if job else None, status=200 if job and job.status in TERMINAL else 202,
            result_note=f"last job · {job.status}" if job else "",
        ),
    ]  # fmt: skip
    rail = Rail(calls=calls, notes=[PIN_NOTE, UNTRUSTED_NOTE])
    return pg.render(
        "pools/detail.html", active="pools", rail=rail, pool=out, profiles=profiles, profile=profile, plan=plan,
        max_rank=max_rank, manager=manager, facts=facts, manifest_yaml=manifest_yaml, job=job, online=online,
        terminal=TERMINAL,
    )  # fmt: skip


@router.post("/pools/add-member", summary="Add an adapter to a pool")
@html_page
def add_member(form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Add one pinned member (``pool`` = ``ns/name``, ``adapter`` = ref) and bump the pool revision."""
    principal = pg.mutate(form)
    ns, _, name = forms.text(form, "pool").partition("/")
    adapter = forms.text(form, "adapter")
    prio = forms.text(form, "preload_priority")
    member = {"adapter": adapter, "alias": forms.text(form, "alias") or forms.default_alias(adapter),
              "preload_priority": int(prio) if prio.lstrip("-").isdigit() else None}  # fmt: skip
    pool = pool_service.get_owned_pool(pg.session, principal, ns, name)
    pool = pool_service.update_pool(pg.session, principal, pool, PoolPatch.model_validate({"add": [member]}), pg.request)
    pg.flash(f"Added {adapter} as '{member['alias']}' to {pool.ref} (revision {pool.revision}).")
    return pg.redirect(f"/p/{ns}/{name}")


@router.post("/p/{ns}/{name}/members/{alias}/remove", summary="Remove a pool member")
@html_page
def remove_member(ns: str, name: str, alias: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Remove a member by alias."""
    principal = pg.mutate(form)
    pool = pool_service.get_owned_pool(pg.session, principal, ns, name)
    pool = pool_service.update_pool(pg.session, principal, pool, PoolPatch(remove=[alias]), pg.request)
    pg.flash(f"Removed '{alias}' from {pool.ref} (revision {pool.revision}).")
    return pg.redirect(f"/p/{ns}/{name}")


@router.post("/p/{ns}/{name}/priorities", summary="Set preload priorities")
@html_page
def set_priorities(ns: str, name: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Save the ``prio_<alias>`` inputs of the members table."""
    principal = pg.mutate(form)
    pool = pool_service.get_owned_pool(pg.session, principal, ns, name)
    current = {m.alias: m.preload_priority for m in pool.members}
    changes = {}
    for alias, old in current.items():
        raw = forms.text(form, f"prio_{alias}")
        if raw.lstrip("-").isdigit() and int(raw) != old:
            changes[alias] = int(raw)
    if changes:
        pool = pool_service.update_pool(pg.session, principal, pool, PoolPatch(set_priority=changes), pg.request)
        pg.flash(f"Updated {len(changes)} priority(ies); {pool.ref} is now revision {pool.revision}.")
    return pg.redirect(f"/p/{ns}/{name}")


@router.post("/p/{ns}/{name}/status", summary="Archive or reactivate a pool")
@html_page
def set_status(ns: str, name: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """``status=archived`` archives, ``status=active`` restores."""
    principal = pg.mutate(form)
    pool = pool_service.get_owned_pool(pg.session, principal, ns, name)
    if forms.text(form, "status") == "archived":
        pool_service.archive_pool(pg.session, principal, pool, pg.request)
        pg.flash(f"Archived {pool.ref}. Reactivate it any time.", "warn")
    else:
        pool_service.update_pool(pg.session, principal, pool, PoolPatch(status="active"), pg.request)
        pg.flash(f"Reactivated {pool.ref}.")
    return pg.redirect(f"/p/{ns}/{name}")


@router.post("/p/{ns}/{name}/pull", summary="Pull a pool via the runner")
@html_page
def pull(ns: str, name: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Queue a pull job (no waiting) and return the polling event log."""
    principal = pg.mutate(form)
    pool = pool_service.get_readable_pool(pg.session, principal, ns, name)
    action = pg.request.query_params.get("action") or forms.text(form, "action") or "load"
    preload_raw = forms.text(form, "preload") or "auto"
    preload: Any = preload_raw if preload_raw in ("auto", "none") else [a.strip() for a in preload_raw.split(",") if a.strip()]
    body = PullRequest.model_validate({
        "profile_id": forms.text(form, "profile_id"), "action": action, "preload": preload,
        "evict_non_pool": forms.checked(form, "evict_non_pool"),
        "on_alias_conflict": forms.text(form, "on_alias_conflict") or "fail", "wait_seconds": 0,
    })  # fmt: skip
    job = pull_jobs.create_pull_job(pg.session, principal, pool, body, pg.settings, pg.request)
    out = pull_jobs.pull_job_out(pg.session, job)
    pg.session.commit()
    if not pg.is_htmx:
        pg.flash(f"Queued {action} job {str(job.id)[:8]} for {pool.ref}.")
        return pg.redirect(f"/p/{ns}/{name}?profile={body.profile_id}")
    return pg.fragment("pools/_job.html", job=out, terminal=TERMINAL)


@router.get("/pull-jobs/{job_id}", summary="Pull job event log (htmx)")
@html_page
def job_log(job_id: uuid.UUID, pg: PageCtx = Depends(page_ctx)) -> Response:
    """Polled by the pool page until the job reaches a terminal state."""
    principal = pg.require_user()
    job = pull_jobs.get_pull_job(pg.session, principal, job_id, pg.settings)
    return pg.fragment("pools/_job.html", job=pull_jobs.pull_job_out(pg.session, job), terminal=TERMINAL)
