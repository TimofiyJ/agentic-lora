"""Settings: API keys (create once-shown, revoke, recent activity) and server profiles (CRUD, runner status)."""

import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import select
from starlette.datastructures import FormData

from lorahouse import audit
from lorahouse.auth.keys import VALID_SCOPES, create_api_key
from lorahouse.auth.principal import Principal
from lorahouse.config import API_KEY_DEFAULT_TTL_DAYS
from lorahouse.errors import APIError, not_found
from lorahouse.models import ApiKey, ServerProfile
from lorahouse.models.enums import Scope
from lorahouse.models.server_profile import ALLOWED_MAX_LORA_RANKS
from lorahouse.schemas.admin import AuditQuery
from lorahouse.schemas.auth import ApiKeyCreate, ApiKeyOut
from lorahouse.schemas.compat import (
    ServerProfileCreate,
    ServerProfileOut,
    ServerProfilePatch,
)
from lorahouse.services import compat, ingest, pull_jobs
from lorahouse.web import forms
from lorahouse.web.agent_view import AgentCall, Rail, preview
from lorahouse.web.page import PageCtx, html_page, page_ctx, read_form

router = APIRouter(include_in_schema=False)

SCOPES = [s.value for s in Scope]
SCOPE_HELP = {
    "read": "search, get, compat",
    "pull": "pull pools, profiles, runner",
    "write": "register, edit, pools",
    "delete": "unlist only; never touches HF",
}
TTL_CHOICES = (30, 90, 180, 365)
PROFILE_DEFAULTS = {
    "name": "", "engine_version": "0.28.0", "base_model": "", "base_revision": "", "max_lora_rank": "64",
    "max_loras": "4", "supported_target_modules": "q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj",
    "max_adapter_bytes": "", "controller_url": "http://lora-controller:8001", "runner_adapters_dir": "/data/lorahouse",
    "vllm_adapters_dir": "/data/lorahouse", "adapters_yaml_path": "/app/adapters.yaml",
}  # fmt: skip
SESSION_ONLY = "API keys cannot manage keys: these endpoints need a browser session (spec §7.1)."


def _keys_page(
    pg: PageCtx, principal: Principal, *, created: dict[str, Any] | None = None, error: dict[str, Any] | None = None,
    values: dict[str, Any] | None = None, status: int = 200,
) -> Response:
    user = principal.user
    all_keys = pg.session.scalars(select(ApiKey).where(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc())).all()
    keys = [k for k in all_keys if k.revoked_at is None]
    names = {k.id: k for k in all_keys}
    profiles = compat.list_profiles(pg.session, principal)
    activity = ingest.audit_page(pg.session, AuditQuery(actor=user.hf_username, limit=8)).items
    me = {"hf_username": user.hf_username, "role": user.role.value, "hf_write_access": user.hf_write_access,
          "scopes": ["read", "pull"], "via": "api_key"}  # fmt: skip
    example = {"name": "orchestrator", "scopes": ["read", "pull"], "expires_in_days": 90}
    if profiles:
        example["profile_ids"] = [str(profiles[0].id)]
    rail = Rail(
        calls=[
            AgentCall("GET", "/v1/me", scope="any", mcp_note="No MCP whoami tool; GET /v1/me shows a key's scopes.",
                      result=me, result_note="as seen by a read+pull key"),
            AgentCall("GET", "/v1/api-keys", auth="session", mcp_note=SESSION_ONLY,
                      result=preview([ApiKeyOut.model_validate(k) for k in keys])),
            AgentCall("POST", "/v1/api-keys", auth="session", body=example, mcp_note=SESSION_ONLY, status=201,
                      result={"id": "…", "key": "lh_a1b2c3d4_…"}, result_note="secret shown once"),
        ],
        notes=["Each MCP tool maps to one scope. delete only ever unlists from the index; it cannot touch Hugging Face repos."],
    )  # fmt: skip
    resp = pg.render(
        "settings/keys.html", active="keys", rail=rail, keys=keys, names=names, profiles=profiles, activity=activity,
        created=created, error=error, values=values or {"scopes": ["read"], "expires_in_days": API_KEY_DEFAULT_TTL_DAYS},
        scopes=SCOPES, scope_help=SCOPE_HELP, ttl_choices=TTL_CHOICES, status=status,
    )  # fmt: skip
    resp.headers["Cache-Control"] = "no-store"
    return resp


@router.get("/settings/keys", summary="API keys")
@html_page
def keys_page(pg: PageCtx = Depends(page_ctx)) -> Response:
    """List, create and revoke scoped API keys."""
    return _keys_page(pg, pg.require_user())


@router.post("/settings/keys", summary="Create an API key")
@html_page
def create_key(form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Create a key and show its secret exactly once (the response is not cached)."""
    principal = pg.mutate(form)
    values = {"name": forms.text(form, "name"), "scopes": forms.values(form, "scopes"),
              "profile_ids": forms.values(form, "profile_ids") or None,
              "expires_in_days": forms.text(form, "expires_in_days") or API_KEY_DEFAULT_TTL_DAYS}  # fmt: skip
    try:
        body = ApiKeyCreate.model_validate(values)
        unknown = sorted(set(body.scopes) - VALID_SCOPES)
        if unknown:
            raise APIError(400, "invalid_scope", f"Unknown scope '{unknown[0]}'", {"allowed": SCOPES})
        owned = {p.id for p in compat.list_profiles(pg.session, principal)}
        if body.profile_ids and any(p not in owned for p in body.profile_ids):
            raise APIError(404, "profile_not_found", "Unknown server profile")
        row, full_key = create_api_key(
            pg.session, principal.user, name=body.name, scopes=body.scopes,
            pepper=pg.settings.key_pepper.get_secret_value(), profile_ids=body.profile_ids,
            expires_in_days=body.expires_in_days,
        )  # fmt: skip
    except (APIError, ValueError) as exc:
        pg.session.rollback()
        if isinstance(exc, (APIError, ValidationError)):
            err = forms.form_error(exc)
        else:
            err = {"code": "invalid_request", "message": str(exc), "items": [], "report": []}
        return _keys_page(pg, principal, error=err, values=values, status=422)
    audit.record(
        pg.session, "api_key.create", principal=principal, target_type="api_key", target_id=row.id, request=pg.request,
        details={"name": row.name, "prefix": row.prefix, "scopes": row.scopes},
    )  # fmt: skip
    pg.session.commit()
    created = {"name": row.name, "key": full_key, "scopes": row.scopes, "expires_at": row.expires_at}
    return _keys_page(pg, principal, created=created)


@router.post("/settings/keys/{key_id}/revoke", summary="Revoke an API key")
@html_page
def revoke_key(key_id: uuid.UUID, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Revoke immediately (idempotent)."""
    principal = pg.mutate(form)
    row = pg.session.get(ApiKey, key_id)
    if row is None or row.user_id != principal.user.id:
        raise not_found("API key")
    if row.revoked_at is None:
        row.revoked_at = datetime.now(UTC)
        audit.record(
            pg.session, "api_key.revoke", principal=principal, target_type="api_key", target_id=row.id,
            request=pg.request, details={"prefix": row.prefix},
        )  # fmt: skip
    pg.flash(f"Revoked key '{row.name}' (lh_{row.prefix}_…). It stops working immediately.", "warn")
    return pg.redirect("/settings/keys")


def _profile_fields(form: FormData) -> dict[str, Any]:
    return {
        "name": forms.text(form, "name"), "engine_version": forms.opt(form, "engine_version"),
        "base_model": forms.text(form, "base_model"), "base_revision": forms.opt(form, "base_revision"),
        "max_lora_rank": forms.text(form, "max_lora_rank"), "max_loras": forms.text(form, "max_loras"),
        "supported_target_modules": forms.csv(form, "supported_target_modules"),
        "max_adapter_bytes": forms.opt(form, "max_adapter_bytes"), "controller_url": forms.text(form, "controller_url"),
        "runner_adapters_dir": forms.text(form, "runner_adapters_dir"),
        "vllm_adapters_dir": forms.text(form, "vllm_adapters_dir"),
        "adapters_yaml_path": forms.text(form, "adapters_yaml_path"),
    }  # fmt: skip


def _row_values(row: ServerProfile) -> dict[str, Any]:
    out = ServerProfileOut.model_validate(row).model_dump()
    out["supported_target_modules"] = ", ".join(out["supported_target_modules"] or [])
    return {k: "" if v is None else str(v) for k, v in out.items()}


def _profiles_page(
    pg: PageCtx, principal: Principal, *, editing: ServerProfile | None = None, values: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None, status: int = 200,
) -> Response:
    profiles = compat.list_profiles(pg.session, principal)
    online = {p.id: pull_jobs.runner_online(p, pg.settings) for p in profiles}
    if values is None:
        values = _row_values(editing) if editing else {**PROFILE_DEFAULTS, "base_model": (pg.settings.base_models or [""])[0]}
    body = {k: v for k, v in values.items() if k in PROFILE_DEFAULTS and v not in ("", None)}
    body["supported_target_modules"] = [m.strip() for m in str(values.get("supported_target_modules", "")).split(",") if m.strip()]
    rail = Rail(
        calls=[
            AgentCall("GET", "/v1/server-profiles", scope="pull", mcp_tool="list_server_profiles", mcp_args={},
                      result=preview([ServerProfileOut.model_validate(p) for p in profiles])),
            AgentCall("PATCH" if editing else "POST",
                      f"/v1/server-profiles/{editing.id}" if editing else "/v1/server-profiles", scope="pull",
                      body=body, mcp_note="No MCP tool creates profiles; agents read them with list_server_profiles.",
                      status=200 if editing else 201),
        ],
        notes=["max_lora_rank must match vLLM --max-lora-rank; the runner updates max_loras from the controller's /health."],
    )  # fmt: skip
    return pg.render(
        "settings/profiles.html", active="profiles", rail=rail, profiles=profiles, online=online, editing=editing,
        values=values, error=error, ranks=ALLOWED_MAX_LORA_RANKS, base_models=pg.settings.base_models, status=status,
    )  # fmt: skip


@router.get("/settings/profiles", summary="Server profiles")
@html_page
def profiles_page(pg: PageCtx = Depends(page_ctx)) -> Response:
    """List profiles with runner status; ``?edit=<id>`` loads one into the form."""
    principal = pg.require_user()
    edit = pg.request.query_params.get("edit")
    editing = None
    if edit:
        try:
            editing = compat.load_profile(pg.session, principal, uuid.UUID(edit), "not_found")
        except ValueError as exc:
            raise not_found("Server profile") from exc
    return _profiles_page(pg, principal, editing=editing)


@router.post("/settings/profiles", summary="Create a server profile")
@html_page
def create_profile(form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Create a profile, or re-render with the error."""
    principal = pg.mutate(form)
    fields = _profile_fields(form)
    try:
        row = compat.create_profile(pg.session, principal, ServerProfileCreate.model_validate(fields))
    except (APIError, ValidationError) as exc:
        pg.session.rollback()
        return _profiles_page(pg, principal, values=_raw_profile(form), error=forms.form_error(exc), status=422)
    audit.record(
        pg.session, "server_profile.create", principal=principal, target_type="server_profile", target_id=row.id,
        request=pg.request, details={"name": row.name, "base_model": row.base_model},
    )  # fmt: skip
    pg.flash(f"Created server profile '{row.name}'.")
    return pg.redirect("/settings/profiles")


def _raw_profile(form: FormData) -> dict[str, Any]:
    return {k: forms.text(form, k) for k in PROFILE_DEFAULTS}


@router.post("/settings/profiles/{profile_id}", summary="Update a server profile")
@html_page
def update_profile(profile_id: uuid.UUID, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Apply the edit form as a PATCH."""
    principal = pg.mutate(form)
    row = compat.load_profile(pg.session, principal, profile_id, "not_found")
    try:
        changes = compat.update_profile(pg.session, row, ServerProfilePatch.model_validate(_profile_fields(form)))
    except (APIError, ValidationError) as exc:
        pg.session.rollback()
        row = compat.load_profile(pg.session, principal, profile_id, "not_found")
        return _profiles_page(pg, principal, editing=row, values=_raw_profile(form), error=forms.form_error(exc), status=422)
    audit.record(
        pg.session, "server_profile.update", principal=principal, target_type="server_profile", target_id=row.id,
        request=pg.request, details={"fields": sorted(changes)},
    )  # fmt: skip
    pg.flash(f"Updated '{row.name}' ({len(changes)} field(s)).")
    return pg.redirect("/settings/profiles")


@router.post("/settings/profiles/{profile_id}/delete", summary="Delete a server profile")
@html_page
def delete_profile(profile_id: uuid.UUID, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Delete (409 ``profile_in_use`` while pull jobs are queued)."""
    principal = pg.mutate(form)
    row = compat.load_profile(pg.session, principal, profile_id, "not_found")
    name = row.name
    removed = compat.delete_profile(pg.session, row)
    audit.record(
        pg.session, "server_profile.delete", principal=principal, target_type="server_profile", target_id=profile_id,
        request=pg.request, details={"name": name, "removed_pull_jobs": removed},
    )  # fmt: skip
    pg.flash(f"Deleted server profile '{name}'.", "warn")
    return pg.redirect("/settings/profiles")
