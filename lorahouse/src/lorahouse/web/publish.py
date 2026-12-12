"""Publish: register an HF repo or upload files, both with the capability card and eval rows."""

import hashlib
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import ValidationError
from starlette.datastructures import FormData, UploadFile

from lorahouse.errors import APIError
from lorahouse.models.enums import TrainingMethod
from lorahouse.schemas.adapters import (
    AdapterRegister,
    RegisterAccepted,
    UploadComplete,
    UploadCreate,
)
from lorahouse.services import ingest
from lorahouse.services.validators import CONFIG_FILE, README_FILE, WEIGHTS_FILE
from lorahouse.vocab import DOMAINS, SPDX_LICENSES, TASKS
from lorahouse.web import forms
from lorahouse.web.adapter_pages import PENDING_EVALS_KEY
from lorahouse.web.agent_view import UNTRUSTED_NOTE, AgentCall, Rail, compact
from lorahouse.web.page import PageCtx, html_page, page_ctx, read_form

router = APIRouter(include_in_schema=False)

UPLOAD_FIELDS = (("f_config", CONFIG_FILE), ("f_weights", WEIGHTS_FILE), ("f_readme", README_FILE))
CHUNK = 1024 * 1024
EXAMPLE = {
    "name": "qwen25-sql", "hf_repo_id": "pavan01729/adaptive-minds-loras", "revision": "main",
    "subfolder": "qwen2.5-7b/qwen25_sql_v1", "base_model": "Qwen/Qwen2.5-7B-Instruct", "task": "text-to-sql",
    "domains": ["code"], "license": "MIT", "description": "…",
    "card": {"capability_summary": "…", "use_when": ["…"], "avoid_when": ["…"], "example_inputs": ["…", "…"], "output_format": "…"},
}  # fmt: skip


def _raw(form: FormData | None) -> dict[str, Any]:
    if form is None:
        return {}
    out: dict[str, Any] = {k: v for k, v in form.multi_items() if isinstance(v, str)}
    out["domains"] = forms.values(form, "domains")
    return out


def _rail(tab: str, meta: dict[str, Any] | None, repo: dict[str, Any]) -> Rail:
    if tab == "upload":
        complete = {k: v for k, v in (meta or EXAMPLE).items() if not k.startswith("hf_") and k not in ("revision", "subfolder")}
        return Rail(
            calls=[
                AgentCall("POST", "/v1/uploads", scope="write", body=compact({"hf_repo_id": repo.get("hf_repo_id") or "tim/qwen25-sql-lora",
                          "private": repo.get("private", False), "subfolder": repo.get("subfolder")}),
                          mcp_note="Uploading binaries is not an agent task (spec §8.1): no MCP tool."),
                AgentCall("PUT", f"/v1/uploads/<upload_id>/files/{WEIGHTS_FILE}", scope="write",
                          mcp_note="Raw body, application/octet-stream; repeat for adapter_config.json."),
                AgentCall("POST", "/v1/uploads/<upload_id>/complete", scope="write", body=complete,
                          mcp_note="REST only. 422 validation_failed means nothing was pushed to HF."),
            ],
            notes=["Requires stored HF write consent (sign in again with write access).", UNTRUSTED_NOTE],
        )  # fmt: skip
    body = {**EXAMPLE, **(meta or {}), **{k: v for k, v in repo.items() if v}}
    body = compact(body)
    mcp = compact({k: body.get(k) for k in ("name", "hf_repo_id", "revision", "subfolder", "base_model", "task",
                                              "domains", "license", "description", "card")})  # fmt: skip
    return Rail(
        calls=[
            AgentCall("POST", "/v1/adapters", scope="write", body=body, mcp_tool="register_adapter", mcp_args=mcp,
                      status=202, result={"ref": "<ns>/<name>@1", "version_status": "validating", "job_id": "…"},
                      result_note="poll GET …/versions/1"),
        ],
        notes=["Evals are attached after validation and are labelled self-reported everywhere.", UNTRUSTED_NOTE],
    )  # fmt: skip


def _render(pg: PageCtx, tab: str, form: FormData | None = None, error: dict[str, Any] | None = None, status: int = 200) -> Response:
    values = _raw(form)
    meta = None
    if form is not None:
        meta = forms.metadata(form)
    repo = {"hf_repo_id": values.get("hf_repo_id"), "revision": values.get("revision"),
            "subfolder": values.get("subfolder"), "private": forms.checked(form, "private") if form else False}  # fmt: skip
    return pg.render(
        "publish/publish.html", active="publish", rail=_rail(tab, meta, repo), tab=tab, values=values, error=error,
        tasks=TASKS, domains=DOMAINS, licenses=sorted(SPDX_LICENSES), base_models=pg.settings.base_models,
        methods=[m.value for m in TrainingMethod], eval_rows=range(forms.EVAL_ROWS), status=status,
    )  # fmt: skip


@router.get("/publish", summary="Publish an adapter")
@html_page
def publish(pg: PageCtx = Depends(page_ctx)) -> Response:
    """Tab ``register`` (HF repo) or ``upload`` (files)."""
    pg.require_user()
    tab = "upload" if pg.request.query_params.get("tab") == "upload" else "register"
    return _render(pg, tab)


def _accepted(pg: PageCtx, accepted: RegisterAccepted, evals: list[dict[str, Any]]) -> Response:
    if evals:
        store = dict(pg.request.session.get(PENDING_EVALS_KEY, {}))
        store[accepted.ref] = evals
        pg.request.session[PENDING_EVALS_KEY] = store
    pg.flash(f"Registered {accepted.ref}: validation job queued. Evals can be attached once it is valid.")
    adapter, _, version = accepted.ref.partition("@")
    return pg.redirect(f"/a/{adapter}/v/{version}")


@router.post("/publish/register", summary="Register an HF repo")
@html_page
def register(form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Validate the form, call ``ingest.register`` and go to the version page."""
    principal = pg.mutate(form)
    meta = forms.metadata(form)
    evals, eval_errors = forms.eval_rows(form, meta["task"])
    try:
        if eval_errors:
            raise APIError(422, "validation_failed", "Invalid eval rows", {"errors": eval_errors})
        body = AdapterRegister.model_validate({
            **meta, "hf_repo_id": forms.text(form, "hf_repo_id"), "revision": forms.text(form, "revision") or "main",
            "subfolder": forms.opt(form, "subfolder"),
        })  # fmt: skip
        accepted = ingest.register(pg.session, principal, body, pg.settings, pg.request)
    except (APIError, ValidationError) as exc:
        pg.session.rollback()
        return _render(pg, "register", form, forms.form_error(exc), 422)
    return _accepted(pg, accepted, evals)


def _stage(upload: UploadFile, target: Path, limit: int) -> tuple[int, str]:
    digest, size = hashlib.sha256(), 0
    partial = target.parent / f".{target.name}.{uuid.uuid4().hex}.part"
    try:
        with partial.open("wb") as fh:
            upload.file.seek(0)
            while chunk := upload.file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    raise APIError(413, "too_large", f"{target.name} exceeds {limit} bytes", {"max_bytes": limit})
                digest.update(chunk)
                fh.write(chunk)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return size, digest.hexdigest()


@router.post("/publish/upload", summary="Upload adapter files")
@html_page
def upload(form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Create an upload session, stage the files, then complete it (validation runs before any HF push)."""
    principal = pg.mutate(form)
    meta = forms.metadata(form)
    evals, eval_errors = forms.eval_rows(form, meta["task"])
    directory: Path | None = None
    try:
        if eval_errors:
            raise APIError(422, "validation_failed", "Invalid eval rows", {"errors": eval_errors})
        complete = UploadComplete.model_validate(meta)
        create = UploadCreate.model_validate({"hf_repo_id": forms.text(form, "hf_repo_id"),
                                              "private": forms.checked(form, "private"),
                                              "subfolder": forms.opt(form, "subfolder")})  # fmt: skip
        created = ingest.create_upload(pg.session, principal, create, pg.settings, pg.request)
        directory = ingest.upload_dir(pg.settings, created.upload_id)
        for field, filename in UPLOAD_FIELDS:
            file = forms.file_field(form, field)
            if file is None:
                continue
            size, sha = _stage(file, directory / filename, ingest.file_limit(filename, pg.settings))
            ingest.record_upload_file(pg.session, principal, created.upload_id, filename, size, sha, pg.request)
        accepted = ingest.complete_upload(pg.session, principal, created.upload_id, complete, pg.settings, pg.request)
    except (APIError, ValidationError) as exc:
        pg.session.rollback()
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
        return _render(pg, "upload", form, forms.form_error(exc), 422)
    return _accepted(pg, accepted, evals)
