"""Adapter detail, version page (validation report as CI output), unlist/restore and evals."""

import uuid
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from starlette.datastructures import FormData

from lorahouse.errors import APIError
from lorahouse.schemas.adapters import AdapterDetail, EvalIn, VersionDetail
from lorahouse.schemas.compat import CompatResult, ServerProfileOut
from lorahouse.schemas.pools import PoolListQuery
from lorahouse.services import compat, ingest
from lorahouse.services import pools as pool_service
from lorahouse.services import search as search_service
from lorahouse.web import forms
from lorahouse.web.agent_view import UNTRUSTED_NOTE, AgentCall, Rail, preview
from lorahouse.web.catalog import selected_profile
from lorahouse.web.page import PageCtx, html_page, page_ctx, read_form
from lorahouse.web.render import human_bytes, short_model

router = APIRouter(include_in_schema=False)

PENDING_EVALS_KEY = "pending_evals"
WARN_CODES = frozenset({"base_revision_mismatch", "target_modules_unverifiable", "lora_bias_requires_flag", "exceeds_max_loras"})
HF_NOTE = "Unlist removes it from the LoRA House index only. The Hugging Face repo is untouched."


def _pick_version(detail: AdapterDetail) -> int | None:
    if "@" in detail.ref:
        return int(detail.ref.rsplit("@", 1)[1])
    return detail.versions[-1].version if detail.versions else None


def checklist(result: CompatResult, version: VersionDetail | None, profile: ServerProfileOut) -> list[dict[str, str]]:
    """Turn a compat verdict into the checklist rows of the detail page.

    Args:
        result: Verdict for one adapter version.
        version: Version facts (for the hint column), if loaded.
        profile: Server profile checked against.

    Returns:
        Rows with ``icon`` (✓, ! or ✗), ``cls`` (``''``, ``w``, ``f``), ``label`` and ``value``.
    """
    v = version
    modules = " ".join(m.removesuffix("_proj") for m in (v.target_modules or [])) if v else ""
    rows = (
        (("version_not_valid",), "Version validated", v.status if v else "—"),
        (("base_model_mismatch",), "Base model matches", short_model(profile.base_model)),
        (("rank_exceeds_max",), "Rank within server limit", f"{v.r if v else '?'} ≤ {profile.max_lora_rank}"),
        (("target_module_unsupported", "target_modules_unverifiable"), "target_modules supported", modules or "—"),
        (("dora_unsupported",), "Plain LoRA, no DoRA", "use_dora=false"),
        (("non_lora_tensors",), "Only LoRA tensors in safetensors", "no dense lm_head"),
        (("modules_to_save_unsupported",), "No modules_to_save", "none"),
        (("lora_bias_requires_flag",), "No LoRA bias", f"bias={v.bias if v else '?'}"),
        (("too_large",), "Size within server limit", human_bytes(v.size_bytes if v else None)),
        (("base_revision_mismatch",), "Base revision matches", profile.base_revision or "any"),
    )
    out = []
    for codes, label, hint in rows:
        found = [r for r in result.reasons if r.code in codes]
        if not found:
            out.append({"icon": "✓", "cls": "", "label": label, "value": hint})
        else:
            warn = all(r.code in WARN_CODES for r in found)
            out.append({"icon": "!" if warn else "✗", "cls": "w" if warn else "f", "label": label, "value": found[0].message})
    return out


def _manager(pg: PageCtx, ns: str, name: str) -> bool:
    if pg.principal is None:
        return False
    return pg.principal.can_manage(ingest.get_adapter_row(pg.session, ns, name).owner_id)


@router.get("/a/{ns}/{name}", summary="Adapter detail")
@html_page
def adapter_page(ns: str, name: str, pg: PageCtx = Depends(page_ctx)) -> Response:
    """Metadata grid, capability card (untrusted), config, evals, compat checklist and owner actions."""
    principal = pg.principal
    detail = search_service.adapter_detail(pg.session, ns, name, principal)
    manager = _manager(pg, ns, name)
    number = _pick_version(detail)
    version = None
    if number is not None:
        try:
            version = ingest.version_detail(pg.session, principal, ns, name, str(number))
        except APIError:
            version = None
    profiles = compat.list_profiles(pg.session, principal) if principal else []
    profile_row = selected_profile(pg, profiles)
    profile = ServerProfileOut.model_validate(profile_row) if profile_row else None
    calls = [
        AgentCall(
            "GET", f"/v1/adapters/{ns}/{name}", scope="read", mcp_tool="get_adapter",
            mcp_args={"ref": f"{ns}/{name}", "include": ["examples", "evals", "validation"]}, result=preview(detail),
        )  # fmt: skip
    ]
    verdict, rows = None, []
    if profile_row is not None and number is not None:
        ref = f"{ns}/{name}@{number}"
        resp = compat.run_compat(pg.session, principal, [ref], compat.ProfileSpec.from_row(profile_row), pg.settings)
        verdict = resp.results[0]
        rows = checklist(verdict, version, profile)
        calls.append(
            AgentCall(
                "POST", "/v1/compat", scope="read", body={"adapters": [ref], "profile_id": str(profile_row.id)},
                mcp_tool="check_compatibility", mcp_args={"refs": [ref], "profile_id": str(profile_row.id)},
                result=preview(resp),
            )  # fmt: skip
        )
    my_pools = []
    if principal is not None and detail.status == "listed":
        query = PoolListQuery(owner=principal.user.hf_username, base_model=detail.base_model)
        my_pools = [p for p in pool_service.list_pools(pg.session, principal, query) if p.status == "active"]
    if manager and detail.status != "unlisted":
        calls.append(
            AgentCall(
                "DELETE", f"/v1/adapters/{ns}/{name}", scope="delete", body={"reason": "superseded by a new version"},
                mcp_tool="unlist_adapter", mcp_args={"ref": f"{ns}/{name}", "reason": "superseded by a new version"},
            )  # fmt: skip
        )
    elif manager:
        calls.append(AgentCall("POST", f"/v1/adapters/{ns}/{name}/restore", scope="delete"))
    rail = Rail(calls=calls, notes=[UNTRUSTED_NOTE])
    return pg.render(
        "adapters/detail.html", active="catalog", rail=rail, a=detail, v=version, number=number, manager=manager,
        profiles=profiles, profile=profile, verdict=verdict, rows=rows, my_pools=my_pools, hf_note=HF_NOTE,
        alias=forms.default_alias(detail.ref),
    )  # fmt: skip


def _pending(pg: PageCtx, ref: str) -> list[dict[str, Any]]:
    return list(pg.request.session.get(PENDING_EVALS_KEY, {}).get(ref, []))


@router.get("/a/{ns}/{name}/v/{v}", summary="Adapter version")
@html_page
def version_page(ns: str, name: str, v: str, pg: PageCtx = Depends(page_ctx)) -> Response:
    """Version facts, validation report styled as CI output, download snippet and evals."""
    version = ingest.version_detail(pg.session, pg.principal, ns, name, v)
    if pg.is_htmx and pg.request.headers.get("HX-Target") == "ci":
        if version.status != "validating":
            return Response(status_code=204, headers={"HX-Refresh": "true"})
        return pg.fragment("adapters/_ci.html", v=version, poll_url=f"/a/{ns}/{name}/v/{v}")
    detail = search_service.adapter_detail(pg.session, ns, name, pg.principal)
    manager = _manager(pg, ns, name)
    ref = f"{ns}/{name}@{version.version}"
    rail = Rail(
        calls=[
            AgentCall(
                "GET", f"/v1/adapters/{ns}/{name}/versions/{version.version}", scope="read", mcp_tool="get_adapter",
                mcp_args={"ref": ref, "include": ["validation", "evals", "download"]}, result=preview(version),
            )  # fmt: skip
        ],
        notes=["Evals are self-reported by the uploader and never re-run by LoRA House."],
    )
    if manager and version.status == "valid":
        rail.calls.append(
            AgentCall(
                "POST", f"/v1/adapters/{ns}/{name}/versions/{version.version}/evals", scope="write",
                body={"task": detail.task, "dataset": "spider", "metric": "exact_match", "value": 0.61,
                      "higher_is_better": True, "is_primary": False},
            )  # fmt: skip
        )
    return pg.render(
        "adapters/version.html", active="catalog", rail=rail, a=detail, v=version, manager=manager,
        pending=_pending(pg, ref) if manager else [], poll_url=f"/a/{ns}/{name}/v/{v}",
    )  # fmt: skip


@router.post("/a/{ns}/{name}/unlist", summary="Unlist an adapter")
@html_page
def unlist(ns: str, name: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Owner/curator action; the Hugging Face repo is never touched."""
    principal = pg.mutate(form)
    out = ingest.unlist(pg.session, principal, ns, name, forms.opt(form, "reason"), pg.request)
    pg.flash(f"Unlisted {out.ref} ({out.affected_pools} pool(s) affected). The Hugging Face repo is untouched.", "warn")
    return pg.redirect(f"/a/{ns}/{name}")


@router.post("/a/{ns}/{name}/restore", summary="Restore an unlisted adapter")
@html_page
def restore(ns: str, name: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Return the adapter to its pre-unlist status (``pending_review`` if flagged)."""
    principal = pg.mutate(form)
    status = ingest.restore(pg.session, principal, ns, name, pg.request)
    pg.flash(f"Restored {ns}/{name}: status is now {status}.")
    return pg.redirect(f"/a/{ns}/{name}")


@router.post("/a/{ns}/{name}/v/{v}/evals", summary="Add a self-reported eval")
@html_page
def add_eval(ns: str, name: str, v: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Attach one self-reported eval to a valid version."""
    principal = pg.mutate(form)
    body = EvalIn.model_validate({
        "task": forms.text(form, "task") or "other", "dataset": forms.text(form, "dataset"),
        "dataset_split": forms.opt(form, "dataset_split"), "metric": forms.text(form, "metric"),
        "value": forms.text(form, "value"), "base_value": forms.opt(form, "base_value"),
        "value_min": forms.opt(form, "value_min") or 0.0, "value_max": forms.opt(form, "value_max") or 1.0,
        "n_samples": forms.opt(form, "n_samples"), "harness": forms.opt(form, "harness"),
        "evidence_url": forms.opt(form, "evidence_url"), "higher_is_better": forms.text(form, "hib") != "lower",
        "is_primary": forms.checked(form, "is_primary"),
    })  # fmt: skip
    ingest.add_eval(pg.session, principal, ns, name, v, body, pg.request)
    pg.flash(f"Added self-reported eval {body.dataset} / {body.metric}.")
    return pg.redirect(f"/a/{ns}/{name}/v/{v}")


@router.post("/a/{ns}/{name}/v/{v}/evals/pending", summary="Attach evals entered at registration")
@html_page
def attach_pending(ns: str, name: str, v: str, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Attach the eval rows typed into the register form once the version is valid."""
    principal = pg.mutate(form)
    ref = f"{ns}/{name}@{v}"
    rows = _pending(pg, ref)
    for row in rows:
        ingest.add_eval(pg.session, principal, ns, name, v, EvalIn.model_validate(row), pg.request)
    store = dict(pg.request.session.get(PENDING_EVALS_KEY, {}))
    store.pop(ref, None)
    pg.request.session[PENDING_EVALS_KEY] = store
    pg.flash(f"Attached {len(rows)} self-reported eval(s).")
    return pg.redirect(f"/a/{ns}/{name}/v/{v}")


@router.post("/evals/{eval_id}/delete", summary="Delete an eval")
@html_page
def delete_eval(eval_id: uuid.UUID, form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Delete an eval the caller owns, then return to ``next``."""
    principal = pg.mutate(form)
    ingest.delete_eval(pg.session, principal, eval_id, pg.request)
    nxt = forms.text(form, "next")
    pg.flash("Eval deleted.")
    return pg.redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
