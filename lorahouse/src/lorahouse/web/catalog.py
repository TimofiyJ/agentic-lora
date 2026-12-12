"""Catalog: home and search with filter chips, profile-driven compat column and htmx partials."""

import time
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import ValidationError

from lorahouse.errors import APIError
from lorahouse.models import ServerProfile
from lorahouse.schemas.adapters import AdapterSearchQuery
from lorahouse.schemas.compat import CompatSummary
from lorahouse.schemas.pools import PoolListQuery
from lorahouse.services import compat
from lorahouse.services import pools as pool_service
from lorahouse.services import search as search_service
from lorahouse.vocab import DOMAINS, SPDX_LICENSES, TASKS
from lorahouse.web.agent_view import (
    UNTRUSTED_NOTE,
    AgentCall,
    Rail,
    compact,
    preview,
    query_path,
)
from lorahouse.web.page import PageCtx, html_page, page_ctx, pydantic_errors

router = APIRouter(include_in_schema=False)

SORTS = ("relevance", "eval", "newest", "name")
_FILTER_KEYS = ("q", "base_model", "task", "domain", "tag", "license", "commercial", "rank_min", "rank_max", "sort")


def _split(values: list[str]) -> list[str]:
    return [t.strip() for v in values for t in v.split(",") if t.strip()]


def selected_profile(pg: PageCtx, profiles: list[ServerProfile]) -> ServerProfile | None:
    """Pick the server profile driving compat: ``?profile=<id>``, else the first one (``?profile=`` = none).

    Args:
        pg: Page context.
        profiles: The caller's profiles.

    Returns:
        The selected profile or None.
    """
    qp = pg.request.query_params
    if "profile" not in qp:
        return profiles[0] if profiles else None
    wanted = qp.get("profile") or ""
    return next((p for p in profiles if str(p.id) == wanted), None)


def _chips(pairs: list[tuple[str, str]], profile: ServerProfile | None, incompat: bool) -> list[dict[str, str]]:
    labels = {"base_model": "base_model", "task": "task", "domain": "domain", "tag": "tag", "license": "license",
              "rank_min": "r ≥", "rank_max": "r ≤", "commercial": "commercial use", "sort": "sort"}  # fmt: skip
    chips = []
    for key, value in pairs:
        if key not in labels or not value or (key == "sort" and value == "relevance"):
            continue
        rest = [(k, v) for k, v in pairs if (k, v) != (key, value) and k != "cursor"]
        text = labels[key] if key == "commercial" else f"{labels[key]}{'' if key.startswith('rank') else ':'} {value}"
        chips.append({"text": text, "href": "/adapters?" + urlencode(rest)})
    if profile is not None:
        rest = [(k, v) for k, v in pairs if k not in ("profile", "cursor")] + [("profile", "")]
        chips.append({"text": f"check against: {profile.name}", "href": "/adapters?" + urlencode(rest)})
        flip = [(k, v) for k, v in pairs if k not in ("incompat", "cursor")] + [("incompat", "0" if incompat else "1")]
        chips.append({"text": "include incompatible" if incompat else "compatible only", "href": "/adapters?" + urlencode(flip)})
    return chips


def _search_page(pg: PageCtx, *, home: bool) -> Response:
    qp = pg.request.query_params
    principal = pg.principal
    profiles = compat.list_profiles(pg.session, principal) if principal else []
    profile = selected_profile(pg, profiles)
    incompat = qp.get("incompat", "1") != "0"
    raw: dict[str, Any] = {
        "q": (qp.get("q") or "").strip() or None,
        "base_model": qp.get("base_model") or None,
        "task": qp.get("task") or None,
        "domain": [d for d in qp.getlist("domain") if d],
        "tag": _split(qp.getlist("tag")),
        "license": [x for x in qp.getlist("license") if x],
        "commercial": True if qp.get("commercial") in ("1", "true", "on") else None,
        "rank_min": qp.get("rank_min") or None,
        "rank_max": qp.get("rank_max") or None,
        "sort": qp.get("sort") or "relevance",
        "cursor": qp.get("cursor") or None,
    }
    try:
        query = AdapterSearchQuery(**raw, profile=profile.id if profile is not None and not incompat else None)
    except ValidationError as exc:
        raise APIError(400, "invalid_filter", "Invalid search filter", {"errors": pydantic_errors(exc)}) from exc
    started = time.perf_counter()
    resp = search_service.search(pg.session, query, principal, pg.settings)
    calls = []
    rest_params = {
        "q": query.q, "base_model": query.base_model, "task": query.task, "domain": query.domain, "tag": query.tag,
        "license": query.license, "commercial": "true" if query.commercial else None, "rank_min": query.rank_min,
        "rank_max": query.rank_max, "profile": str(query.profile) if query.profile else None,
        "sort": None if query.sort == "relevance" else query.sort, "cursor": query.cursor,
    }  # fmt: skip
    mcp_args = compact({
        "query": query.q, "base_model": query.base_model, "task": query.task, "domains": query.domain,
        "tags": query.tag, "license": query.license, "commercial_use": query.commercial, "max_rank": query.rank_max,
        "profile_id": str(query.profile) if query.profile else None, "limit": query.limit,
    })  # fmt: skip
    search_ms = int((time.perf_counter() - started) * 1000)
    calls.append(
        AgentCall(
            "GET", query_path("/v1/adapters", rest_params), scope="read", mcp_tool="search_adapters",
            mcp_args=mcp_args, result=preview(resp), result_note=f"{len(resp.items)} items · {search_ms} ms",
        )  # fmt: skip
    )
    if profile is not None and incompat and resp.items:
        refs = [item.ref for item in resp.items]
        verdicts = compat.run_compat(pg.session, principal, refs, compat.ProfileSpec.from_row(profile), pg.settings)
        by_ref = {r.ref: r for r in verdicts.results}
        for item in resp.items:
            found = by_ref.get(item.ref)
            if found is not None:
                item.compat = CompatSummary(profile=profile.id, result=found.result, reasons=found.reasons)
        calls.append(
            AgentCall(
                "POST", "/v1/compat", scope="read", body={"adapters": refs, "profile_id": str(profile.id)},
                mcp_tool="check_compatibility", mcp_args={"refs": refs, "profile_id": str(profile.id)},
                result=preview(verdicts),
            )  # fmt: skip
        )
    elapsed = int((time.perf_counter() - started) * 1000)
    pairs = [(k, v) for k, v in qp.multi_items() if k in _FILTER_KEYS or k in ("profile", "incompat")]
    next_url = None
    if resp.next_cursor:
        next_url = "/adapters?" + urlencode([(k, v) for k, v in pairs if k != "cursor"] + [("cursor", resp.next_cursor)])
    verdicts_count = {"ok": 0, "bad": 0}
    for item in resp.items:
        if item.compat is not None:
            verdicts_count["bad" if item.compat.result == "fail" else "ok"] += 1
    rail = Rail(calls=calls, notes=[UNTRUSTED_NOTE])
    ctx: dict[str, Any] = {
        "resp": resp, "query": query, "profile": profile, "profiles": profiles, "incompat": incompat,
        "chips": _chips(pairs, profile, incompat), "elapsed": elapsed, "next_url": next_url, "counts": verdicts_count,
        "tasks": TASKS, "domains": DOMAINS, "licenses": sorted(SPDX_LICENSES), "sorts": SORTS, "home": home,
        "tag_text": ", ".join(query.tag),
    }  # fmt: skip
    if pg.is_htmx and pg.request.headers.get("HX-Target") == "results":
        return pg.fragment("catalog/_results.html", rail=rail, oob=True, **ctx)
    if home:
        ctx["featured"] = [p for p in pool_service.list_pools(pg.session, principal, PoolListQuery()) if p.visibility == "public"][:4]
    return pg.render("catalog/search.html", active="catalog", rail=rail, **ctx)


@router.get("/", summary="Home: catalog search")
@html_page
def home(pg: PageCtx = Depends(page_ctx)) -> Response:
    """Home page: command bar, catalog stats, featured pools and results."""
    return _search_page(pg, home=True)


@router.get("/adapters", summary="Catalog search")
@html_page
def adapters(pg: PageCtx = Depends(page_ctx)) -> Response:
    """Search page; returns only the results region for htmx requests targeting ``#results``."""
    return _search_page(pg, home=False)
