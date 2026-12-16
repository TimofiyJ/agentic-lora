"""Login (HF OAuth, optional dev login), logout and the "my adapters" page."""

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from sqlalchemy import func, select
from starlette.datastructures import FormData

from lorahouse.auth import session as web_session
from lorahouse.models import Adapter, AdapterVersion
from lorahouse.models.enums import Role
from lorahouse.web.agent_view import AgentCall, Rail
from lorahouse.web.page import PageCtx, html_page, page_ctx, read_form

router = APIRouter(include_in_schema=False)

STATUS_ORDER = ("pending_review", "rejected", "listed", "unlisted")


def _safe_next(value: str | None) -> str:
    return value if value and value.startswith("/") and not value.startswith("//") else "/"


@router.get("/login", summary="Sign in")
@html_page
def login_page(pg: PageCtx = Depends(page_ctx)) -> Response:
    """HF OAuth button, write-consent option and the dev login when ``LH_DEV_LOGIN=true``."""
    nxt = _safe_next(pg.request.query_params.get("next"))
    mcp_config = {"mcpServers": {"lorahouse": {"url": f"{pg.base_url}/mcp",
                                               "headers": {"Authorization": "Bearer lh_<prefix>_<secret>"}}}}  # fmt: skip
    rail = Rail(
        calls=[
            AgentCall("GET", "/v1/me", scope="any", result={"hf_username": "you", "role": "user", "hf_write_access": False,
                      "scopes": ["read", "pull"], "via": "api_key"},
                      mcp_note="Agents never use OAuth: create a scoped key under API keys and send it as a Bearer token."),
            AgentCall("GET", "/mcp", auth="key", mcp_note="MCP client config (streamable HTTP):", result=mcp_config,
                      result_note="client config"),
        ],
        notes=["Browsers sign in with Hugging Face; write access is requested only when you upload files."],
    )  # fmt: skip
    return pg.render(
        "account/login.html", rail=rail, next=nxt, hf_enabled=pg.settings.hf_oauth_enabled,
        dev_login=pg.settings.dev_login, roles=[r.value for r in Role],
    )  # fmt: skip


@router.post("/logout", summary="Sign out")
@html_page
def logout(form: FormData = Depends(read_form), pg: PageCtx = Depends(page_ctx)) -> Response:
    """Clear the session (CSRF-checked)."""
    pg.mutate(form)
    web_session.logout(pg.request)
    return pg.redirect("/")


@router.get("/me/adapters", summary="My adapters")
@html_page
def my_adapters(pg: PageCtx = Depends(page_ctx)) -> Response:
    """The caller's adapters grouped by status, with review notes and latest version status."""
    principal = pg.require_user()
    rows = pg.session.scalars(
        select(Adapter).where(Adapter.owner_id == principal.user.id).order_by(Adapter.updated_at.desc())
    ).all()
    latest = {}
    if rows:
        top = (
            select(AdapterVersion.adapter_id, func.max(AdapterVersion.version).label("v"))
            .where(AdapterVersion.adapter_id.in_([a.id for a in rows]))
            .group_by(AdapterVersion.adapter_id)
            .subquery()
        )
        for ver in pg.session.scalars(
            select(AdapterVersion).join(top, (AdapterVersion.adapter_id == top.c.adapter_id) & (AdapterVersion.version == top.c.v))
        ):
            latest[ver.adapter_id] = ver
    groups = {s: [a for a in rows if a.status.value == s] for s in STATUS_ORDER}
    first = rows[0].ref if rows else "<ns>/<name>"
    rail = Rail(
        calls=[
            AgentCall("GET", f"/v1/adapters/{first}", scope="read", mcp_tool="get_adapter", mcp_args={"ref": first},
                      mcp_note=""),
        ],
        notes=["There is no REST list of your own adapters yet; fetch each one by ref (owners also see unlist_reason)."],
    )  # fmt: skip
    return pg.render("account/mine.html", active="mine", rail=rail, groups=groups, latest=latest, total=len(rows))
