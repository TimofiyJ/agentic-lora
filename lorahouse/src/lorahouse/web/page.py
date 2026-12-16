"""Per-request page context: session principal, CSRF, rendering, errors and redirects.

The web UI is browser-session only: API keys are ignored here, and every
mutating form must carry the session CSRF token (hidden ``csrf_token`` field
or the ``X-CSRF-Token`` header that htmx sends from ``<body hx-headers>``).
"""

import functools
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

from fastapi import Depends, Request
from fastapi.responses import RedirectResponse, Response
from pydantic import ValidationError
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session
from starlette.datastructures import FormData

from lorahouse.auth.principal import Principal
from lorahouse.auth.session import CSRF_HEADER, csrf_token, session_user_id
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.errors import APIError, forbidden
from lorahouse.models import Adapter, ApiKey, Pool, ServerProfile, User
from lorahouse.models.enums import AdapterStatus, PoolStatus, Role, Visibility
from lorahouse.services import pull_jobs
from lorahouse.web.agent_view import Rail
from lorahouse.web.render import templates

FLASH_KEY = "flash"


class LoginRequired(Exception):
    """Raised by a page or action that needs a signed-in user."""


def web_principal(request: Request, session: Session) -> Principal | None:
    """Resolve the browser-session user (bearer keys are ignored by the web UI).

    Args:
        request: Current request.
        session: Open DB session.

    Returns:
        A session principal, or None when signed out.
    """
    user_id = session_user_id(request)
    if user_id is None:
        return None
    user = session.get(User, user_id)
    if user is None or user.disabled_at is not None:
        return None
    return Principal.from_session(user)


def pydantic_errors(exc: ValidationError) -> list[str]:
    """Flatten a pydantic error into ``field: message`` lines."""
    out = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
        out.append(f"{loc}: {err.get('msg', 'invalid')}" if loc else str(err.get("msg", "invalid")))
    return out


@dataclass
class PageCtx:
    """Everything a web handler needs for one request.

    Attributes:
        request: Current request.
        session: Request-scoped DB session (committed by ``get_session``).
        settings: App settings.
        principal: Signed-in session principal, or None.
    """

    request: Request
    session: Session
    settings: Settings
    principal: Principal | None

    @property
    def user(self) -> User | None:
        """The signed-in user, if any."""
        return self.principal.user if self.principal else None

    @property
    def is_htmx(self) -> bool:
        """Whether htmx issued the request."""
        return self.request.headers.get("HX-Request") == "true"

    @property
    def base_url(self) -> str:
        """Public base URL without a trailing slash."""
        return self.settings.base_url.rstrip("/")

    def require_user(self) -> Principal:
        """Return the principal or raise :class:`LoginRequired`."""
        if self.principal is None:
            raise LoginRequired()
        return self.principal

    def require_role(self, role: Role) -> Principal:
        """Require a signed-in user holding at least ``role``.

        Raises:
            LoginRequired: When signed out.
            APIError: 403 ``insufficient_role``.
        """
        principal = self.require_user()
        allowed = principal.is_admin if role == Role.admin else principal.is_curator if role == Role.curator else True
        if not allowed:
            raise forbidden("insufficient_role", f"Requires role '{role.value}'", {"required": role.value})
        return principal

    def check_csrf(self, form: FormData | None) -> None:
        """Compare the presented CSRF token with the session's.

        Raises:
            APIError: 403 ``csrf_failed``.
        """
        expected = csrf_token(self.request)
        presented = self.request.headers.get(CSRF_HEADER)
        if not presented and form is not None:
            raw = form.get("csrf_token")
            presented = raw if isinstance(raw, str) else None
        if not (expected and presented and secrets.compare_digest(expected, presented)):
            raise forbidden("csrf_failed", "Missing or invalid CSRF token; reload the page and try again")

    def mutate(self, form: FormData | None) -> Principal:
        """Guard for every mutating web action: signed in plus a valid CSRF token."""
        principal = self.require_user()
        self.check_csrf(form)
        return principal

    def flash(self, text: str, level: str = "ok") -> None:
        """Queue a one-time message for the next full page."""
        self.request.session[FLASH_KEY] = [*self.request.session.get(FLASH_KEY, []), {"text": text, "level": level}]

    def redirect(self, url: str) -> Response:
        """Commit, then redirect (303, or ``HX-Redirect`` for htmx requests)."""
        self.session.commit()
        if self.is_htmx:
            return Response(status_code=204, headers={"HX-Redirect": url})
        return RedirectResponse(url, status_code=303)

    def login_redirect(self) -> Response:
        """Send the browser to the login page, returning here afterwards."""
        target = self.request.url.path
        if self.request.method == "GET" and self.request.url.query:
            target += "?" + self.request.url.query
        url = "/login?" + urlencode({"next": target if self.request.method == "GET" else "/"})
        if self.is_htmx:
            return Response(status_code=204, headers={"HX-Redirect": url})
        return RedirectResponse(url, status_code=303)

    def nav(self) -> dict[str, Any]:
        """Counts and runner status for the left nav."""
        s = self.session
        counts: dict[str, Any] = {
            "catalog": s.scalar(select(func.count()).select_from(Adapter).where(Adapter.status == AdapterStatus.listed)),
        }
        visible = (Pool.visibility == Visibility.public) & (Pool.status == PoolStatus.active)
        if self.principal is None:
            counts["pools"] = s.scalar(select(func.count()).select_from(Pool).where(visible))
            return {"counts": counts, "runner": None}
        uid = self.principal.user.id
        counts["pools"] = s.scalar(select(func.count()).select_from(Pool).where(or_(visible, Pool.owner_id == uid)))
        profiles = s.scalars(select(ServerProfile).where(ServerProfile.owner_id == uid).order_by(ServerProfile.created_at)).all()
        counts["profiles"] = len(profiles)
        counts["keys"] = s.scalar(
            select(func.count()).select_from(ApiKey).where(ApiKey.user_id == uid, ApiKey.revoked_at.is_(None))
        )
        counts["mine"] = s.scalar(select(func.count()).select_from(Adapter).where(Adapter.owner_id == uid))
        if self.principal.is_curator:
            counts["review"] = s.scalar(
                select(func.count()).select_from(Adapter).where(Adapter.status == AdapterStatus.pending_review)
            )
        runner = None
        if profiles:
            runner = {"name": profiles[0].name, "online": pull_jobs.runner_online(profiles[0], self.settings)}
        return {"counts": counts, "runner": runner}

    def context(self, active: str, *, full: bool) -> dict[str, Any]:
        """Base template context."""
        ctx: dict[str, Any] = {
            "pg": self,
            "principal": self.principal,
            "user": self.user,
            "csrf": csrf_token(self.request) if self.principal else None,
            "settings": self.settings,
            "base_url": self.base_url,
            "active": active,
        }
        if full:
            ctx["nav"] = self.nav()
            ctx["flashes"] = self.request.session.pop(FLASH_KEY, [])
        return ctx

    def render(self, template: str, *, active: str = "", rail: Rail | None = None, status: int = 200, **ctx: Any) -> Response:
        """Render a full page (layout, nav and rail).

        Args:
            template: Template name.
            active: Nav key to highlight.
            rail: Agent view rail; empty when omitted.
            status: HTTP status.
            **ctx: Template variables.

        Returns:
            The HTML response.
        """
        context = {**self.context(active, full=True), "rail": rail or Rail(), **ctx}
        return templates.TemplateResponse(self.request, template, context, status_code=status)

    def fragment(self, template: str, *, status: int = 200, **ctx: Any) -> Response:
        """Render an htmx partial (no nav, no flash consumption)."""
        context = {**self.context("", full=False), **ctx}
        return templates.TemplateResponse(self.request, template, context, status_code=status)

    def error(self, exc: APIError) -> Response:
        """Render an API error as a page (or an inline box for htmx)."""
        envelope = {"error": {"code": exc.code, "message": exc.message, "details": exc.details}}
        if self.is_htmx:
            return self.fragment("_error.html", status=exc.status_code, error=exc)
        rail = Rail(notes=["Agents receive the same error as the REST envelope below (spec §7)."])
        return self.render("error.html", status=exc.status_code, error=exc, envelope=envelope, rail=rail)


def page_ctx(request: Request, session: Session = Depends(get_session)) -> PageCtx:
    """FastAPI dependency building the :class:`PageCtx`."""
    return PageCtx(request, session, request.app.state.settings, web_principal(request, session))


async def read_form(request: Request) -> FormData:
    """Parse the urlencoded or multipart body (async, so sync handlers can depend on it)."""
    return await request.form()


def html_page(fn: Callable[..., Response]) -> Callable[..., Response]:
    """Turn login, API and validation errors raised by a handler into pages.

    The handler must take ``pg: PageCtx = Depends(page_ctx)``. On an error the
    DB session is rolled back so no partial change is committed.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Response:
        pg: PageCtx = kwargs["pg"]
        try:
            return fn(*args, **kwargs)
        except LoginRequired:
            pg.session.rollback()
            return pg.login_redirect()
        except APIError as exc:
            pg.session.rollback()
            return pg.error(exc)
        except ValidationError as exc:
            pg.session.rollback()
            return pg.error(APIError(422, "validation_failed", "Invalid input", {"errors": pydantic_errors(exc)}))

    return wrapper
