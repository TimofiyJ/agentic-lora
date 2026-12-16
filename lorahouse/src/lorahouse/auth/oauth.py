"""Browser login routes: HF OAuth login/callback, logout and the optional dev login (spec §7.1)."""

import secrets
from datetime import UTC, datetime

import httpx
import structlog
from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from lorahouse import audit
from lorahouse.auth import hf_oauth
from lorahouse.auth import session as web_session
from lorahouse.auth.crypto import TokenCipher
from lorahouse.auth.deps import get_settings_dep
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.errors import APIError
from lorahouse.models import User
from lorahouse.models.enums import ActorType, AuditOutcome, Role

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

_STATE_KEY = "oauth_state"
_WRITE_KEY = "oauth_write"
_NEXT_KEY = "oauth_next"


def _redirect_uri(settings: Settings) -> str:
    return f"{settings.base_url.rstrip('/')}/auth/callback"


def _safe_next(next_url: str | None) -> str:
    return next_url if next_url and next_url.startswith("/") and not next_url.startswith("//") else "/"


@router.get("/login", summary="Redirect to Hugging Face OAuth")
def login(
    request: Request,
    write: int = Query(0, ge=0, le=1, description="1 requests write-repos + manage-repos for uploads"),
    next: str | None = Query(None, description="Local path to return to"),
    settings: Settings = Depends(get_settings_dep),
) -> RedirectResponse:
    """Start the OAuth flow.

    Raises:
        APIError: 503 ``unavailable`` when HF OAuth is not configured.
    """
    if not settings.hf_oauth_enabled:
        raise APIError(503, "unavailable", "HF OAuth is not configured")
    state = secrets.token_urlsafe(24)
    request.session[_STATE_KEY] = state
    request.session[_WRITE_KEY] = bool(write)
    request.session[_NEXT_KEY] = _safe_next(next)
    url = hf_oauth.authorize_url(
        settings.hf_endpoint, settings.hf_oauth_client_id or "", _redirect_uri(settings), state, bool(write)
    )
    return RedirectResponse(url, status_code=302)


@router.get("/callback", summary="HF OAuth callback")
async def callback(
    request: Request,
    code: str = Query(...),
    state: str = Query(...),
    settings: Settings = Depends(get_settings_dep),
    session: Session = Depends(get_session),
) -> RedirectResponse:
    """Exchange the code, upsert the user, store an encrypted write token, set the cookie.

    Raises:
        APIError: 400 ``invalid_state``, 424 ``hf_upstream_error`` or 503 ``unavailable``.
    """
    if not settings.hf_oauth_enabled:
        raise APIError(503, "unavailable", "HF OAuth is not configured")
    expected = request.session.pop(_STATE_KEY, None)
    next_url = request.session.pop(_NEXT_KEY, "/")
    request.session.pop(_WRITE_KEY, None)
    if not expected or not secrets.compare_digest(expected, state):
        raise APIError(400, "invalid_state", "OAuth state mismatch")
    try:
        identity = await hf_oauth.exchange_code(
            settings.hf_endpoint,
            settings.hf_oauth_client_id or "",
            settings.hf_oauth_client_secret.get_secret_value() if settings.hf_oauth_client_secret else "",
            code,
            _redirect_uri(settings),
            client=getattr(request.app.state, "http_client", None),
        )
    except (httpx.HTTPError, KeyError) as exc:
        log.warning("hf_oauth_failed", error=type(exc).__name__)
        raise APIError(424, "hf_upstream_error", "Hugging Face OAuth exchange failed") from exc
    user = upsert_user(session, identity, settings)
    session.flush()
    web_session.login(request, user.id)
    audit.record(
        session,
        "auth.login",
        actor_type=ActorType.human,
        actor_user_id=user.id,
        target_type="user",
        target_id=user.id,
        request=request,
        details={"method": "hf_oauth", "write_access": user.hf_write_access},
    )
    return RedirectResponse(next_url, status_code=303)


def upsert_user(session: Session, identity: hf_oauth.HFIdentity, settings: Settings) -> User:
    """Create or update the user for an HF identity; encrypt write tokens.

    Args:
        session: Open session.
        identity: Result of the code exchange.
        settings: App settings (for the token cipher).

    Returns:
        The user row (not yet committed).
    """
    user = session.scalar(select(User).where(User.hf_user_id == identity.sub))
    if user is None:
        user = User(hf_user_id=identity.sub, hf_username=identity.username, role=Role.user)
        session.add(user)
    user.hf_username = identity.username
    user.display_name = identity.display_name
    user.avatar_url = identity.avatar_url
    user.email = identity.email
    user.hf_orgs = [o for o in identity.orgs if o]
    user.last_login_at = datetime.now(UTC)
    if set(hf_oauth.WRITE_SCOPES) & set(identity.scopes):
        cipher = TokenCipher.from_settings(settings)
        user.hf_token_enc = cipher.encrypt(identity.access_token)
        user.hf_refresh_token_enc = cipher.encrypt(identity.refresh_token) if identity.refresh_token else None
        user.hf_token_expires_at = identity.expires_at
        user.hf_token_scopes = identity.scopes
        user.enc_key_id = cipher.current_key_id
    return user


@router.post("/logout", status_code=204, summary="Clear the session")
def logout(request: Request) -> Response:
    """Clear the session cookie contents."""
    web_session.logout(request)
    return Response(status_code=204)


def dev_login(
    request: Request,
    username: str = Query("dev", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,38}$"),
    role: Role = Query(Role.admin),
    next: str | None = Query(None),
    session: Session = Depends(get_session),
) -> Response:
    """Log in as a local user without HF (only mounted when ``LH_DEV_LOGIN=true``).

    Returns:
        A redirect to ``next`` if given, else JSON with the CSRF token.
    """
    user = session.scalar(select(User).where(User.hf_username == username))
    if user is None:
        user = User(hf_user_id=f"dev:{username}", hf_username=username, display_name=username, role=role)
        session.add(user)
    user.role = role
    user.last_login_at = datetime.now(UTC)
    session.flush()
    csrf = web_session.login(request, user.id)
    audit.record(
        session,
        "auth.login",
        actor_type=ActorType.human,
        actor_user_id=user.id,
        target_type="user",
        target_id=user.id,
        outcome=AuditOutcome.ok,
        request=request,
        details={"method": "dev_login"},
    )
    if next:
        return RedirectResponse(_safe_next(next), status_code=303)
    return JSONResponse({"hf_username": user.hf_username, "role": user.role.value, "csrf_token": csrf})


def build_router(settings: Settings) -> APIRouter:
    """Return the /auth router, adding ``GET /auth/dev-login`` only when enabled.

    Args:
        settings: App settings.

    Returns:
        A router mounted at the root (paths start with ``/auth``).
    """
    r = APIRouter()
    r.include_router(router)
    if settings.dev_login:
        r.add_api_route("/auth/dev-login", dev_login, methods=["GET"], tags=["auth"], summary="Dev login (LH_DEV_LOGIN)")
    return r
