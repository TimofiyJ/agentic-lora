"""FastAPI dependencies that authenticate callers and enforce scopes (spec §7, §12.2).

Every ``/v1`` route must declare exactly one :class:`AuthGuard`, built with
one of the factories below; ``tests/test_scope_matrix.py`` enforces this.
"""

import uuid
from typing import Literal

import structlog
from fastapi import Depends, Request
from sqlalchemy.orm import Session

from lorahouse import audit
from lorahouse.auth.keys import authenticate_key
from lorahouse.auth.principal import Principal
from lorahouse.auth.session import csrf_ok, session_user_id
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.errors import APIError, forbidden, unauthenticated
from lorahouse.models import User
from lorahouse.models.enums import AuditOutcome, Role

log = structlog.get_logger(__name__)

GuardMode = Literal["public", "scoped", "session", "role"]
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def get_settings_dep(request: Request) -> Settings:
    """Return the app's settings (``app.state.settings``)."""
    return request.app.state.settings


def resolve_principal(request: Request, session: Session) -> Principal | None:
    """Authenticate the request from a bearer key or the session cookie.

    Args:
        request: Current request.
        session: Open DB session.

    Returns:
        The principal, or None for anonymous requests.

    Raises:
        APIError: 401 when a bearer token is presented but invalid.
    """
    cached = getattr(request.state, "principal", None)
    if cached is not None:
        return cached
    auth = request.headers.get("authorization")
    settings: Settings = request.app.state.settings
    principal: Principal | None = None
    if auth:
        scheme, _, token = auth.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise unauthenticated("Malformed Authorization header")
        key = authenticate_key(session, token, settings.key_pepper.get_secret_value())
        if key is None:
            raise unauthenticated("Invalid, expired or revoked API key")
        principal = Principal.from_key(key)
    else:
        user_id = session_user_id(request)
        if user_id is not None:
            user = session.get(User, user_id)
            if user is not None and user.disabled_at is None:
                principal = Principal.from_session(user)
    request.state.principal = principal
    return principal


def _deny(request: Request, session: Session, principal: Principal, error: APIError) -> APIError:
    audit.record(
        session,
        "authz.denied",
        principal=principal,
        outcome=AuditOutcome.denied,
        request=request,
        target_type="route",
        target_id=f"{request.method} {request.url.path}",
        details={"code": error.code, **(error.details or {})},
    )
    session.commit()
    return error


class AuthGuard:
    """Callable dependency enforcing one route's auth policy.

    Args:
        mode: ``public`` (anonymous allowed; keys still need ``scopes``),
            ``scoped`` (key or session with ``scopes``), ``session`` (browser
            session only, keys rejected) or ``role`` (session with ``role``).
        scopes: Scopes a key must hold. Sessions hold all scopes.
        role: Minimum role for ``mode='role'``.
    """

    def __init__(self, mode: GuardMode, scopes: tuple[str, ...] = (), role: Role | None = None) -> None:
        self.mode = mode
        self.scopes = scopes
        self.role = role

    def __repr__(self) -> str:
        return f"AuthGuard(mode={self.mode!r}, scopes={self.scopes!r}, role={self.role!r})"

    def __call__(self, request: Request, session: Session = Depends(get_session)) -> Principal | None:
        principal = resolve_principal(request, session)
        if principal is None:
            if self.mode == "public":
                return None
            raise unauthenticated()
        if self.mode in ("session", "role") and principal.via != "session":
            raise _deny(request, session, principal, forbidden("session_required", "This endpoint requires a browser session"))
        if self.mode == "role" and self.role is not None and not _role_at_least(principal.user.role, self.role):
            raise _deny(
                request,
                session,
                principal,
                forbidden("insufficient_role", f"Requires role '{self.role.value}'", {"required": self.role.value}),
            )
        missing = [s for s in self.scopes if s not in principal.scopes]
        if missing:
            raise _deny(
                request,
                session,
                principal,
                forbidden("insufficient_scope", f"API key lacks scope '{missing[0]}'", {"required": missing[0]}),
            )
        if principal.via == "session" and request.method not in SAFE_METHODS and not csrf_ok(request):
            raise _deny(request, session, principal, forbidden("csrf_failed", "Missing or invalid X-CSRF-Token header"))
        return principal


def _role_at_least(actual: Role, required: Role) -> bool:
    order = [Role.user, Role.curator, Role.admin]
    return order.index(actual) >= order.index(required)


def public_or_scopes(*scopes: str) -> AuthGuard:
    """Public endpoint; a presented key must hold ``scopes`` (spec "public/`read`")."""
    return AuthGuard("public", scopes)


def require_scopes(*scopes: str) -> AuthGuard:
    """Authenticated endpoint; a key must hold every scope, sessions hold all."""
    return AuthGuard("scoped", scopes)


def require_principal() -> AuthGuard:
    """Any authenticated caller, no scope needed."""
    return AuthGuard("scoped", ())


def require_session() -> AuthGuard:
    """Browser session only; API keys get 403 ``session_required``."""
    return AuthGuard("session", ())


def require_role(role: Role) -> AuthGuard:
    """Browser session with at least ``role`` (agents cannot approve, spec §12.2)."""
    return AuthGuard("role", (), role)


def get_principal_optional(request: Request, session: Session = Depends(get_session)) -> Principal | None:
    """Resolve the caller without enforcing anything (for pages and public reads)."""
    return resolve_principal(request, session)


def ensure_owner(principal: Principal, owner_id: uuid.UUID) -> None:
    """Raise 403 ``not_owner`` unless the principal owns the resource or is a curator.

    Args:
        principal: Acting principal.
        owner_id: Owner of the target resource.

    Raises:
        APIError: 403 ``not_owner``.
    """
    if not principal.can_manage(owner_id):
        raise forbidden("not_owner", "You do not own this resource")
