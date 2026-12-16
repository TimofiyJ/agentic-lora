"""Signed-cookie browser sessions and CSRF tokens (spec §12.1)."""

import secrets
import uuid

from fastapi import Request

SESSION_USER_KEY = "uid"
SESSION_CSRF_KEY = "csrf"
SESSION_COOKIE = "lh_session"
CSRF_HEADER = "X-CSRF-Token"


def login(request: Request, user_id: uuid.UUID) -> str:
    """Bind a user to the session and rotate the CSRF token.

    Args:
        request: Current request (SessionMiddleware must be installed).
        user_id: Logged-in user id.

    Returns:
        The new CSRF token.
    """
    request.session.clear()
    csrf = secrets.token_urlsafe(32)
    request.session[SESSION_USER_KEY] = str(user_id)
    request.session[SESSION_CSRF_KEY] = csrf
    return csrf


def logout(request: Request) -> None:
    """Clear the session."""
    request.session.clear()


def session_user_id(request: Request) -> uuid.UUID | None:
    """Return the session's user id, if any."""
    if "session" not in request.scope:
        return None
    raw = request.session.get(SESSION_USER_KEY)
    try:
        return uuid.UUID(raw) if raw else None
    except ValueError:
        return None


def csrf_token(request: Request) -> str | None:
    """Return the session's CSRF token, if any."""
    if "session" not in request.scope:
        return None
    return request.session.get(SESSION_CSRF_KEY)


def csrf_ok(request: Request) -> bool:
    """Check the ``X-CSRF-Token`` header (or ``csrf_token`` form field via header only) against the session."""
    expected = csrf_token(request)
    presented = request.headers.get(CSRF_HEADER)
    return bool(expected and presented and secrets.compare_digest(expected, presented))
