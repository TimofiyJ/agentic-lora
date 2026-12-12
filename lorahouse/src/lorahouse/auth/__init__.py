"""Authentication and authorisation: API keys, sessions, HF OAuth, scope guards."""

from lorahouse.auth.deps import (
    AuthGuard,
    ensure_owner,
    get_principal_optional,
    public_or_scopes,
    require_principal,
    require_role,
    require_scopes,
    require_session,
)
from lorahouse.auth.principal import Principal

__all__ = [
    "AuthGuard",
    "Principal",
    "ensure_owner",
    "get_principal_optional",
    "public_or_scopes",
    "require_principal",
    "require_role",
    "require_scopes",
    "require_session",
]
