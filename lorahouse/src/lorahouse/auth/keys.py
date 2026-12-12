"""API key generation, hashing and verification (spec §5.2, §12.1)."""

import hashlib
import hmac
import re
import secrets
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from lorahouse.config import API_KEY_DEFAULT_TTL_DAYS, API_KEY_MAX_TTL_DAYS
from lorahouse.models import ApiKey, User
from lorahouse.models.enums import Scope

KEY_PATTERN = re.compile(r"^lh_([a-z0-9]{8})_([0-9A-Za-z]{20,64})$")
_PREFIX_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
LAST_USED_RESOLUTION = timedelta(minutes=1)
VALID_SCOPES = frozenset(s.value for s in Scope)


def _base62(data: bytes) -> str:
    n = int.from_bytes(data, "big")
    out = []
    while n:
        n, rem = divmod(n, 62)
        out.append(_BASE62[rem])
    return "".join(reversed(out)).rjust(43, "0")


def generate_key() -> tuple[str, str, str]:
    """Generate a new key.

    Returns:
        ``(full_key, prefix, secret)`` where ``full_key = lh_<prefix>_<secret>``
        and the secret is 32 random bytes in base62.
    """
    prefix = "".join(secrets.choice(_PREFIX_ALPHABET) for _ in range(8))
    secret = _base62(secrets.token_bytes(32))
    return f"lh_{prefix}_{secret}", prefix, secret


def hash_secret(secret: str, pepper: str) -> bytes:
    """HMAC-SHA256 the secret with the server pepper.

    Args:
        secret: Secret part of the key.
        pepper: ``LH_KEY_PEPPER``.

    Returns:
        32-byte digest.
    """
    return hmac.new(pepper.encode(), secret.encode(), hashlib.sha256).digest()


def parse_key(token: str) -> tuple[str, str] | None:
    """Split a presented key into prefix and secret.

    Args:
        token: Raw bearer token.

    Returns:
        ``(prefix, secret)`` or None when the format is wrong.
    """
    match = KEY_PATTERN.match(token.strip())
    return (match.group(1), match.group(2)) if match else None


def create_api_key(
    session: Session,
    user: User,
    *,
    name: str,
    scopes: list[str],
    pepper: str,
    profile_ids: list[uuid.UUID] | None = None,
    expires_in_days: int | None = API_KEY_DEFAULT_TTL_DAYS,
) -> tuple[ApiKey, str]:
    """Create and persist an API key for a user.

    Args:
        session: Open session.
        user: Owner of the key.
        name: Display name.
        scopes: Subset of ``read``, ``pull``, ``write``, ``delete``.
        pepper: ``LH_KEY_PEPPER``.
        profile_ids: Optional server profile restriction for ``pull``.
        expires_in_days: Lifetime in days (1..365); None means the default.

    Returns:
        ``(api_key_row, full_key)``. The full key is never stored.

    Raises:
        ValueError: On unknown scopes, empty scopes or an out-of-range lifetime.
    """
    unknown = set(scopes) - VALID_SCOPES
    if unknown or not scopes:
        raise ValueError(f"invalid scopes: {sorted(unknown) or 'empty'}")
    days = API_KEY_DEFAULT_TTL_DAYS if expires_in_days is None else expires_in_days
    if not 1 <= days <= API_KEY_MAX_TTL_DAYS:
        raise ValueError("expires_in_days must be between 1 and 365")
    for _ in range(5):
        full_key, prefix, secret = generate_key()
        if session.scalar(select(ApiKey.id).where(ApiKey.prefix == prefix)) is None:
            break
    row = ApiKey(
        user_id=user.id,
        name=name,
        prefix=prefix,
        key_hash=hash_secret(secret, pepper),
        scopes=sorted(set(scopes), key=[s.value for s in Scope].index),
        profile_ids=profile_ids or None,
        expires_at=datetime.now(UTC) + timedelta(days=days),
    )
    session.add(row)
    session.flush()
    return row, full_key


def authenticate_key(session: Session, token: str, pepper: str, now: datetime | None = None) -> ApiKey | None:
    """Resolve a presented key to an active ApiKey row.

    Compares hashes in constant time and touches ``last_used_at`` at most
    once a minute.

    Args:
        session: Open session.
        token: Raw bearer token.
        pepper: ``LH_KEY_PEPPER``.
        now: Clock override for tests.

    Returns:
        The key, or None if it is malformed, unknown, revoked, expired or its user is disabled.
    """
    parsed = parse_key(token)
    if parsed is None:
        return None
    prefix, secret = parsed
    row = session.scalar(select(ApiKey).where(ApiKey.prefix == prefix))
    if row is None or not hmac.compare_digest(row.key_hash, hash_secret(secret, pepper)):
        return None
    now = now or datetime.now(UTC)
    if row.revoked_at is not None or (row.expires_at is not None and row.expires_at <= now):
        return None
    if row.user.disabled_at is not None:
        return None
    if row.last_used_at is None or now - row.last_used_at >= LAST_USED_RESOLUTION:
        row.last_used_at = now
    return row
