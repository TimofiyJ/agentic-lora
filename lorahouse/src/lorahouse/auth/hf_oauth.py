"""Minimal Hugging Face OAuth (authorization code) client."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode

import httpx

BASE_SCOPES = ("openid", "profile", "email")
WRITE_SCOPES = ("write-repos", "manage-repos")


@dataclass
class HFIdentity:
    """User info returned by HF after a successful code exchange."""

    sub: str
    username: str
    display_name: str | None
    avatar_url: str | None
    email: str | None
    orgs: list[str]
    access_token: str
    refresh_token: str | None
    expires_at: datetime | None
    scopes: list[str] = field(default_factory=list)


def authorize_url(endpoint: str, client_id: str, redirect_uri: str, state: str, write: bool) -> str:
    """Build the HF authorize URL.

    Args:
        endpoint: ``LH_HF_ENDPOINT``.
        client_id: OAuth client id.
        redirect_uri: Our callback URL.
        state: Anti-CSRF state stored in the session.
        write: Whether to request repo write scopes (incremental consent).

    Returns:
        The URL to redirect the browser to.
    """
    scopes = BASE_SCOPES + (WRITE_SCOPES if write else ())
    query = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(scopes),
        "state": state,
    }
    return f"{endpoint.rstrip('/')}/oauth/authorize?{urlencode(query)}"


async def exchange_code(
    endpoint: str, client_id: str, client_secret: str, code: str, redirect_uri: str, client: httpx.AsyncClient | None = None
) -> HFIdentity:
    """Exchange an authorization code and fetch the user's identity.

    Args:
        endpoint: ``LH_HF_ENDPOINT``.
        client_id: OAuth client id.
        client_secret: OAuth client secret.
        code: Authorization code from the callback.
        redirect_uri: The same redirect URI used at authorize time.
        client: Optional shared HTTP client.

    Returns:
        The identity plus tokens.

    Raises:
        httpx.HTTPStatusError: When HF rejects the exchange or userinfo call.
    """
    base = endpoint.rstrip("/")
    owns = client is None
    client = client or httpx.AsyncClient(timeout=15)
    try:
        token_resp = await client.post(
            f"{base}/oauth/token",
            data={"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri, "client_id": client_id},
            auth=(client_id, client_secret),
        )
        token_resp.raise_for_status()
        token: dict[str, Any] = token_resp.json()
        info_resp = await client.get(
            f"{base}/oauth/userinfo", headers={"Authorization": f"Bearer {token['access_token']}"}
        )
        info_resp.raise_for_status()
        info: dict[str, Any] = info_resp.json()
    finally:
        if owns:
            await client.aclose()
    expires_in = token.get("expires_in")
    return HFIdentity(
        sub=str(info["sub"]),
        username=info.get("preferred_username") or info.get("name") or str(info["sub"]),
        display_name=info.get("name"),
        avatar_url=info.get("picture"),
        email=info.get("email"),
        orgs=[o.get("preferred_username") or o.get("name") for o in info.get("orgs", []) if isinstance(o, dict)],
        access_token=token["access_token"],
        refresh_token=token.get("refresh_token"),
        expires_at=datetime.now(UTC) + timedelta(seconds=int(expires_in)) if expires_in else None,
        scopes=str(token.get("scope", "")).split(),
    )
