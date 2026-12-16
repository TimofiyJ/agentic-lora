"""``/v1/me`` and API key management (spec §7.1). Keys cannot manage keys."""

import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from lorahouse import audit
from lorahouse.auth import Principal, require_principal, require_session
from lorahouse.auth.deps import get_settings_dep
from lorahouse.auth.keys import VALID_SCOPES, create_api_key
from lorahouse.auth.session import csrf_token
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.errors import APIError, not_found
from lorahouse.models import ApiKey, ServerProfile
from lorahouse.models.enums import Scope
from lorahouse.schemas.auth import ApiKeyCreate, ApiKeyCreated, ApiKeyOut, MeResponse
from lorahouse.schemas.common import ERROR_RESPONSES

router = APIRouter(tags=["auth"], responses=ERROR_RESPONSES)

_SCOPE_ORDER = [s.value for s in Scope]


@router.get("/me", response_model=MeResponse, summary="Who am I")
def me(request: Request, principal: Principal = Depends(require_principal())) -> MeResponse:
    """Return the caller's identity and effective scopes."""
    return MeResponse(
        hf_username=principal.user.hf_username,
        role=principal.user.role.value,
        hf_write_access=principal.user.hf_write_access,
        scopes=sorted(principal.scopes, key=_SCOPE_ORDER.index),
        via=principal.via,
        csrf_token=csrf_token(request) if principal.via == "session" else None,
    )


@router.get("/api-keys", response_model=list[ApiKeyOut], summary="List my API keys")
def list_keys(
    principal: Principal = Depends(require_session()), session: Session = Depends(get_session)
) -> list[ApiKey]:
    """List the caller's non-revoked keys, newest first."""
    stmt = (
        select(ApiKey)
        .where(ApiKey.user_id == principal.user.id, ApiKey.revoked_at.is_(None))
        .order_by(ApiKey.created_at.desc())
    )
    return list(session.scalars(stmt))


@router.post("/api-keys", response_model=ApiKeyCreated, status_code=201, summary="Create an API key")
def create_key(
    body: ApiKeyCreate,
    request: Request,
    principal: Principal = Depends(require_session()),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings_dep),
) -> ApiKeyCreated:
    """Create a key; the secret is returned once.

    Raises:
        APIError: 400 ``invalid_scope``; 404 ``profile_not_found`` for foreign profile ids.
    """
    unknown = sorted(set(body.scopes) - VALID_SCOPES)
    if unknown:
        raise APIError(400, "invalid_scope", f"Unknown scope '{unknown[0]}'", {"allowed": _SCOPE_ORDER})
    if body.profile_ids:
        owned = set(
            session.scalars(
                select(ServerProfile.id).where(
                    ServerProfile.id.in_(body.profile_ids), ServerProfile.owner_id == principal.user.id
                )
            )
        )
        missing = [str(p) for p in body.profile_ids if p not in owned]
        if missing:
            raise APIError(404, "profile_not_found", "Unknown server profile", {"profile_ids": missing})
    row, full_key = create_api_key(
        session,
        principal.user,
        name=body.name,
        scopes=body.scopes,
        pepper=settings.key_pepper.get_secret_value(),
        profile_ids=body.profile_ids,
        expires_in_days=body.expires_in_days,
    )
    audit.record(
        session,
        "api_key.create",
        principal=principal,
        target_type="api_key",
        target_id=row.id,
        request=request,
        details={"name": row.name, "prefix": row.prefix, "scopes": row.scopes},
    )
    # Commit before replying: the session dependency commits only after the response is sent.
    session.commit()
    return ApiKeyCreated.model_validate({**ApiKeyOut.model_validate(row).model_dump(), "key": full_key})


@router.delete("/api-keys/{key_id}", status_code=204, summary="Revoke an API key")
def revoke_key(
    key_id: uuid.UUID,
    request: Request,
    principal: Principal = Depends(require_session()),
    session: Session = Depends(get_session),
) -> Response:
    """Revoke immediately. Idempotent for already-revoked keys.

    Raises:
        APIError: 404 when the key does not belong to the caller.
    """
    row = session.get(ApiKey, key_id)
    if row is None or row.user_id != principal.user.id:
        raise not_found("API key")
    if row.revoked_at is None:
        row.revoked_at = datetime.now(UTC)
        audit.record(
            session,
            "api_key.revoke",
            principal=principal,
            target_type="api_key",
            target_id=row.id,
            request=request,
            details={"prefix": row.prefix},
        )
    # Revocation must be visible before the client sees the 204.
    session.commit()
    return Response(status_code=204)
