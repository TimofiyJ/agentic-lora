"""Schemas for /v1/me and API keys (spec §7.1)."""

import uuid
from datetime import datetime

from pydantic import Field

from lorahouse.config import API_KEY_DEFAULT_TTL_DAYS, API_KEY_MAX_TTL_DAYS
from lorahouse.schemas.common import RequestSchema, Schema


class MeResponse(Schema):
    """Who is calling and with which scopes."""

    hf_username: str
    role: str
    hf_write_access: bool
    scopes: list[str]
    via: str = Field(description="session or api_key")
    csrf_token: str | None = Field(None, description="Only for browser sessions")


class ApiKeyCreate(RequestSchema):
    """Create-key request. Scopes are validated by the handler (400 ``invalid_scope``)."""

    name: str = Field(min_length=1, max_length=64)
    scopes: list[str] = Field(min_length=1, examples=[["read", "pull"]])
    profile_ids: list[uuid.UUID] | None = None
    expires_in_days: int = Field(API_KEY_DEFAULT_TTL_DAYS, ge=1, le=API_KEY_MAX_TTL_DAYS)


class ApiKeyOut(Schema):
    """A key as listed (never includes the secret)."""

    id: uuid.UUID
    name: str
    prefix: str
    scopes: list[str]
    profile_ids: list[uuid.UUID] | None = None
    expires_at: datetime | None = None
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None
    created_at: datetime


class ApiKeyCreated(ApiKeyOut):
    """Create-key response; ``key`` is shown exactly once."""

    key: str = Field(examples=["lh_a1b2c3d4_0Zx…"])
