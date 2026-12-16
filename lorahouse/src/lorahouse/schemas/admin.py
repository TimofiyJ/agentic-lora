"""Schemas for admin, review queue, audit and vocab (spec §7.7)."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import Field

from lorahouse.schemas.common import RequestSchema, Schema


class ValidationSummary(Schema):
    """Counts of validation issues on the latest version."""

    errors: int = 0
    warnings: int = 0


class ReviewQueueItem(Schema):
    """A pending adapter awaiting curator review."""

    ref: str
    owner: str
    capability_summary: str
    injection_flags: dict[str, Any] | None = None
    validation: ValidationSummary
    created_at: datetime


class ReviewQueueResponse(Schema):
    """``GET /v1/admin/review-queue`` response."""

    items: list[ReviewQueueItem]


class RejectRequest(RequestSchema):
    """Reject body."""

    reason: str = Field(min_length=1, max_length=500)


class TrustedRequest(RequestSchema):
    """Set or clear trusted publisher."""

    trusted: bool


class AuditQuery(Schema):
    """Query parameters of ``GET /v1/admin/audit``."""

    actor: str | None = None
    action: str | None = None
    target: str | None = None
    since: datetime | None = None
    limit: int = Field(50, ge=1, le=200)
    cursor: str | None = None


class AuditEntryOut(Schema):
    """One audit row."""

    id: int
    ts: datetime
    actor_type: str
    actor_user_id: uuid.UUID | None = None
    actor_api_key_id: uuid.UUID | None = None
    action: str
    target_type: str | None = None
    target_id: str | None = None
    outcome: str
    request_id: str | None = None
    ip: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class AuditPage(Schema):
    """Paginated audit entries."""

    items: list[AuditEntryOut]
    next_cursor: str | None = None


class VocabOut(Schema):
    """``GET /v1/vocab`` response."""

    tasks: list[str]
    domains: list[str]
    base_models: list[str]
    licenses: list[str]
