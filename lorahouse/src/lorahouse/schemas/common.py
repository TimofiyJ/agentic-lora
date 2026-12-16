"""Schemas shared across areas: error envelope, notices, validation issues, pagination."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ScopeName = Literal["read", "pull", "write", "delete"]
UNTRUSTED = "untrusted_user_content"
# Namespaces are HF usernames or orgs (mixed case allowed); names are lowercase slugs.
NAMESPACE_FRAGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]*"
ADAPTER_REF_PATTERN = rf"^{NAMESPACE_FRAGMENT}/[a-z0-9][a-z0-9-]*(@([0-9]+|latest))?$"
POOL_REF_PATTERN = rf"^{NAMESPACE_FRAGMENT}/[a-z0-9][a-z0-9-]*$"
NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{1,62}$"
ALIAS_PATTERN = r"^[a-z][a-z0-9_]{0,47}$"
HF_REPO_PATTERN = r"^[\w.-]+/[\w.-]+$"


class Schema(BaseModel):
    """Base for response schemas (built from ORM objects or dicts)."""

    model_config = ConfigDict(from_attributes=True)


class RequestSchema(BaseModel):
    """Base for request bodies; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


class ErrorBody(Schema):
    """Inner error object."""

    code: str = Field(examples=["insufficient_scope"])
    message: str
    details: dict[str, Any] | None = None
    request_id: str | None = Field(None, examples=["req_01JF3Z8Q0X6V2C7Y4T5R1N9K8M"])


class ErrorEnvelope(Schema):
    """Envelope returned with every 4xx/5xx (spec §7)."""

    error: ErrorBody


class Notice(Schema):
    """A machine-readable warning or reason, e.g. ``{"code":"exceeds_max_loras"}``."""

    code: str
    message: str


class ValidationIssue(Schema):
    """One validator result (spec §6)."""

    code: str
    level: Literal["error", "warn", "info"]
    message: str
    details: dict[str, Any] | None = None


class StatusResponse(Schema):
    """Simple ``{"status": ...}`` response."""

    status: str


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorEnvelope} for code in (400, 401, 403, 404, 409, 422, 429)
}
