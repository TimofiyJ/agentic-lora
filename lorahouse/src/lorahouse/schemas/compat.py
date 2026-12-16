"""Schemas for compatibility checks and server profiles (spec §7.4)."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import Field, field_validator

from lorahouse.models.server_profile import ALLOWED_MAX_LORA_RANKS
from lorahouse.schemas.common import Notice, RequestSchema, Schema

CompatOutcome = Literal["pass", "warn", "fail"]


class InlineProfile(RequestSchema):
    """An ad-hoc profile for ``POST /v1/compat``."""

    base_model: str
    max_lora_rank: int = Field(ge=1)
    max_loras: int = Field(ge=1)
    supported_target_modules: list[str] = Field(default_factory=list)
    base_revision: str | None = None
    max_adapter_bytes: int | None = Field(None, ge=1)


class CompatRequest(RequestSchema):
    """Exactly one of ``profile_id`` or ``profile`` (else 400, checked by the handler)."""

    adapters: list[str] = Field(min_length=1, max_length=32, examples=[["curated/qwen25-sql@1"]])
    profile_id: uuid.UUID | None = None
    profile: InlineProfile | None = None


class CompatResult(Schema):
    """Per-adapter compat outcome."""

    ref: str
    result: CompatOutcome
    reasons: list[Notice] = Field(default_factory=list)


class PoolLevelCompat(Schema):
    """Pool-level summary."""

    fits_max_loras: bool
    count: int
    max_loras: int
    single_base_model: bool
    reasons: list[Notice] = Field(default_factory=list, description="e.g. exceeds_max_loras (warn)")


class CompatResponse(Schema):
    """``POST /v1/compat`` response."""

    results: list[CompatResult]
    pool_level: PoolLevelCompat


class CompatSummary(Schema):
    """Compat badge embedded in search results and pool members."""

    profile: uuid.UUID | None = None
    result: CompatOutcome
    reasons: list[Notice] = Field(default_factory=list)


def _absolute(value: str | None) -> str | None:
    if value is not None and not value.startswith("/"):
        raise ValueError("must be an absolute path")
    return value


class ServerProfileBase(RequestSchema):
    """User fields of §5.6, shared by create and patch."""

    name: str = Field(max_length=64)
    engine: Literal["vllm"] = "vllm"
    engine_version: str | None = None
    base_model: str
    base_revision: str | None = None
    max_lora_rank: int
    max_loras: int = Field(ge=1)
    supported_target_modules: list[str] = Field(default_factory=list)
    max_adapter_bytes: int | None = Field(None, ge=1)
    controller_url: str
    runner_adapters_dir: str
    vllm_adapters_dir: str
    adapters_yaml_path: str

    @field_validator("max_lora_rank")
    @classmethod
    def _rank(cls, value: int) -> int:
        if value not in ALLOWED_MAX_LORA_RANKS:
            raise ValueError(f"max_lora_rank must be one of {ALLOWED_MAX_LORA_RANKS}")
        return value

    @field_validator("runner_adapters_dir", "vllm_adapters_dir", "adapters_yaml_path")
    @classmethod
    def _paths(cls, value: str) -> str:
        return _absolute(value) or value


class ServerProfileCreate(ServerProfileBase):
    """``POST /v1/server-profiles`` body."""


class ServerProfilePatch(RequestSchema):
    """``PATCH /v1/server-profiles/{id}`` body; every field optional."""

    name: str | None = Field(None, max_length=64)
    engine_version: str | None = None
    base_model: str | None = None
    base_revision: str | None = None
    max_lora_rank: int | None = None
    max_loras: int | None = Field(None, ge=1)
    supported_target_modules: list[str] | None = None
    max_adapter_bytes: int | None = Field(None, ge=1)
    controller_url: str | None = None
    runner_adapters_dir: str | None = None
    vllm_adapters_dir: str | None = None
    adapters_yaml_path: str | None = None

    @field_validator("max_lora_rank")
    @classmethod
    def _rank(cls, value: int | None) -> int | None:
        if value is not None and value not in ALLOWED_MAX_LORA_RANKS:
            raise ValueError(f"max_lora_rank must be one of {ALLOWED_MAX_LORA_RANKS}")
        return value

    @field_validator("runner_adapters_dir", "vllm_adapters_dir", "adapters_yaml_path")
    @classmethod
    def _paths(cls, value: str | None) -> str | None:
        return _absolute(value)


class ServerProfileOut(Schema):
    """A server profile as returned to its owner."""

    id: uuid.UUID
    name: str
    engine: str
    engine_version: str | None = None
    base_model: str
    base_revision: str | None = None
    max_lora_rank: int
    max_loras: int
    supported_target_modules: list[str]
    max_adapter_bytes: int | None = None
    controller_url: str
    runner_adapters_dir: str
    vllm_adapters_dir: str
    adapters_yaml_path: str
    runner_last_seen_at: datetime | None = None
    created_at: datetime
    updated_at: datetime
