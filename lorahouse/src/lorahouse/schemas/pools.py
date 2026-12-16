"""Schemas for pools, manifests, pull jobs and the runner protocol (spec §7.5, §7.6, §10)."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from lorahouse.schemas.adapters import CardSummaryOut
from lorahouse.schemas.common import (
    ALIAS_PATTERN,
    NAME_PATTERN,
    Notice,
    RequestSchema,
    Schema,
)
from lorahouse.schemas.compat import CompatSummary

MemberState = Literal["loaded", "already_loaded", "registered_lazy", "failed", "removed", "skipped"]
PullStatus = Literal["queued", "claimed", "running", "succeeded", "partial", "failed", "expired"]


class PoolMemberIn(RequestSchema):
    """A member to add. ``adapter`` is a ref; ``@latest`` resolves at add time."""

    adapter: str = Field(examples=["curated/qwen25-sql@1"])
    alias: str = Field(pattern=ALIAS_PATTERN)
    preload_priority: int | None = None
    notes: str | None = Field(None, max_length=200)


class PoolCreate(RequestSchema):
    """``POST /v1/pools`` body."""

    name: str = Field(pattern=NAME_PATTERN)
    description: str = Field("", max_length=1000)
    base_model: str
    visibility: Literal["public", "private"] = "public"
    members: list[PoolMemberIn] = Field(default_factory=list, max_length=64)
    namespace: str | None = Field(None, pattern=NAME_PATTERN, description="Curators only; defaults to the caller")


class PoolPatch(RequestSchema):
    """``PATCH /v1/pools/{ns}/{name}`` body."""

    add: list[PoolMemberIn] = Field(default_factory=list)
    remove: list[str] = Field(default_factory=list)
    set_priority: dict[str, int] = Field(default_factory=dict)
    description: str | None = Field(None, max_length=1000)
    visibility: Literal["public", "private"] | None = None
    status: Literal["active", "archived"] | None = None


class PoolListQuery(Schema):
    """Query parameters of ``GET /v1/pools``."""

    base_model: str | None = None
    owner: str | None = None
    q: str | None = Field(None, max_length=200)


class PoolListItem(Schema):
    """One pool in a listing."""

    ref: str = Field(examples=["curated/am-qwen25-core"])
    base_model: str
    members: int
    revision: int
    has_unlisted_members: bool
    visibility: str = "public"
    status: str = "active"


class PoolListResponse(Schema):
    """``GET /v1/pools`` response."""

    items: list[PoolListItem]


class PoolMemberOut(Schema):
    """A member as shown in a pool."""

    alias: str
    ref: str
    adapter_status: str
    rank: int | None = None
    license: str | None = None
    preload_priority: int
    notes: str | None = None
    card: CardSummaryOut | None = None
    compat: CompatSummary | None = None


class PoolOut(Schema):
    """``GET /v1/pools/{ns}/{name}`` response."""

    ref: str
    namespace: str
    name: str
    owner: str
    description: str
    base_model: str
    visibility: str
    status: str
    revision: int
    has_unlisted_members: bool
    members: list[PoolMemberOut]
    warnings: list[Notice] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class HFLocation(Schema):
    """Pinned HF location of a member."""

    repo_id: str
    revision: str
    subfolder: str | None = None


class ControllerEntry(Schema):
    """One ``adapters.yaml`` entry; matches the controller's ``AdapterMeta`` (spec §10.3)."""

    path: str
    description: str = Field(max_length=600)
    rank: int
    base_model: str
    tags: list[str] = Field(default_factory=list)
    system_prompt: str = ""
    hf_repo: str | None = None
    revision: str | None = None
    subfolder: str | None = None
    prompt_template: str = ""
    sha256: str | None = None


class ManifestMember(Schema):
    """One member of a pool manifest (spec §10.1)."""

    alias: str
    ref: str
    hf: HFLocation
    sha256: dict[str, str]
    rank: int
    license: str
    preload_priority: int
    controller_entry: ControllerEntry | None = None
    unlisted: bool = False


class Manifest(Schema):
    """Pool manifest; rendered as YAML by the manifest endpoint."""

    api_version: Literal["lorahouse/v1"] = Field("lorahouse/v1", serialization_alias="apiVersion")
    kind: Literal["Pool"] = "Pool"
    ref: str
    revision: int
    generated_at: datetime
    base_model: str
    max_rank: int
    members: list[ManifestMember]


class PullRequest(RequestSchema):
    """``POST /v1/pools/{ns}/{name}/pull`` body."""

    profile_id: uuid.UUID
    action: Literal["load", "unload"] = "load"
    preload: Literal["auto", "none"] | list[str] = "auto"
    evict_non_pool: bool = False
    on_alias_conflict: Literal["fail", "prefix"] = "fail"
    wait_seconds: int = Field(120, ge=0, le=300)
    require_runner: bool = False


class PullMemberResult(Schema):
    """Per-member pull outcome."""

    alias: str
    ref: str
    state: MemberState
    name: str | None = None
    path: str | None = None
    download_ms: int | None = None
    load_ms: int | None = None
    note: str | None = None
    error_code: str | None = None


class PullJobOut(Schema):
    """Pull job / pull response (spec §7.5)."""

    job_id: uuid.UUID
    status: PullStatus
    pool_revision: int
    max_loras: int | None = None
    members: list[PullMemberResult] = Field(default_factory=list)
    warnings: list[Notice] = Field(default_factory=list)
    error_code: str | None = None
    created_at: datetime | None = None
    finished_at: datetime | None = None
    action: Literal["load", "unload"] | None = None
    pool: str | None = None
    profile_id: uuid.UUID | None = None
    events: list[dict[str, Any]] = Field(default_factory=list)


class RunnerJob(Schema):
    """Job handed to a runner by ``GET /v1/runner/jobs/next``."""

    job_id: uuid.UUID
    action: Literal["load", "unload"]
    options: dict[str, Any]
    manifest: Manifest


class RunnerEvent(RequestSchema):
    """Progress event posted by the runner."""

    step: str = Field(examples=["download"])
    alias: str | None = None
    status: Literal["ok", "error", "skipped", "started"] = "ok"
    ms: int | None = None
    message: str | None = Field(None, max_length=1000)


class ControllerHealth(Schema):
    """Controller state reported at job completion."""

    max_loras: int
    loaded_adapters: int
    max_lora_rank: int | None = None


class RunnerComplete(RequestSchema):
    """Completion report posted by the runner."""

    status: Literal["succeeded", "partial", "failed"]
    members: list[PullMemberResult] = Field(default_factory=list)
    controller_health: ControllerHealth | None = None
    warnings: list[Notice] = Field(default_factory=list)
    error_code: str | None = None
