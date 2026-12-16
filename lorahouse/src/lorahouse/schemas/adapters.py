"""Schemas for adapters, versions, evals and uploads (spec §7.2, §7.3)."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from lorahouse.schemas.common import (
    HF_REPO_PATTERN,
    NAME_PATTERN,
    UNTRUSTED,
    RequestSchema,
    Schema,
    ValidationIssue,
)
from lorahouse.schemas.compat import CompatSummary

SortOrder = Literal["relevance", "eval", "newest", "name"]


class CardIn(RequestSchema):
    """Capability card as submitted. Lengths are re-checked after sanitisation (spec §6.4)."""

    capability_summary: str = Field(min_length=20, max_length=200)
    use_when: list[str] = Field(min_length=1, max_length=5)
    avoid_when: list[str] = Field(min_length=1, max_length=5)
    example_inputs: list[str] = Field(min_length=2, max_length=5)
    output_format: str = Field(max_length=200)
    invocation_mode: Literal["chat", "completion"] = "chat"
    prompt_template: str | None = Field(None, max_length=2000)
    system_prompt: str | None = Field(None, max_length=2000)


class CardSummaryOut(Schema):
    """Card subset shown in search results; user-authored, hence ``trust``."""

    capability_summary: str
    use_when: list[str]
    avoid_when: list[str]
    output_format: str
    trust: Literal["untrusted_user_content"] = UNTRUSTED


class CardFullOut(CardSummaryOut):
    """Full card shown on the adapter page."""

    example_inputs: list[str]
    invocation_mode: Literal["chat", "completion"] = "chat"
    prompt_template: str | None = None
    system_prompt: str | None = None


class EvalSummary(Schema):
    """Primary eval chip."""

    metric: str
    dataset: str
    value: float
    delta_vs_base: float | None = None
    source: Literal["self_reported"] = "self_reported"


class ScoreBreakdown(Schema):
    """Search score components (spec §11)."""

    total: float
    similarity: float | None = None
    lexical: float | None = None
    eval: float | None = None
    cosine: float | None = Field(None, description="Raw cosine similarity before min-max rescaling")


class AdapterSearchQuery(Schema):
    """Query parameters of ``GET /v1/adapters``."""

    q: str | None = Field(None, max_length=500)
    base_model: str | None = None
    task: str | None = None
    domain: list[str] = Field(default_factory=list)
    tag: list[str] = Field(default_factory=list)
    license: list[str] = Field(default_factory=list)
    commercial: bool | None = None
    rank_min: int | None = Field(None, ge=1)
    rank_max: int | None = Field(None, ge=1)
    profile: uuid.UUID | None = None
    sort: SortOrder = "relevance"
    limit: int = Field(20, ge=1, le=50)
    cursor: str | None = None


class AdapterSearchItem(Schema):
    """One search hit."""

    ref: str = Field(examples=["curated/qwen25-sql@1"])
    status: str
    base_model: str
    task: str
    domains: list[str]
    tags: list[str]
    license: str
    rank: int | None = None
    card: CardSummaryOut
    eval: EvalSummary | None = None
    compat: CompatSummary | None = None
    score: ScoreBreakdown | None = None


class AdapterSearchResponse(Schema):
    """``GET /v1/adapters`` response."""

    items: list[AdapterSearchItem]
    next_cursor: str | None = None


class VersionSummary(Schema):
    """Version row in the adapter detail."""

    version: int
    hf_revision: str | None = None
    created_at: datetime
    status: str


class Provenance(Schema):
    """Provenance fields."""

    upstream_author: str | None = None
    paper_url: str | None = None
    training_datasets: list[str] = Field(default_factory=list)
    training_method: str | None = None


class LicenseFlags(Schema):
    """Derived license flags."""

    commercial: bool
    derivatives: bool
    attribution: bool


class AdapterDetail(Schema):
    """``GET /v1/adapters/{ns}/{name}`` response."""

    ref: str
    namespace: str
    name: str
    owner: str
    status: str
    base_model: str
    task: str
    domains: list[str]
    tags: list[str]
    languages: list[str]
    license: str
    license_flags: LicenseFlags
    rank: int | None = None
    description: str
    card: CardFullOut
    card_revision: int
    provenance: Provenance
    eval: EvalSummary | None = None
    versions: list[VersionSummary]
    unlist_reason: str | None = Field(None, description="Only visible to owners and curators")
    trust: Literal["untrusted_user_content"] = UNTRUSTED
    created_at: datetime
    updated_at: datetime


class AdapterMetadata(RequestSchema):
    """Listing metadata shared by register and upload-complete."""

    namespace: str | None = Field(None, description="Defaults to the caller's hf_username; curators may use 'curated'")
    name: str = Field(pattern=NAME_PATTERN)
    base_model: str
    task: str
    domains: list[str] = Field(min_length=1, max_length=3)
    tags: list[str] = Field(default_factory=list, max_length=10)
    languages: list[str] = Field(default_factory=lambda: ["en"])
    license: str
    upstream_author: str | None = None
    paper_url: str | None = None
    training_datasets: list[str] = Field(default_factory=list, max_length=10)
    training_method: Literal["sft", "dpo", "grpo", "other"] | None = None
    description: str = Field(min_length=50, max_length=2000)
    card: CardIn
    release_notes: str | None = Field(None, max_length=1000)


class AdapterRegister(AdapterMetadata):
    """``POST /v1/adapters`` body."""

    hf_repo_id: str = Field(pattern=HF_REPO_PATTERN)
    revision: str = "main"
    subfolder: str | None = Field(None, max_length=200)


class RegisterAccepted(Schema):
    """202 response of register and upload-complete."""

    ref: str = Field(examples=["curated/qwen25-sql@1"])
    version_status: str = "validating"
    job_id: uuid.UUID


class AdapterPatch(RequestSchema):
    """``PATCH /v1/adapters/{ns}/{name}``; ``base_model``/``task`` are accepted only to answer 422 ``immutable_field``."""

    description: str | None = Field(None, min_length=50, max_length=2000)
    tags: list[str] | None = Field(None, max_length=10)
    domains: list[str] | None = Field(None, min_length=1, max_length=3)
    languages: list[str] | None = None
    license: str | None = None
    card: CardIn | None = None
    upstream_author: str | None = None
    paper_url: str | None = None
    training_datasets: list[str] | None = Field(None, max_length=10)
    training_method: Literal["sft", "dpo", "grpo", "other"] | None = None
    base_model: str | None = None
    task: str | None = None


class UnlistRequest(RequestSchema):
    """Optional body of ``DELETE /v1/adapters/{ns}/{name}``."""

    reason: str | None = Field(None, max_length=500)


class UnlistResponse(Schema):
    """Unlist result."""

    ref: str
    status: Literal["unlisted"] = "unlisted"
    affected_pools: int


class DownloadFile(Schema):
    """One file in the download block."""

    path: str
    sha256: str | None = None
    size: int | None = None


class DownloadBlock(Schema):
    """How to fetch a pinned version by hand."""

    hf_repo_id: str
    revision: str
    subfolder: str | None = None
    files: list[DownloadFile]
    snippet: str


class EvalIn(RequestSchema):
    """``POST …/versions/{v}/evals`` body."""

    task: str = Field(max_length=64)
    dataset: str = Field(max_length=128)
    dataset_split: str | None = Field(None, max_length=32)
    metric: str = Field(max_length=64)
    value: float
    higher_is_better: bool
    value_min: float = 0.0
    value_max: float = 1.0
    base_value: float | None = None
    n_samples: int | None = Field(None, ge=1)
    harness: str | None = Field(None, max_length=64)
    evidence_url: str | None = None
    is_primary: bool = False


class EvalOut(Schema):
    """A stored eval."""

    id: uuid.UUID
    task: str
    dataset: str
    dataset_split: str | None = None
    metric: str
    value: float
    higher_is_better: bool
    value_min: float
    value_max: float
    base_value: float | None = None
    delta_vs_base: float | None = None
    n_samples: int | None = None
    harness: str | None = None
    evidence_url: str | None = None
    is_primary: bool
    source: str = "self_reported"


class EvalCreated(Schema):
    """201 response of eval creation."""

    id: uuid.UUID
    source: Literal["self_reported"] = "self_reported"
    delta_vs_base: float | None = None


class VersionDetail(Schema):
    """``GET /v1/adapters/{ns}/{name}/versions/{v}`` response (spec §5.4 fields)."""

    ref: str
    version: int
    status: str
    ingest_source: str
    hf_repo_id: str
    hf_revision: str | None = None
    hf_subfolder: str | None = None
    peft_type: str | None = None
    r: int | None = None
    lora_alpha: float | None = None
    target_modules: list[str] | None = None
    task_type: str | None = None
    base_model_name_or_path: str | None = None
    base_revision: str | None = None
    use_dora: bool = False
    use_rslora: bool = False
    bias: str | None = None
    modules_to_save: list[str] | None = None
    rank_pattern_present: bool = False
    alpha_pattern_present: bool = False
    safetensors_sha256: str | None = None
    size_bytes: int | None = None
    tensor_count: int | None = None
    dtype: str | None = None
    has_non_lora_tensors: bool = False
    config_json: dict[str, Any] | None = None
    validation_report: list[ValidationIssue] = Field(default_factory=list)
    release_notes: str | None = None
    created_at: datetime
    evals: list[EvalOut] = Field(default_factory=list)
    download: DownloadBlock | None = None


class UploadCreate(RequestSchema):
    """``POST /v1/uploads`` body."""

    hf_repo_id: str = Field(pattern=HF_REPO_PATTERN, examples=["tim/qwen25-sql-lora"])
    private: bool = False
    subfolder: str | None = Field(None, max_length=200)


class UploadCreated(Schema):
    """201 response of upload creation."""

    upload_id: uuid.UUID
    expires_at: datetime
    max_bytes: int


class UploadFileOut(Schema):
    """200 response of a file PUT."""

    filename: str
    size: int
    sha256: str


class UploadComplete(AdapterMetadata):
    """``POST /v1/uploads/{id}/complete`` body: register metadata minus the ``hf_*`` fields."""
