"""String enums shared by models, schemas and services."""

from enum import StrEnum


class Role(StrEnum):
    """User role."""

    user = "user"
    curator = "curator"
    admin = "admin"


class Scope(StrEnum):
    """API key scope (spec §12.2)."""

    read = "read"
    pull = "pull"
    write = "write"
    delete = "delete"


class AdapterStatus(StrEnum):
    """Listing status of an adapter."""

    pending_review = "pending_review"
    listed = "listed"
    unlisted = "unlisted"
    rejected = "rejected"


class VersionStatus(StrEnum):
    """Validation status of an adapter version."""

    validating = "validating"
    valid = "valid"
    invalid = "invalid"


class IngestSource(StrEnum):
    """How a version entered LoRA House."""

    register = "register"
    upload = "upload"


class TrainingMethod(StrEnum):
    """Declared training method."""

    sft = "sft"
    dpo = "dpo"
    grpo = "grpo"
    other = "other"


class InvocationMode(StrEnum):
    """How the adapter expects to be prompted."""

    chat = "chat"
    completion = "completion"


class Dtype(StrEnum):
    """Supported safetensors dtypes."""

    F16 = "F16"
    BF16 = "BF16"
    F32 = "F32"


class EvalSource(StrEnum):
    """Provenance of an eval result."""

    self_reported = "self_reported"


class Engine(StrEnum):
    """Serving engine of a server profile."""

    vllm = "vllm"


class Visibility(StrEnum):
    """Pool visibility."""

    public = "public"
    private = "private"


class PoolStatus(StrEnum):
    """Pool lifecycle status."""

    active = "active"
    archived = "archived"


class PullAction(StrEnum):
    """Pull job action."""

    load = "load"
    unload = "unload"


class PullJobStatus(StrEnum):
    """Pull job status."""

    queued = "queued"
    claimed = "claimed"
    running = "running"
    succeeded = "succeeded"
    partial = "partial"
    failed = "failed"
    expired = "expired"


class JobKind(StrEnum):
    """Known background job kinds; the column itself is free text."""

    ingest_register = "ingest_register"
    ingest_upload = "ingest_upload"
    embed = "embed"
    seed_import = "seed_import"


class JobStatus(StrEnum):
    """Background job status."""

    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class UploadStatus(StrEnum):
    """Upload session status."""

    open = "open"
    completing = "completing"
    completed = "completed"
    aborted = "aborted"
    expired = "expired"


class ActorType(StrEnum):
    """Who performed an audited action."""

    human = "human"
    agent = "agent"
    runner = "runner"
    system = "system"


class AuditOutcome(StrEnum):
    """Outcome of an audited action."""

    ok = "ok"
    denied = "denied"
    error = "error"
