"""Adapters, adapter versions and eval results (spec §5.3–§5.5)."""

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CHAR,
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    false,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from lorahouse.models.base import Base, CreatedMixin, TimestampMixin, str_enum, uuid_pk
from lorahouse.models.enums import (
    AdapterStatus,
    Dtype,
    EvalSource,
    IngestSource,
    InvocationMode,
    TrainingMethod,
    VersionStatus,
)

EMBEDDING_DIM = 384
NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{1,62}$"
HF_REPO_PATTERN = r"^[\w.-]+/[\w.-]+$"

SEARCH_TSV_EXPR = (
    "setweight(to_tsvector('english'::regconfig, coalesce(name, '')), 'A') || "
    "setweight(to_tsvector('english'::regconfig, coalesce(card_capability_summary, '')), 'B') || "
    "setweight(to_tsvector('english'::regconfig, coalesce(description, '')), 'C') || "
    "setweight(to_tsvector('english'::regconfig, lh_immutable_array_to_string(tags, ' ')), 'C')"
)


class Adapter(TimestampMixin, Base):
    """Mutable listing and capability card of one adapter."""

    __tablename__ = "adapters"
    __table_args__ = (
        UniqueConstraint("namespace", "name"),
        CheckConstraint(f"name ~ '{NAME_PATTERN}'", name="name_format"),
        CheckConstraint("cardinality(domains) BETWEEN 1 AND 3", name="domains_count"),
        CheckConstraint("cardinality(tags) <= 10", name="tags_count"),
        Index(
            "ix_adapters_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_adapters_search_tsv", "search_tsv", postgresql_using="gin"),
        Index("ix_adapters_tags", "tags", postgresql_using="gin"),
        Index("ix_adapters_domains", "domains", postgresql_using="gin"),
        Index("ix_adapters_status_base_model_task", "status", "base_model", "task"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    namespace: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"), index=True)
    status: Mapped[AdapterStatus] = mapped_column(
        str_enum(AdapterStatus, "status"),
        default=AdapterStatus.pending_review,
        server_default=AdapterStatus.pending_review.value,
    )
    description: Mapped[str] = mapped_column(Text)
    base_model: Mapped[str] = mapped_column(Text)
    task: Mapped[str] = mapped_column(Text)
    domains: Mapped[list[str]] = mapped_column(ARRAY(Text))
    tags: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")
    languages: Mapped[list[str]] = mapped_column(ARRAY(Text), default=lambda: ["en"], server_default="{en}")
    license: Mapped[str] = mapped_column(Text)
    license_commercial: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    license_derivatives: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    license_attribution: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    upstream_author: Mapped[str | None] = mapped_column(Text)
    paper_url: Mapped[str | None] = mapped_column(Text)
    training_datasets: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")
    training_method: Mapped[TrainingMethod | None] = mapped_column(str_enum(TrainingMethod, "training_method"))

    card_capability_summary: Mapped[str] = mapped_column(Text)
    card_use_when: Mapped[list[str]] = mapped_column(ARRAY(Text))
    card_avoid_when: Mapped[list[str]] = mapped_column(ARRAY(Text))
    card_example_inputs: Mapped[list[str]] = mapped_column(ARRAY(Text))
    card_output_format: Mapped[str] = mapped_column(Text)
    card_invocation_mode: Mapped[InvocationMode] = mapped_column(
        str_enum(InvocationMode, "card_invocation_mode"),
        default=InvocationMode.chat,
        server_default=InvocationMode.chat.value,
    )
    card_prompt_template: Mapped[str | None] = mapped_column(Text)
    card_system_prompt: Mapped[str | None] = mapped_column(Text)
    card_revision: Mapped[int] = mapped_column(Integer, default=1, server_default="1")

    embedding: Mapped[Any | None] = mapped_column(Vector(EMBEDDING_DIM))
    search_tsv: Mapped[Any] = mapped_column(TSVECTOR, Computed(SEARCH_TSV_EXPR, persisted=True))
    injection_flags: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    latest_version_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("adapter_versions.id", use_alter=True, ondelete="SET NULL")
    )
    unlisted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    unlisted_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"))
    unlist_reason: Mapped[str | None] = mapped_column(String(500))
    pre_unlist_status: Mapped[str | None] = mapped_column(Text)
    reviewed_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    review_note: Mapped[str | None] = mapped_column(String(500))

    versions: Mapped[list["AdapterVersion"]] = relationship(
        back_populates="adapter", foreign_keys="AdapterVersion.adapter_id", order_by="AdapterVersion.version"
    )
    latest_version: Mapped["AdapterVersion | None"] = relationship(foreign_keys=[latest_version_id], post_update=True)

    @property
    def ref(self) -> str:
        """``namespace/name`` reference."""
        return f"{self.namespace}/{self.name}"


class AdapterVersion(CreatedMixin, Base):
    """Immutable (once valid) pinned artifact of an adapter.

    Auto-parsed fields are nullable while ``status='validating'``; a CHECK
    enforces them once the version is ``valid``.
    """

    __tablename__ = "adapter_versions"
    __table_args__ = (
        UniqueConstraint("adapter_id", "version"),
        CheckConstraint(f"hf_repo_id ~ '{HF_REPO_PATTERN}'", name="hf_repo_id_format"),
        CheckConstraint(
            "hf_subfolder IS NULL OR (left(hf_subfolder, 1) <> '/' AND position('..' in hf_subfolder) = 0)",
            name="hf_subfolder_safe",
        ),
        CheckConstraint("hf_revision IS NULL OR hf_revision ~ '^[0-9a-f]{40}$'", name="hf_revision_sha"),
        CheckConstraint(
            "status <> 'valid' OR (hf_revision IS NOT NULL AND peft_type IS NOT NULL AND r IS NOT NULL "
            "AND lora_alpha IS NOT NULL AND target_modules IS NOT NULL AND base_model_name_or_path IS NOT NULL "
            "AND safetensors_sha256 IS NOT NULL AND size_bytes IS NOT NULL AND tensor_count IS NOT NULL "
            "AND dtype IS NOT NULL AND config_json IS NOT NULL)",
            name="valid_complete",
        ),
        Index(
            "uq_adapter_versions_artifact",
            "hf_repo_id",
            "hf_revision",
            text("coalesce(hf_subfolder, '')"),
            unique=True,
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    adapter_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("adapters.id"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    status: Mapped[VersionStatus] = mapped_column(
        str_enum(VersionStatus, "status"), default=VersionStatus.validating, server_default=VersionStatus.validating.value
    )
    ingest_source: Mapped[IngestSource] = mapped_column(str_enum(IngestSource, "ingest_source"))
    hf_repo_id: Mapped[str] = mapped_column(Text)
    requested_revision: Mapped[str | None] = mapped_column(Text)
    hf_revision: Mapped[str | None] = mapped_column(CHAR(40))
    hf_subfolder: Mapped[str | None] = mapped_column(String(200))
    peft_type: Mapped[str | None] = mapped_column(Text)
    r: Mapped[int | None] = mapped_column(Integer)
    lora_alpha: Mapped[float | None] = mapped_column(Numeric)
    target_modules: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    task_type: Mapped[str | None] = mapped_column(Text)
    base_model_name_or_path: Mapped[str | None] = mapped_column(Text)
    base_revision: Mapped[str | None] = mapped_column(Text)
    use_dora: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    use_rslora: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    bias: Mapped[str | None] = mapped_column(Text)
    modules_to_save: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    rank_pattern_present: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    alpha_pattern_present: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    safetensors_sha256: Mapped[str | None] = mapped_column(CHAR(64))
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    tensor_count: Mapped[int | None] = mapped_column(Integer)
    dtype: Mapped[Dtype | None] = mapped_column(str_enum(Dtype, "dtype"))
    has_non_lora_tensors: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    config_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    validation_report: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, default=list, server_default=text("'[]'::jsonb")
    )
    release_notes: Mapped[str | None] = mapped_column(String(1000))
    created_by: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"))

    adapter: Mapped[Adapter] = relationship(back_populates="versions", foreign_keys=[adapter_id])
    evals: Mapped[list["EvalResult"]] = relationship(back_populates="adapter_version")


class EvalResult(CreatedMixin, Base):
    """A self-reported evaluation score for one version."""

    __tablename__ = "eval_results"
    __table_args__ = (
        CheckConstraint("value_min < value_max", name="range_order"),
        CheckConstraint("value BETWEEN value_min AND value_max", name="value_in_range"),
        Index(
            "uq_eval_results_primary",
            "adapter_version_id",
            unique=True,
            postgresql_where=text("is_primary"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    adapter_version_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("adapter_versions.id", ondelete="CASCADE"), index=True
    )
    task: Mapped[str] = mapped_column(String(64))
    dataset: Mapped[str] = mapped_column(String(128))
    dataset_split: Mapped[str | None] = mapped_column(String(32))
    metric: Mapped[str] = mapped_column(String(64))
    value: Mapped[float] = mapped_column(Double)
    higher_is_better: Mapped[bool] = mapped_column(Boolean)
    value_min: Mapped[float] = mapped_column(Double, default=0.0, server_default="0")
    value_max: Mapped[float] = mapped_column(Double, default=1.0, server_default="1")
    base_value: Mapped[float | None] = mapped_column(Double)
    n_samples: Mapped[int | None] = mapped_column(Integer)
    harness: Mapped[str | None] = mapped_column(String(64))
    evidence_url: Mapped[str | None] = mapped_column(Text)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    source: Mapped[EvalSource] = mapped_column(
        str_enum(EvalSource, "source"), default=EvalSource.self_reported, server_default=EvalSource.self_reported.value
    )
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"))

    adapter_version: Mapped[AdapterVersion] = relationship(back_populates="evals")
