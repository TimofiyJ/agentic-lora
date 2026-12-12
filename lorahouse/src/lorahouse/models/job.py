"""Generic background jobs and upload sessions (spec §5.8)."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Text,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from lorahouse.models.base import Base, TimestampMixin, str_enum, uuid_pk
from lorahouse.models.enums import JobStatus, UploadStatus

DEFAULT_MAX_ATTEMPTS = 3


class Job(TimestampMixin, Base):
    """A unit of work for the worker, claimed with ``FOR UPDATE SKIP LOCKED``.

    ``kind`` is free text so later phases can add handlers without a migration;
    known kinds live in ``lorahouse.models.enums.JobKind``.
    """

    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_status_run_after", "status", "run_after"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    kind: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default=text("'{}'::jsonb"))
    status: Mapped[JobStatus] = mapped_column(
        str_enum(JobStatus, "status"), default=JobStatus.queued, server_default=JobStatus.queued.value
    )
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    max_attempts: Mapped[int] = mapped_column(
        Integer, default=DEFAULT_MAX_ATTEMPTS, server_default=str(DEFAULT_MAX_ATTEMPTS)
    )
    run_after: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    locked_by: Mapped[str | None] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class UploadSession(TimestampMixin, Base):
    """Staged upload of adapter files before validation and HF push."""

    __tablename__ = "upload_sessions"

    id: Mapped[uuid.UUID] = uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"), index=True)
    target_repo: Mapped[str] = mapped_column(Text)
    subfolder: Mapped[str | None] = mapped_column(Text)
    private: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    files: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list, server_default=text("'[]'::jsonb"))
    status: Mapped[UploadStatus] = mapped_column(
        str_enum(UploadStatus, "status"), default=UploadStatus.open, server_default=UploadStatus.open.value
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
