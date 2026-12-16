"""Pools, pool members and pull jobs (spec §5.7, §5.8)."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from lorahouse.models.base import Base, CreatedMixin, TimestampMixin, str_enum, uuid_pk
from lorahouse.models.enums import PoolStatus, PullAction, PullJobStatus, Visibility

POOL_NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{1,62}$"
ALIAS_PATTERN = r"^[a-z][a-z0-9_]{0,47}$"


class Pool(TimestampMixin, Base):
    """A named set of pinned adapter versions sharing one base model."""

    __tablename__ = "pools"
    __table_args__ = (
        UniqueConstraint("namespace", "name"),
        CheckConstraint(f"name ~ '{POOL_NAME_PATTERN}'", name="name_format"),
        Index("ix_pools_base_model_status", "base_model", "status"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    namespace: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"), index=True)
    description: Mapped[str] = mapped_column(String(1000))
    base_model: Mapped[str] = mapped_column(Text)
    visibility: Mapped[Visibility] = mapped_column(
        str_enum(Visibility, "visibility"), default=Visibility.public, server_default=Visibility.public.value
    )
    status: Mapped[PoolStatus] = mapped_column(
        str_enum(PoolStatus, "status"), default=PoolStatus.active, server_default=PoolStatus.active.value
    )
    revision: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    has_unlisted_members: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())

    members: Mapped[list["PoolMember"]] = relationship(
        back_populates="pool", cascade="all, delete-orphan", order_by="PoolMember.preload_priority"
    )

    @property
    def ref(self) -> str:
        """``namespace/name`` reference."""
        return f"{self.namespace}/{self.name}"


class PoolMember(CreatedMixin, Base):
    """One pinned adapter version inside a pool, under a controller alias."""

    __tablename__ = "pool_members"
    __table_args__ = (CheckConstraint(f"alias ~ '{ALIAS_PATTERN}'", name="alias_format"),)

    pool_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pools.id", ondelete="CASCADE"), primary_key=True)
    alias: Mapped[str] = mapped_column(Text, primary_key=True)
    adapter_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("adapter_versions.id"), index=True)
    preload_priority: Mapped[int] = mapped_column(Integer)
    notes: Mapped[str | None] = mapped_column(String(200))

    pool: Mapped[Pool] = relationship(back_populates="members")


class PullJob(TimestampMixin, Base):
    """A request to load or unload a pool on a server profile, executed by a runner.

    ``events`` is a single JSONB array (appended with ``||``) rather than ``jsonb[]``.
    """

    __tablename__ = "pull_jobs"
    __table_args__ = (
        Index("ix_pull_jobs_profile_status", "server_profile_id", "status", "created_at"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    pool_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pools.id"), index=True)
    pool_revision: Mapped[int] = mapped_column(Integer)
    server_profile_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("server_profiles.id"))
    action: Mapped[PullAction] = mapped_column(str_enum(PullAction, "action"))
    options: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default=text("'{}'::jsonb"))
    status: Mapped[PullJobStatus] = mapped_column(
        str_enum(PullJobStatus, "status"), default=PullJobStatus.queued, server_default=PullJobStatus.queued.value
    )
    requested_by_user: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"))
    requested_by_key: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("api_keys.id"))
    claimed_by_key: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("api_keys.id"))
    events: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list, server_default=text("'[]'::jsonb"))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
