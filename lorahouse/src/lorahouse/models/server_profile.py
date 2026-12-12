"""Server profiles describing a vLLM + lora_controller deployment (spec §5.6)."""

import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from lorahouse.models.base import Base, TimestampMixin, str_enum, uuid_pk
from lorahouse.models.enums import Engine

ALLOWED_MAX_LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)


class ServerProfile(TimestampMixin, Base):
    """A private description of one serving setup, owned by a user."""

    __tablename__ = "server_profiles"
    __table_args__ = (
        CheckConstraint(
            f"max_lora_rank IN ({', '.join(str(r) for r in ALLOWED_MAX_LORA_RANKS)})", name="max_lora_rank_allowed"
        ),
        CheckConstraint("max_loras >= 1", name="max_loras_positive"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    engine: Mapped[Engine] = mapped_column(str_enum(Engine, "engine"), default=Engine.vllm, server_default=Engine.vllm.value)
    engine_version: Mapped[str | None] = mapped_column(Text)
    base_model: Mapped[str] = mapped_column(Text)
    base_revision: Mapped[str | None] = mapped_column(Text)
    max_lora_rank: Mapped[int] = mapped_column(Integer)
    max_loras: Mapped[int] = mapped_column(Integer)
    supported_target_modules: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")
    max_adapter_bytes: Mapped[int | None] = mapped_column(BigInteger)
    controller_url: Mapped[str] = mapped_column(Text)
    runner_adapters_dir: Mapped[str] = mapped_column(Text)
    vllm_adapters_dir: Mapped[str] = mapped_column(Text)
    adapters_yaml_path: Mapped[str] = mapped_column(Text)
    runner_last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
