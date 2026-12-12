"""Users and API keys (spec §5.1, §5.2)."""

import uuid
from datetime import datetime

from sqlalchemy import (
    CHAR,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    LargeBinary,
    SmallInteger,
    String,
    Text,
    false,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from lorahouse.models.base import Base, CreatedMixin, TimestampMixin, str_enum, uuid_pk
from lorahouse.models.enums import Role


class User(TimestampMixin, Base):
    """A Hugging Face user who logged in through OAuth."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = uuid_pk()
    hf_user_id: Mapped[str] = mapped_column(Text, unique=True)
    hf_username: Mapped[str] = mapped_column(Text, unique=True)
    display_name: Mapped[str | None] = mapped_column(Text)
    avatar_url: Mapped[str | None] = mapped_column(Text)
    email: Mapped[str | None] = mapped_column(Text)
    role: Mapped[Role] = mapped_column(str_enum(Role, "role"), default=Role.user, server_default=Role.user.value)
    trusted_publisher: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    hf_orgs: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list, server_default="{}")
    hf_token_enc: Mapped[bytes | None] = mapped_column(LargeBinary)
    hf_refresh_token_enc: Mapped[bytes | None] = mapped_column(LargeBinary)
    hf_token_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    hf_token_scopes: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    enc_key_id: Mapped[int | None] = mapped_column(SmallInteger)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    disabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    api_keys: Mapped[list["ApiKey"]] = relationship(back_populates="user")

    @property
    def hf_write_access(self) -> bool:
        """Whether a write-scoped HF token is stored."""
        return self.hf_token_enc is not None and "write-repos" in (self.hf_token_scopes or [])


class ApiKey(CreatedMixin, Base):
    """A scoped API key; the secret is stored only as a peppered HMAC."""

    __tablename__ = "api_keys"
    __table_args__ = (
        CheckConstraint("scopes <@ ARRAY['read','pull','write','delete']::text[]", name="scopes_known"),
        CheckConstraint("cardinality(scopes) > 0", name="scopes_nonempty"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(64))
    prefix: Mapped[str] = mapped_column(CHAR(8), unique=True)
    key_hash: Mapped[bytes] = mapped_column(LargeBinary)
    scopes: Mapped[list[str]] = mapped_column(ARRAY(Text))
    profile_ids: Mapped[list[uuid.UUID] | None] = mapped_column(ARRAY(UUID(as_uuid=True)))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    user: Mapped[User] = relationship(back_populates="api_keys")
