"""The authenticated caller of a request."""

import uuid
from dataclasses import dataclass, field
from typing import Literal

from lorahouse.models import ApiKey, User
from lorahouse.models.enums import ActorType, Role, Scope

ALL_SCOPES = frozenset(s.value for s in Scope)


@dataclass
class Principal:
    """A user acting through a browser session or an API key.

    Attributes:
        user: The acting user (a key acts as its user).
        via: ``session`` or ``api_key``.
        api_key: The key, when ``via == 'api_key'``.
        scopes: Effective scopes; sessions hold all of them.
        actor_type: Audit actor type; runner routes set ``runner``.
        key_prefix: Prefix of the presented key, for logs (a plain copy, safe after the session closes).
    """

    user: User
    via: Literal["session", "api_key"]
    api_key: ApiKey | None = None
    scopes: frozenset[str] = field(default_factory=lambda: ALL_SCOPES)
    actor_type: ActorType = ActorType.human
    key_prefix: str | None = None

    @classmethod
    def from_session(cls, user: User) -> "Principal":
        """Build a session principal holding every scope."""
        return cls(user=user, via="session", scopes=ALL_SCOPES, actor_type=ActorType.human)

    @classmethod
    def from_key(cls, key: ApiKey) -> "Principal":
        """Build a key principal limited to the key's scopes."""
        return cls(
            user=key.user, via="api_key", api_key=key, scopes=frozenset(key.scopes),
            actor_type=ActorType.agent, key_prefix=key.prefix,
        )

    @property
    def is_curator(self) -> bool:
        """Curators and admins."""
        return self.user.role in (Role.curator, Role.admin)

    @property
    def is_admin(self) -> bool:
        """Admins only."""
        return self.user.role == Role.admin

    def has_scopes(self, *scopes: str) -> bool:
        """Whether every given scope is held."""
        return set(scopes) <= self.scopes

    def can_manage(self, owner_id: uuid.UUID) -> bool:
        """Whether this principal may mutate a resource owned by ``owner_id``."""
        return self.user.id == owner_id or self.is_curator

    def allowed_profile(self, profile_id: uuid.UUID) -> bool:
        """Whether a key's ``profile_ids`` restriction allows this profile (sessions: always)."""
        if self.api_key is None or not self.api_key.profile_ids:
            return True
        return profile_id in self.api_key.profile_ids
