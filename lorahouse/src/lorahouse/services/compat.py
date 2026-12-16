"""Compatibility engine, its SQL twin, ref resolution and server profile logic (spec §7.4, §11).

:func:`check` (Python) and :func:`sql_predicate` (SQL) must agree on ``fail``:
an adapter version passes the predicate exactly when :func:`check` does not fail.
"""

import re
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from sqlalchemy import ColumnElement, and_, false, func, literal, or_, select, true
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Session
from sqlalchemy.types import Text

from lorahouse.auth.principal import Principal
from lorahouse.config import Settings
from lorahouse.errors import APIError
from lorahouse.models import Adapter, AdapterVersion, PullJob, ServerProfile
from lorahouse.models.enums import AdapterStatus, PullJobStatus, VersionStatus
from lorahouse.schemas.common import NAMESPACE_FRAGMENT, Notice
from lorahouse.schemas.compat import (
    CompatResponse,
    CompatResult,
    InlineProfile,
    PoolLevelCompat,
    ServerProfileCreate,
    ServerProfilePatch,
)

Outcome = Literal["pass", "warn", "fail"]
_REF = re.compile(rf"^(?P<ns>{NAMESPACE_FRAGMENT})/(?P<name>[a-z0-9][a-z0-9-]*)(?:@(?P<v>[0-9]+|latest))?$")
ACTIVE_PULL_STATUSES = (PullJobStatus.queued, PullJobStatus.claimed, PullJobStatus.running)


@dataclass(frozen=True)
class ProfileSpec:
    """The compat-relevant part of a server profile (stored or inline)."""

    base_model: str
    max_lora_rank: int
    max_loras: int
    supported_target_modules: tuple[str, ...] = ()
    base_revision: str | None = None
    max_adapter_bytes: int | None = None
    id: uuid.UUID | None = None

    @classmethod
    def from_row(cls, row: ServerProfile) -> "ProfileSpec":
        """Build from a stored profile."""
        return cls(
            base_model=row.base_model,
            max_lora_rank=row.max_lora_rank,
            max_loras=row.max_loras,
            supported_target_modules=tuple(row.supported_target_modules or ()),
            base_revision=row.base_revision,
            max_adapter_bytes=row.max_adapter_bytes,
            id=row.id,
        )

    @classmethod
    def from_inline(cls, body: InlineProfile) -> "ProfileSpec":
        """Build from an inline ``POST /v1/compat`` profile."""
        return cls(
            base_model=body.base_model,
            max_lora_rank=body.max_lora_rank,
            max_loras=body.max_loras,
            supported_target_modules=tuple(body.supported_target_modules),
            base_revision=body.base_revision,
            max_adapter_bytes=body.max_adapter_bytes,
        )


@dataclass(frozen=True)
class Reason:
    """One compat finding."""

    code: str
    level: Literal["fail", "warn"]
    message: str


@dataclass
class Verdict:
    """Compat outcome for one adapter version."""

    ref: str
    result: Outcome
    reasons: list[Reason] = field(default_factory=list)

    def notices(self) -> list[Notice]:
        """Reasons as API notices."""
        return [Notice(code=r.code, message=r.message) for r in self.reasons]


@lru_cache(maxsize=8)
def _load_alias_file(path: str) -> dict[str, str]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: alias map must be a mapping")
    out: dict[str, str] = {}
    for key, value in data.items():
        if isinstance(value, list):
            for alias in value:
                out[str(alias).lower()] = str(key)
        else:
            out[str(key).lower()] = str(value)
    return out


def base_model_aliases(settings: Settings | None) -> dict[str, str]:
    """Return ``{alias_lowercase: canonical}`` from ``LH_BASE_MODEL_ALIASES``.

    The YAML may map ``alias: canonical`` or ``canonical: [alias, ...]``.

    Args:
        settings: Settings (None or no path gives an empty map).

    Returns:
        The alias map.
    """
    if settings is None or not settings.base_model_aliases:
        return {}
    return _load_alias_file(settings.base_model_aliases)


def canonical_base_model(name: str, aliases: dict[str, str]) -> str:
    """Canonical, lowercase form of a base model id."""
    return aliases.get(name.lower(), name).lower()


def equivalent_base_models(name: str, aliases: dict[str, str]) -> list[str]:
    """Every lowercase name that canonicalises like ``name`` (itself, its canonical, its aliases)."""
    canon = canonical_base_model(name, aliases)
    names = {canon, name.lower()}
    names.update(alias for alias, target in aliases.items() if target.lower() == canon)
    return sorted(names)


@dataclass(frozen=True)
class Subject:
    """The compat-relevant facts of one adapter version."""

    ref: str
    base_model: str
    version_status: str
    r: int | None
    target_modules: tuple[str, ...]
    target_modules_regex: bool
    use_dora: bool
    has_non_lora_tensors: bool
    modules_to_save: tuple[str, ...]
    bias: str | None
    base_revision: str | None
    size_bytes: int | None

    @property
    def passthrough(self) -> bool:
        """A rank-0 entry carries no LoRA weights (controller passthrough); it takes no LoRA slot."""
        return self.r == 0

    @classmethod
    def of(cls, adapter: Adapter, version: AdapterVersion) -> "Subject":
        """Build from an adapter and one of its versions."""
        raw_modules = (version.config_json or {}).get("target_modules")
        return cls(
            ref=f"{adapter.namespace}/{adapter.name}@{version.version}",
            base_model=adapter.base_model,
            version_status=str(version.status),
            r=version.r,
            target_modules=tuple(version.target_modules or ()),
            target_modules_regex=isinstance(raw_modules, str),
            use_dora=bool(version.use_dora),
            has_non_lora_tensors=bool(version.has_non_lora_tensors),
            modules_to_save=tuple(version.modules_to_save or ()),
            bias=version.bias,
            base_revision=version.base_revision,
            size_bytes=version.size_bytes,
        )


def check(subject: Subject, profile: ProfileSpec, aliases: dict[str, str] | None = None) -> Verdict:
    """Run every per-adapter check of spec §7.4 against a profile.

    Args:
        subject: The adapter version.
        profile: The target server.
        aliases: Base-model alias map.

    Returns:
        ``fail`` if any fail reason, else ``warn`` if any warning, else ``pass``.
    """
    aliases = aliases or {}
    reasons: list[Reason] = []

    def fail(code: str, message: str) -> None:
        reasons.append(Reason(code, "fail", message))

    def warn(code: str, message: str) -> None:
        reasons.append(Reason(code, "warn", message))

    if subject.version_status != VersionStatus.valid.value:
        fail("version_not_valid", f"version status is {subject.version_status}")
    if canonical_base_model(subject.base_model, aliases) != canonical_base_model(profile.base_model, aliases):
        fail("base_model_mismatch", f"{subject.base_model} != {profile.base_model}")
    if not subject.passthrough:
        if subject.r is not None and subject.r > profile.max_lora_rank:
            fail("rank_exceeds_max", f"r={subject.r} > max_lora_rank={profile.max_lora_rank}")
        if subject.use_dora:
            fail("dora_unsupported", "DoRA adapters cannot be served by vLLM")
        if subject.has_non_lora_tensors:
            fail("non_lora_tensors", "safetensors contains non-LoRA tensors (e.g. a dense lm_head)")
        if subject.modules_to_save:
            fail("modules_to_save_unsupported", f"modules_to_save={list(subject.modules_to_save)}")
        if profile.supported_target_modules and not subject.target_modules_regex:
            missing = sorted(set(subject.target_modules) - set(profile.supported_target_modules))
            if missing:
                fail("target_module_unsupported", f"unsupported target modules: {', '.join(missing)}")
        if not profile.supported_target_modules:
            warn("target_modules_unverifiable", "profile lists no supported target modules")
        elif subject.target_modules_regex:
            warn("target_modules_unverifiable", "target_modules is a regex and cannot be checked")
        if subject.bias not in (None, "none"):
            warn("lora_bias_requires_flag", f"bias={subject.bias} needs LoRA bias support in vLLM")
    if (
        profile.max_adapter_bytes is not None
        and subject.size_bytes is not None
        and subject.size_bytes > profile.max_adapter_bytes
    ):
        fail("too_large", f"{subject.size_bytes} bytes > max_adapter_bytes={profile.max_adapter_bytes}")
    if profile.base_revision and subject.base_revision and profile.base_revision != subject.base_revision:
        warn("base_revision_mismatch", f"adapter trained on revision {subject.base_revision}, server runs {profile.base_revision}")
    if any(r.level == "fail" for r in reasons):
        result: Outcome = "fail"
    elif reasons:
        result = "warn"
    else:
        result = "pass"
    return Verdict(subject.ref, result, reasons)


def sql_predicate(
    profile: ProfileSpec, aliases: dict[str, str] | None, adapter: Any = Adapter, version: Any = AdapterVersion
) -> ColumnElement[bool]:
    """SQL twin of :func:`check`: true exactly when the verdict is not ``fail``.

    Args:
        profile: The target server.
        aliases: Base-model alias map.
        adapter: Adapter entity or alias in the query.
        version: AdapterVersion entity or alias in the query.

    Returns:
        A boolean clause over ``adapter`` and ``version``.
    """
    aliases = aliases or {}
    lora_checks: list[ColumnElement[bool]] = [
        version.r <= profile.max_lora_rank,
        version.use_dora.is_(false()),
        version.has_non_lora_tensors.is_(false()),
        func.coalesce(func.cardinality(version.modules_to_save), 0) == 0,
    ]
    if profile.supported_target_modules:
        supported = literal(list(profile.supported_target_modules), ARRAY(Text))
        lora_checks.append(
            or_(
                func.jsonb_typeof(version.config_json["target_modules"]) == "string",
                version.target_modules.contained_by(supported),
            )
        )
    clauses: list[ColumnElement[bool]] = [
        version.status == VersionStatus.valid,
        func.lower(adapter.base_model).in_(equivalent_base_models(profile.base_model, aliases)),
        or_(version.r == 0, and_(*lora_checks)),
    ]
    if profile.max_adapter_bytes is not None:
        clauses.append(or_(version.size_bytes.is_(None), version.size_bytes <= profile.max_adapter_bytes))
    return and_(true(), *clauses)


def pool_level(subjects: Sequence[Subject], profile: ProfileSpec, aliases: dict[str, str] | None = None) -> PoolLevelCompat:
    """Pool-level summary: LoRA slot fit and base-model uniformity.

    Args:
        subjects: Resolved adapter versions.
        profile: The target server.
        aliases: Base-model alias map.

    Returns:
        The summary; ``reasons`` carries ``exceeds_max_loras`` as a warning.
    """
    aliases = aliases or {}
    count = sum(1 for s in subjects if not s.passthrough)
    fits = count <= profile.max_loras
    reasons = (
        []
        if fits
        else [
            Notice(
                code="exceeds_max_loras",
                message=f"{count} adapters > max_loras={profile.max_loras}; extra ones load lazily with LRU eviction",
            )
        ]
    )
    bases = {canonical_base_model(s.base_model, aliases) for s in subjects}
    return PoolLevelCompat(
        fits_max_loras=fits, count=count, max_loras=profile.max_loras, single_base_model=len(bases) <= 1, reasons=reasons
    )


def parse_ref(ref: str) -> tuple[str, str, int | None]:
    """Split ``ns/name[@N|@latest]``.

    Args:
        ref: The reference.

    Returns:
        ``(namespace, name, version)``; version None means latest.

    Raises:
        APIError: 400 ``invalid_ref``.
    """
    match = _REF.match(ref)
    if match is None:
        raise APIError(400, "invalid_ref", f"Invalid adapter reference {ref!r}", {"ref": ref})
    v = match.group("v")
    return match.group("ns"), match.group("name"), int(v) if v and v != "latest" else None


def can_view(adapter: Adapter, principal: Principal | None) -> bool:
    """Listed and unlisted adapters are public; pending or rejected ones only for owners and curators."""
    if adapter.status in (AdapterStatus.listed, AdapterStatus.unlisted):
        return True
    return principal is not None and principal.can_manage(adapter.owner_id)


def latest_valid_version(session: Session, adapter_id: uuid.UUID) -> AdapterVersion | None:
    """Highest-numbered valid version of an adapter."""
    return session.scalar(
        select(AdapterVersion)
        .where(AdapterVersion.adapter_id == adapter_id, AdapterVersion.status == VersionStatus.valid)
        .order_by(AdapterVersion.version.desc())
        .limit(1)
    )


def resolve_ref(session: Session, ref: str, principal: Principal | None) -> tuple[Adapter, AdapterVersion]:
    """Resolve a reference to an adapter and a version (``@latest`` = latest valid).

    Args:
        session: Open session.
        ref: ``ns/name[@N|@latest]``.
        principal: Caller, for visibility of unreviewed adapters.

    Returns:
        ``(adapter, version)``.

    Raises:
        APIError: 400 ``invalid_ref`` or 404 ``not_found``.
    """
    ns, name, number = parse_ref(ref)
    adapter = session.scalar(select(Adapter).where(Adapter.namespace == ns, Adapter.name == name))
    if adapter is None or not can_view(adapter, principal):
        raise APIError(404, "not_found", f"Adapter {ns}/{name} not found", {"ref": ref})
    if number is None:
        version = latest_valid_version(session, adapter.id)
    else:
        version = session.scalar(
            select(AdapterVersion).where(AdapterVersion.adapter_id == adapter.id, AdapterVersion.version == number)
        )
    if version is None:
        raise APIError(404, "not_found", f"No such version for {ns}/{name}", {"ref": ref})
    return adapter, version


def load_profile(
    session: Session, principal: Principal | None, profile_id: uuid.UUID, code: str = "profile_not_found"
) -> ServerProfile:
    """Load a profile the caller owns (and, for keys with ``profile_ids``, may use).

    Profiles are private: anyone else gets 404, so existence does not leak.

    Args:
        session: Open session.
        principal: Caller.
        profile_id: Profile id.
        code: Error code for the 404.

    Returns:
        The profile.

    Raises:
        APIError: 404 with ``code``.
    """
    row = session.get(ServerProfile, profile_id)
    if (
        row is None
        or principal is None
        or row.owner_id != principal.user.id
        or not principal.allowed_profile(profile_id)
    ):
        raise APIError(404, code, "Server profile not found", {"profile_id": str(profile_id)})
    return row


def run_compat(
    session: Session,
    principal: Principal | None,
    refs: Iterable[str],
    profile: ProfileSpec,
    settings: Settings | None,
) -> CompatResponse:
    """Check each ref against ``profile`` and summarise the pool.

    Args:
        session: Open session.
        principal: Caller.
        refs: Adapter references.
        profile: Target server.
        settings: Settings (for the alias map).

    Returns:
        The ``POST /v1/compat`` response.
    """
    aliases = base_model_aliases(settings)
    subjects = [Subject.of(*resolve_ref(session, ref, principal)) for ref in refs]
    results = []
    for ref, subject in zip(refs, subjects, strict=True):
        verdict = check(subject, profile, aliases)
        results.append(CompatResult(ref=ref, result=verdict.result, reasons=verdict.notices()))
    return CompatResponse(results=results, pool_level=pool_level(subjects, profile, aliases))


def list_profiles(session: Session, principal: Principal) -> list[ServerProfile]:
    """Profiles owned by the caller (filtered by a key's ``profile_ids``)."""
    rows = session.scalars(
        select(ServerProfile).where(ServerProfile.owner_id == principal.user.id).order_by(ServerProfile.created_at)
    ).all()
    return [r for r in rows if principal.allowed_profile(r.id)]


def create_profile(session: Session, principal: Principal, body: ServerProfileCreate) -> ServerProfile:
    """Insert a profile owned by the caller."""
    row = ServerProfile(owner_id=principal.user.id, **body.model_dump())
    session.add(row)
    session.flush()
    session.refresh(row)
    return row


def update_profile(session: Session, row: ServerProfile, body: ServerProfilePatch) -> dict[str, Any]:
    """Apply a patch; explicit nulls clear optional fields.

    Args:
        session: Open session.
        row: The owned profile.
        body: The patch.

    Returns:
        The changed fields.

    Raises:
        APIError: 422 ``validation_failed`` when a required field is set to null.
    """
    changes = body.model_dump(exclude_unset=True)
    required = {"name", "base_model", "max_lora_rank", "max_loras", "controller_url", "runner_adapters_dir",
                "vllm_adapters_dir", "adapters_yaml_path"}
    nulled = sorted(k for k, v in changes.items() if v is None and k in required)
    if nulled:
        raise APIError(422, "validation_failed", "Required fields cannot be null", {"fields": nulled})
    if changes.get("supported_target_modules") is None and "supported_target_modules" in changes:
        changes["supported_target_modules"] = []
    for key, value in changes.items():
        setattr(row, key, value)
    session.flush()
    session.refresh(row)
    return changes


def delete_profile(session: Session, row: ServerProfile) -> int:
    """Delete a profile and its finished pull-job history.

    Args:
        session: Open session.
        row: The owned profile.

    Returns:
        Number of finished pull jobs removed with it.

    Raises:
        APIError: 409 ``profile_in_use`` while pull jobs are queued or running.
    """
    active = session.scalar(
        select(func.count())
        .select_from(PullJob)
        .where(PullJob.server_profile_id == row.id, PullJob.status.in_(ACTIVE_PULL_STATUSES))
    )
    if active:
        raise APIError(409, "profile_in_use", "Pull jobs for this profile are still active", {"active_jobs": active})
    history = session.scalars(select(PullJob).where(PullJob.server_profile_id == row.id)).all()
    for job in history:
        session.delete(job)
    session.flush()
    session.delete(row)
    session.flush()
    return len(history)
