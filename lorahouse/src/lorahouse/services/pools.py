"""Pools CRUD, member resolution, fit warnings, manifest and controller-entry rendering (spec §7.5, §10).

Owner: workstream C. Pull jobs and the runner protocol live in ``services.pull_jobs``.
"""

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from fastapi import Request
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from lorahouse import audit
from lorahouse.auth.deps import ensure_owner
from lorahouse.auth.principal import Principal
from lorahouse.errors import APIError, forbidden, not_found
from lorahouse.models import (
    Adapter,
    AdapterVersion,
    Pool,
    PoolMember,
    ServerProfile,
    User,
)
from lorahouse.models.enums import AdapterStatus, PoolStatus, VersionStatus, Visibility
from lorahouse.schemas.adapters import CardSummaryOut
from lorahouse.schemas.common import NAMESPACE_FRAGMENT, Notice
from lorahouse.schemas.compat import CompatSummary
from lorahouse.schemas.pools import (
    ControllerEntry,
    HFLocation,
    Manifest,
    ManifestMember,
    PoolCreate,
    PoolListItem,
    PoolListQuery,
    PoolMemberIn,
    PoolMemberOut,
    PoolOut,
    PoolPatch,
)
from lorahouse.services import compat

OWNER_TAG = "lorahouse"
CURATED_NAMESPACE = "curated"
DESCRIPTION_LIMIT = 600
SAFETENSORS_FILE = "adapter_model.safetensors"
_REF_RE = re.compile(rf"^(?P<ns>{NAMESPACE_FRAGMENT})/(?P<name>[a-z0-9][a-z0-9-]*)(?:@(?P<ver>[0-9]+|latest))?$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")


@dataclass
class ResolvedMember:
    """A pool member joined with its pinned version and adapter."""

    member: PoolMember
    version: AdapterVersion
    adapter: Adapter

    @property
    def ref(self) -> str:
        """Pinned ``ns/name@N`` reference."""
        return f"{self.adapter.ref}@{self.version.version}"

    @property
    def unlisted(self) -> bool:
        """Whether the adapter was unlisted after it joined the pool (Q14)."""
        return self.adapter.status == AdapterStatus.unlisted


def user_namespace(user: User) -> str:
    """Return the pool namespace of a user (lower-cased HF username)."""
    return user.hf_username.lower()


def find_pool(session: Session, ns: str, name: str) -> Pool | None:
    """Look up a pool by reference.

    Args:
        session: Open session.
        ns: Namespace.
        name: Pool name.

    Returns:
        The pool or None.
    """
    return session.scalar(select(Pool).where(Pool.namespace == ns, Pool.name == name))


def can_read(principal: Principal | None, pool: Pool) -> bool:
    """Whether ``principal`` may see ``pool`` (private pools: owner or curator)."""
    if pool.visibility == Visibility.public:
        return True
    return principal is not None and principal.can_manage(pool.owner_id)


def get_readable_pool(session: Session, principal: Principal | None, ns: str, name: str) -> Pool:
    """Return a pool the caller may read.

    Args:
        session: Open session.
        principal: Caller, or None when anonymous.
        ns: Namespace.
        name: Pool name.

    Returns:
        The pool.

    Raises:
        APIError: 404 when missing or private to someone else.
    """
    pool = find_pool(session, ns, name)
    if pool is None or not can_read(principal, pool):
        raise not_found("Pool")
    return pool


def get_owned_pool(session: Session, principal: Principal, ns: str, name: str) -> Pool:
    """Return a pool the caller may modify.

    Args:
        session: Open session.
        principal: Caller.
        ns: Namespace.
        name: Pool name.

    Returns:
        The pool.

    Raises:
        APIError: 404 when unreadable, 403 ``not_owner`` when readable but not owned.
    """
    pool = get_readable_pool(session, principal, ns, name)
    ensure_owner(principal, pool.owner_id)
    return pool


def resolve_members(session: Session, pool: Pool) -> list[ResolvedMember]:
    """Load the pool's members with their versions and adapters, in preload order.

    Args:
        session: Open session.
        pool: The pool.

    Returns:
        Members ordered by ``preload_priority`` then alias.
    """
    rows = session.execute(
        select(PoolMember, AdapterVersion, Adapter)
        .join(AdapterVersion, AdapterVersion.id == PoolMember.adapter_version_id)
        .join(Adapter, Adapter.id == AdapterVersion.adapter_id)
        .where(PoolMember.pool_id == pool.id)
        .order_by(PoolMember.preload_priority, PoolMember.alias)
    ).all()
    return [ResolvedMember(member=m, version=v, adapter=a) for m, v, a in rows]


def resolve_ref(session: Session, ref: str, base_model: str) -> tuple[Adapter, AdapterVersion]:
    """Resolve an adapter reference to a pinned, valid, listed version for a new membership.

    Args:
        session: Open session.
        ref: ``ns/name``, ``ns/name@N`` or ``ns/name@latest``.
        base_model: The pool's base model.

    Returns:
        ``(adapter, version)``.

    Raises:
        APIError: 422 ``member_invalid``, ``member_unlisted`` or ``base_model_mismatch``.
    """
    match = _REF_RE.match(ref.strip())
    if match is None:
        raise APIError(422, "member_invalid", f"Malformed adapter reference '{ref}'", {"ref": ref})
    adapter = session.scalar(select(Adapter).where(Adapter.namespace == match["ns"], Adapter.name == match["name"]))
    if adapter is None:
        raise APIError(422, "member_invalid", f"Adapter '{ref}' does not exist", {"ref": ref})
    if adapter.status == AdapterStatus.unlisted:
        raise APIError(422, "member_unlisted", f"Adapter '{adapter.ref}' is unlisted", {"ref": ref})
    if adapter.status != AdapterStatus.listed:
        raise APIError(
            422, "member_invalid", f"Adapter '{adapter.ref}' is {adapter.status.value}, not listed", {"ref": ref}
        )
    query = select(AdapterVersion).where(
        AdapterVersion.adapter_id == adapter.id, AdapterVersion.status == VersionStatus.valid
    )
    if match["ver"] and match["ver"] != "latest":
        query = query.where(AdapterVersion.version == int(match["ver"]))
    version = session.scalar(query.order_by(AdapterVersion.version.desc()).limit(1))
    if version is None:
        raise APIError(422, "member_invalid", f"No valid version for '{ref}'", {"ref": ref})
    if adapter.base_model != base_model:
        raise APIError(
            422,
            "base_model_mismatch",
            f"{adapter.ref} targets {adapter.base_model}, pool targets {base_model}",
            {"ref": ref, "adapter_base_model": adapter.base_model, "pool_base_model": base_model},
        )
    return adapter, version


def _add_members(session: Session, pool: Pool, items: list[PoolMemberIn], taken: set[str], next_priority: int) -> None:
    for item in items:
        if item.alias in taken:
            raise APIError(409, "alias_conflict", f"Alias '{item.alias}' is already used in this pool", {"alias": item.alias})
        _, version = resolve_ref(session, item.adapter, pool.base_model)
        priority = item.preload_priority if item.preload_priority is not None else next_priority
        next_priority = max(next_priority, priority) + 1
        session.add(
            PoolMember(
                pool_id=pool.id,
                alias=item.alias,
                adapter_version_id=version.id,
                preload_priority=priority,
                notes=item.notes,
            )
        )
        taken.add(item.alias)


def create_pool(session: Session, principal: Principal, body: PoolCreate, request: Request | None = None) -> Pool:
    """Create a pool with pinned members.

    Visibility defaults to public for browser sessions and private for API keys (Q13).

    Args:
        session: Open session.
        principal: Caller (``write``).
        body: Request body.
        request: Current request, for the audit row.

    Returns:
        The flushed pool.

    Raises:
        APIError: 403 ``namespace_forbidden``, 409 ``name_taken``/``alias_conflict``, 422 member errors.
    """
    namespace = body.namespace or user_namespace(principal.user)
    if namespace != user_namespace(principal.user) and not principal.is_curator:
        raise forbidden("namespace_forbidden", f"You cannot create pools under '{namespace}'")
    if find_pool(session, namespace, body.name) is not None:
        raise APIError(409, "name_taken", f"Pool '{namespace}/{body.name}' already exists")
    if "visibility" in body.model_fields_set:
        visibility = Visibility(body.visibility)
    else:
        visibility = Visibility.public if principal.via == "session" else Visibility.private
    pool = Pool(
        namespace=namespace,
        name=body.name,
        owner_id=principal.user.id,
        description=body.description,
        base_model=body.base_model,
        visibility=visibility,
    )
    session.add(pool)
    session.flush()
    _add_members(session, pool, body.members, set(), 1)
    session.flush()
    session.refresh(pool)
    audit.record(
        session,
        "pool.create",
        principal=principal,
        target_type="pool",
        target_id=pool.id,
        request=request,
        details={"ref": pool.ref, "members": [m.alias for m in body.members], "visibility": visibility.value},
    )
    return pool


def update_pool(session: Session, principal: Principal, pool: Pool, body: PoolPatch, request: Request | None = None) -> Pool:
    """Apply a PATCH: remove, add, reprioritise, then edit fields.

    Membership or priority changes bump ``revision``. Added members must be
    listed (Q14); existing unlisted members stay with a warning.

    Args:
        session: Open session.
        principal: Owner or curator.
        pool: Target pool.
        body: Patch body.
        request: Current request, for the audit row.

    Returns:
        The updated pool.

    Raises:
        APIError: 422 ``member_not_found`` and the create-time member errors.
    """
    members = {m.alias: m for m in session.scalars(select(PoolMember).where(PoolMember.pool_id == pool.id))}
    changed = False
    for alias in body.remove:
        if alias not in members:
            raise APIError(422, "member_not_found", f"No member with alias '{alias}'", {"alias": alias})
        session.delete(members.pop(alias))
        changed = True
    session.flush()
    if body.add:
        next_priority = max((m.preload_priority for m in members.values()), default=0) + 1
        _add_members(session, pool, body.add, set(members), next_priority)
        changed = True
        session.flush()
        members = {m.alias: m for m in session.scalars(select(PoolMember).where(PoolMember.pool_id == pool.id))}
    for alias, priority in body.set_priority.items():
        if alias not in members:
            raise APIError(422, "member_not_found", f"No member with alias '{alias}'", {"alias": alias})
        if members[alias].preload_priority != priority:
            members[alias].preload_priority = priority
            changed = True
    if body.description is not None:
        pool.description = body.description
    if body.visibility is not None:
        pool.visibility = Visibility(body.visibility)
    if body.status is not None:
        pool.status = PoolStatus(body.status)
    if changed:
        pool.revision += 1
    session.flush()
    pool.has_unlisted_members = any(r.unlisted for r in resolve_members(session, pool))
    session.flush()
    session.refresh(pool)
    audit.record(
        session,
        "pool.update",
        principal=principal,
        target_type="pool",
        target_id=pool.id,
        request=request,
        details={"ref": pool.ref, "revision": pool.revision, **body.model_dump(exclude_defaults=True, mode="json")},
    )
    return pool


def archive_pool(session: Session, principal: Principal, pool: Pool, request: Request | None = None) -> None:
    """Archive a pool (reversible through PATCH ``status``).

    Args:
        session: Open session.
        principal: Owner or curator.
        pool: Target pool.
        request: Current request, for the audit row.
    """
    pool.status = PoolStatus.archived
    session.flush()
    audit.record(session, "pool.archive", principal=principal, target_type="pool", target_id=pool.id, request=request)


def list_pools(session: Session, principal: Principal | None, params: PoolListQuery) -> list[PoolListItem]:
    """List active public pools plus every pool the caller owns.

    Args:
        session: Open session.
        principal: Caller, or None.
        params: Filters.

    Returns:
        Pool listing items, newest first.
    """
    visible = (Pool.visibility == Visibility.public) & (Pool.status == PoolStatus.active)
    if principal is not None:
        visible = or_(visible, Pool.owner_id == principal.user.id)
    query = select(Pool).where(visible)
    if params.base_model:
        query = query.where(Pool.base_model == params.base_model)
    if params.owner:
        query = query.join(User, User.id == Pool.owner_id).where(User.hf_username == params.owner)
    if params.q:
        escaped = params.q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{escaped}%"
        query = query.where(or_(Pool.name.ilike(like), Pool.description.ilike(like)))
    pools = session.scalars(query.order_by(Pool.created_at.desc()).limit(200)).all()
    items = []
    for pool in pools:
        resolved = resolve_members(session, pool)
        items.append(
            PoolListItem(
                ref=pool.ref,
                base_model=pool.base_model,
                members=len(resolved),
                revision=pool.revision,
                has_unlisted_members=pool.has_unlisted_members or any(r.unlisted for r in resolved),
                visibility=pool.visibility.value,
                status=pool.status.value,
            )
        )
    return items


def member_compat(resolved: ResolvedMember, profile: ServerProfile, aliases: dict[str, str] | None = None) -> CompatSummary:
    """Per-member compatibility against a server profile, via the compat engine (spec §7.4).

    Args:
        resolved: Member with version and adapter.
        profile: Target server profile.
        aliases: Base-model alias map.

    Returns:
        The compat summary (``pass``, ``warn`` or ``fail``).
    """
    verdict = compat.check(compat.Subject.of(resolved.adapter, resolved.version), compat.ProfileSpec.from_row(profile), aliases)
    return CompatSummary(profile=profile.id, result=verdict.result, reasons=verdict.notices())


def fit_warnings(pool: Pool, resolved: list[ResolvedMember], profiles: list[ServerProfile]) -> list[Notice]:
    """Pool-level warnings: unlisted members, max_loras overflow and rank budget per profile.

    Args:
        pool: The pool.
        resolved: Its members.
        profiles: Profiles to check the fit against.

    Returns:
        Warnings in a stable order.
    """
    warnings: list[Notice] = []
    unlisted = [r.member.alias for r in resolved if r.unlisted]
    if unlisted:
        warnings.append(
            Notice(code="member_unlisted", message=f"Unlisted members still resolve from their pinned versions: {', '.join(unlisted)}")
        )
    max_rank = max((r.version.r or 0 for r in resolved), default=0)
    for profile in profiles:
        if profile.base_model != pool.base_model:
            continue
        if len(resolved) > profile.max_loras:
            warnings.append(
                Notice(
                    code="exceeds_max_loras",
                    message=f"{len(resolved)} members > max_loras {profile.max_loras} on '{profile.name}'; "
                    "the rest are registered lazily",
                )
            )
        if max_rank > profile.max_lora_rank:
            warnings.append(
                Notice(
                    code="rank_exceeds_max",
                    message=f"max member rank {max_rank} > max_lora_rank {profile.max_lora_rank} on '{profile.name}'",
                )
            )
    return warnings


def caller_profiles(session: Session, principal: Principal | None, base_model: str) -> list[ServerProfile]:
    """Server profiles of the caller that target ``base_model`` and that the key may use.

    Args:
        session: Open session.
        principal: Caller, or None.
        base_model: Base model to match.

    Returns:
        Up to 10 profiles.
    """
    if principal is None:
        return []
    rows = session.scalars(
        select(ServerProfile)
        .where(ServerProfile.owner_id == principal.user.id, ServerProfile.base_model == base_model)
        .order_by(ServerProfile.created_at)
        .limit(10)
    ).all()
    return [p for p in rows if principal.allowed_profile(p.id)]


def owned_profile(session: Session, principal: Principal | None, profile_id: uuid.UUID) -> ServerProfile:
    """Return a server profile owned by the caller and allowed by the key.

    Args:
        session: Open session.
        principal: Caller.
        profile_id: Profile id.

    Returns:
        The profile.

    Raises:
        APIError: 404 when missing or not owned, 403 ``profile_not_allowed`` when the key excludes it.
    """
    profile = session.get(ServerProfile, profile_id)
    if profile is None or principal is None or profile.owner_id != principal.user.id:
        raise not_found("Server profile")
    if not principal.allowed_profile(profile.id):
        raise forbidden("profile_not_allowed", "API key is not allowed to use this server profile")
    return profile


def pool_out(
    session: Session, principal: Principal | None, pool: Pool, profile: ServerProfile | None = None
) -> PoolOut:
    """Render a pool with members, cards, compat summary and fit warnings.

    Args:
        session: Open session.
        principal: Caller, used to pick fit-check profiles when ``profile`` is None.
        pool: The pool.
        profile: Optional explicit profile for member compat.

    Returns:
        The response schema.
    """
    resolved = resolve_members(session, pool)
    profiles = [profile] if profile is not None else caller_profiles(session, principal, pool.base_model)
    owner = session.get(User, pool.owner_id)
    members = [
        PoolMemberOut(
            alias=r.member.alias,
            ref=r.ref,
            adapter_status=r.adapter.status.value,
            rank=r.version.r,
            license=r.adapter.license,
            preload_priority=r.member.preload_priority,
            notes=r.member.notes,
            card=CardSummaryOut(
                capability_summary=r.adapter.card_capability_summary,
                use_when=r.adapter.card_use_when,
                avoid_when=r.adapter.card_avoid_when,
                output_format=r.adapter.card_output_format,
            ),
            compat=member_compat(r, profile) if profile is not None else None,
        )
        for r in resolved
    ]
    return PoolOut(
        ref=pool.ref,
        namespace=pool.namespace,
        name=pool.name,
        owner=owner.hf_username if owner else "",
        description=pool.description,
        base_model=pool.base_model,
        visibility=pool.visibility.value,
        status=pool.status.value,
        revision=pool.revision,
        has_unlisted_members=pool.has_unlisted_members or any(r.unlisted for r in resolved),
        members=members,
        warnings=fit_warnings(pool, resolved, profiles),
        created_at=pool.created_at,
        updated_at=pool.updated_at,
    )


def _clean(text: str) -> str:
    return " ".join(_CONTROL_RE.sub(" ", text).split())


def flatten_card(adapter: Adapter) -> str:
    """Flatten a capability card into the planner-facing controller description (spec §10.3).

    Args:
        adapter: Adapter with card fields.

    Returns:
        ``{summary} Use when: …. Avoid when: …. Output: ….`` on one line, ≤ 600 chars.
    """
    parts = [_clean(adapter.card_capability_summary).rstrip(".") + "."]
    if adapter.card_use_when:
        parts.append("Use when: " + "; ".join(_clean(x) for x in adapter.card_use_when).rstrip(".") + ".")
    if adapter.card_avoid_when:
        parts.append("Avoid when: " + "; ".join(_clean(x) for x in adapter.card_avoid_when).rstrip(".") + ".")
    if adapter.card_output_format:
        parts.append("Output: " + _clean(adapter.card_output_format).rstrip(".") + ".")
    text = " ".join(parts)
    return text if len(text) <= DESCRIPTION_LIMIT else text[: DESCRIPTION_LIMIT - 1].rstrip() + "…"


def controller_tags(adapter: Adapter) -> list[str]:
    """Task, domains and tags, deduplicated, ending with the ownership tag ``lorahouse``."""
    seen: list[str] = []
    for tag in [adapter.task, *adapter.domains, *adapter.tags, OWNER_TAG]:
        if tag and tag not in seen:
            seen.append(tag)
    return seen


def controller_template(card_template: str | None) -> str:
    """Translate a card ``prompt_template`` into the controller's placeholder syntax.

    Cards use ``{input}`` (spec §5.3); the controller's ``/infer`` substitutes
    ``{prompt}`` and ``{system_prompt}`` and rejects templates without ``{prompt}``.

    Args:
        card_template: The card template, or None.

    Returns:
        The controller template, or "" when the card has none.
    """
    if not card_template:
        return ""
    return card_template.replace("{input}", "{prompt}")


def controller_entry(resolved: ResolvedMember, base_model: str) -> ControllerEntry:
    """Render the controller ``AdapterMeta`` written for one member (spec §10.3).

    ``path`` stays empty: the controller downloads the pinned HF source itself
    and checks the safetensors file against ``sha256``.

    Args:
        resolved: Member with version and adapter.
        base_model: Pool base model.

    Returns:
        The entry.
    """
    adapter, version = resolved.adapter, resolved.version
    return ControllerEntry(
        path="",
        hf_repo=version.hf_repo_id,
        revision=version.hf_revision,
        subfolder=version.hf_subfolder,
        description=flatten_card(adapter),
        rank=version.r or 0,
        base_model=base_model,
        tags=controller_tags(adapter),
        system_prompt=adapter.card_system_prompt or "",
        prompt_template=controller_template(adapter.card_prompt_template),
        sha256=version.safetensors_sha256,
    )


def build_manifest(session: Session, pool: Pool) -> Manifest:
    """Build the pinned manifest of a pool (spec §10.1).

    Args:
        session: Open session.
        pool: The pool.

    Returns:
        The manifest, members ordered by ``preload_priority``.
    """
    resolved = resolve_members(session, pool)
    members = [
        ManifestMember(
            alias=r.member.alias,
            ref=r.ref,
            hf=HFLocation(repo_id=r.version.hf_repo_id, revision=r.version.hf_revision or "", subfolder=r.version.hf_subfolder),
            sha256={SAFETENSORS_FILE: r.version.safetensors_sha256} if r.version.safetensors_sha256 else {},
            rank=r.version.r or 0,
            license=r.adapter.license,
            preload_priority=r.member.preload_priority,
            controller_entry=controller_entry(r, pool.base_model),
            unlisted=r.unlisted,
        )
        for r in resolved
    ]
    return Manifest(
        ref=pool.ref,
        revision=pool.revision,
        generated_at=datetime.now(UTC),
        base_model=pool.base_model,
        max_rank=max((m.rank for m in members), default=0),
        members=members,
    )


def manifest_document(manifest: Manifest) -> dict[str, Any]:
    """Shape a manifest as the §10.1 document (``apiVersion``/``kind``/``metadata``/``spec``).

    Args:
        manifest: Flat manifest.

    Returns:
        JSON-serialisable dict.
    """
    members = []
    for m in manifest.members:
        item = m.model_dump(mode="json", exclude={"controller_entry", "unlisted"})
        if not item["hf"].get("subfolder"):
            item["hf"].pop("subfolder", None)
        if m.unlisted:
            item["unlisted"] = True
        if m.controller_entry is not None:
            item["controller_entry"] = m.controller_entry.model_dump(mode="json", exclude_none=True)
        members.append(item)
    return {
        "apiVersion": manifest.api_version,
        "kind": manifest.kind,
        "metadata": {
            "ref": manifest.ref,
            "revision": manifest.revision,
            "generated_at": manifest.generated_at.isoformat().replace("+00:00", "Z"),
        },
        "spec": {"base_model": manifest.base_model, "max_rank": manifest.max_rank, "members": members},
    }


def controller_config(manifest: Manifest) -> dict[str, Any]:
    """Render an ``adapters.yaml`` fragment for a manual merge (spec §10.3).

    Args:
        manifest: The pool manifest.

    Returns:
        ``{"adapters": {alias: AdapterMeta-shaped dict}}``.
    """
    return {
        "adapters": {
            m.alias: m.controller_entry.model_dump(mode="json", exclude_none=True)
            for m in manifest.members
            if m.controller_entry is not None
        }
    }


def compat_failures(
    session: Session, pool: Pool, profile: ServerProfile, aliases: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """Members failing the hard compat checks against a profile.

    Args:
        session: Open session.
        pool: The pool.
        profile: Target profile.
        aliases: Base-model alias map.

    Returns:
        ``[{"alias", "ref", "reasons": [...]}]`` for every failing member (empty when all pass).
    """
    aliases = aliases or {}
    failures: list[dict[str, Any]] = []
    if compat.canonical_base_model(pool.base_model, aliases) != compat.canonical_base_model(profile.base_model, aliases):
        failures.append(
            {
                "alias": None,
                "ref": pool.ref,
                "reasons": [{"code": "base_model_mismatch", "message": f"{pool.base_model} != {profile.base_model}"}],
            }
        )
    for r in resolve_members(session, pool):
        verdict = compat.check(compat.Subject.of(r.adapter, r.version), compat.ProfileSpec.from_row(profile), aliases)
        if verdict.result == "fail":
            reasons = [{"code": x.code, "message": x.message} for x in verdict.reasons if x.level == "fail"]
            failures.append({"alias": r.member.alias, "ref": r.ref, "reasons": reasons})
    return failures
