"""Adaptive Minds seed import and the ``seed_import`` job handler (US10, spec §14 M6, Q7–Q9).

Every entry of ``lorahouse/seed/<dataset>.yaml`` is registered through
:func:`lorahouse.services.ingest.register`, exactly like ``POST /v1/adapters``,
under the ``curated`` namespace with ``upstream_author`` set. Two system users
own the namespace: the trusted curator (full cards, auto-listed by the
trusted-publisher path once validation passes) and an untrusted drafts curator
(draft cards stay ``pending_review`` until a curator writes the card and approves).
Re-running is idempotent: folders already registered at the pinned revision are skipped.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import structlog
import yaml
from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lorahouse import audit
from lorahouse.auth.principal import Principal
from lorahouse.config import Settings, get_settings
from lorahouse.errors import APIError
from lorahouse.models import Adapter, AdapterVersion, Job, ServerProfile, User
from lorahouse.models.enums import ActorType, JobKind, Role
from lorahouse.schemas.adapters import AdapterRegister, CardIn
from lorahouse.schemas.compat import ServerProfileCreate
from lorahouse.services import compat, ingest
from lorahouse.worker import queue
from lorahouse.worker.registry import PermanentJobError, handler

log = structlog.get_logger(__name__)

SEED_IMPORT = JobKind.seed_import.value
DEFAULT_DATASET = "adaptive_minds"
SEED_DIR = Path(__file__).resolve().parent.parent / "seed"
CURATOR_USERNAME = "lorahouse-curator"
DRAFTS_USERNAME = "lorahouse-curator-drafts"
SEED_JOB_ATTEMPTS = 3

Action = Literal["register", "new_version", "exists", "skip", "invalid"]


@dataclass(frozen=True)
class SeedEntry:
    """One adapter folder of a seed file.

    Attributes:
        name: Adapter name under the seed namespace.
        subfolder: Folder inside the HF repo.
        card: ``full`` (complete card, listed) or ``draft`` (pending review).
        raw: The YAML mapping, for card and listing fields.
    """

    name: str
    subfolder: str
    card: Literal["full", "draft"]
    raw: dict[str, Any]

    @property
    def skip(self) -> str | None:
        """Reason the folder cannot be imported (e.g. not a PEFT folder), if any."""
        return self.raw.get("skip")


@dataclass(frozen=True)
class SeedFile:
    """A parsed seed file: pinned source, listing defaults, optional server profile and entries."""

    path: Path
    hf_repo: str
    revision: str
    defaults: dict[str, Any]
    server_profile: dict[str, Any] | None
    entries: list[SeedEntry]

    @property
    def namespace(self) -> str:
        """Target namespace (``curated``)."""
        return self.defaults.get("namespace", "curated")


@dataclass
class PlanItem:
    """What the import would do for one entry."""

    name: str
    subfolder: str
    card: str
    action: Action
    detail: str | None = None


@dataclass
class SeedReport:
    """Outcome of one import run."""

    revision: str
    registered: list[str] = field(default_factory=list)
    existing: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    profile: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """JSON form for logs and the audit row."""
        return {
            "revision": self.revision,
            "registered": len(self.registered),
            "existing": len(self.existing),
            "skipped": self.skipped,
            "failed": self.failed,
            "profile": self.profile,
        }


def data_path(dataset: str = DEFAULT_DATASET) -> Path:
    """Path of a bundled seed file.

    Args:
        dataset: File stem under ``lorahouse/seed/``.

    Returns:
        The YAML path.
    """
    return SEED_DIR / f"{dataset}.yaml"


def load_seed_file(path: Path | None = None) -> SeedFile:
    """Parse a seed file.

    Args:
        path: YAML file; defaults to the bundled Adaptive Minds catalog.

    Returns:
        The seed file.

    Raises:
        ValueError: When the revision is not a pinned 40-hex SHA or names repeat.
    """
    path = path or data_path()
    doc = yaml.safe_load(path.read_text()) or {}
    source = doc.get("source") or {}
    revision = str(source.get("revision") or "")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"{path}: source.revision must be a pinned commit SHA")
    entries = [
        SeedEntry(name=e["name"], subfolder=e["subfolder"], card=e.get("card", "draft"), raw=e)
        for e in doc.get("adapters") or []
    ]
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate adapter names")
    return SeedFile(
        path=path,
        hf_repo=source["hf_repo"],
        revision=revision,
        defaults=doc.get("defaults") or {},
        server_profile=doc.get("server_profile"),
        entries=entries,
    )


def _draft_card(entry: SeedEntry) -> dict[str, Any]:
    topic = entry.raw.get("topic") or entry.subfolder.rsplit("/", 1)[-1].replace("_", " ")
    return {
        "use_when": [f"Requests about {topic} (inferred from the folder name; unverified)"[:160]],
        "avoid_when": ["Production use before a curator has verified this card and tested the adapter"],
        "example_inputs": [
            f"Placeholder example: a typical {topic} request (to be written by a curator)."[:500],
            f"Placeholder example: a second {topic} request (to be written by a curator)."[:500],
        ],
        "output_format": "Not documented yet (draft card).",
    }


def _description(seed: SeedFile, entry: SeedEntry) -> str:
    if entry.raw.get("description"):
        return entry.raw["description"]
    note = f" {entry.raw['notes']}" if entry.raw.get("notes") else ""
    return (
        f"Adaptive Minds LoRA for {seed.defaults.get('base_model', 'its base model')} from the folder {entry.subfolder} "
        f"of the {seed.hf_repo} repository. Task, domains and card were inferred from the folder name only and "
        f"await curator review.{note}"
    )[:2000]


def register_body(seed: SeedFile, entry: SeedEntry) -> AdapterRegister:
    """Build the ``POST /v1/adapters`` body for one entry.

    Args:
        seed: Seed file (pinned source and defaults).
        entry: The entry.

    Returns:
        The register body pinned to ``seed.revision``.
    """
    raw = entry.raw
    card_fields = ("capability_summary", "use_when", "avoid_when", "example_inputs", "output_format",
                   "invocation_mode", "prompt_template", "system_prompt")  # fmt: skip
    card = {k: raw[k] for k in card_fields if raw.get(k) is not None}
    if entry.card != "full":
        card = {**_draft_card(entry), **card}
    return AdapterRegister(
        namespace=seed.namespace,
        name=entry.name,
        base_model=raw.get("base_model") or seed.defaults["base_model"],
        task=raw["task"],
        domains=raw["domains"],
        tags=raw.get("tags") or [],
        languages=raw.get("languages") or seed.defaults.get("languages") or ["en"],
        license=raw.get("license") or seed.defaults["license"],
        upstream_author=raw.get("upstream_author") or seed.defaults["upstream_author"],
        paper_url=raw.get("paper_url") or seed.defaults.get("paper_url"),
        training_datasets=(raw.get("training_datasets") or seed.defaults.get("training_datasets") or [])[:10],
        training_method=raw.get("training_method"),
        description=_description(seed, entry),
        card=CardIn(**card),
        release_notes=f"Seed import of {seed.hf_repo}@{seed.revision[:12]}",
        hf_repo_id=seed.hf_repo,
        revision=seed.revision,
        subfolder=entry.subfolder,
    )


def ensure_system_user(session: Session, username: str, *, trusted: bool, display_name: str) -> User:
    """Return the curator system user, creating it if missing.

    System users have no HF login (``hf_user_id`` is ``lorahouse:<username>``).

    Args:
        session: Open session.
        username: ``hf_username`` of the system user.
        trusted: ``trusted_publisher`` on creation.
        display_name: Display name on creation.

    Returns:
        The user.

    Raises:
        PermanentJobError: When the username belongs to a non-curator account.
    """
    user = session.scalar(select(User).where(User.hf_username == username))
    if user is not None:
        if user.role not in (Role.curator, Role.admin):
            raise PermanentJobError(f"user {username!r} exists but is not a curator")
        return user
    user = User(
        hf_user_id=f"lorahouse:{username}",
        hf_username=username,
        display_name=display_name,
        role=Role.curator,
        trusted_publisher=trusted,
    )
    session.add(user)
    session.flush()
    audit.record(
        session, "user.create_system", actor_type=ActorType.system, target_type="user", target_id=user.id,
        details={"hf_username": username, "role": Role.curator.value, "trusted": trusted},
    )  # fmt: skip
    return user


def system_principal(user: User) -> Principal:
    """A session-like principal with every scope, audited as ``system``."""
    return Principal(user=user, via="session", actor_type=ActorType.system)


def _existing_ref(session: Session, seed: SeedFile, entry: SeedEntry) -> str | None:
    row = session.execute(
        select(Adapter.namespace, Adapter.name, AdapterVersion.version)
        .join(AdapterVersion, AdapterVersion.adapter_id == Adapter.id)
        .where(
            AdapterVersion.hf_repo_id == seed.hf_repo,
            AdapterVersion.hf_revision == seed.revision,
            func.coalesce(AdapterVersion.hf_subfolder, "") == entry.subfolder.strip("/"),
        )
    ).first()
    return f"{row.namespace}/{row.name}@{row.version}" if row else None


def _adapter_exists(session: Session, seed: SeedFile, entry: SeedEntry) -> bool:
    return session.scalar(select(Adapter.id).where(Adapter.namespace == seed.namespace, Adapter.name == entry.name)) is not None


def _select(seed: SeedFile, only: list[str] | None) -> list[SeedEntry]:
    if not only:
        return seed.entries
    wanted = set(only)
    unknown = wanted - {e.name for e in seed.entries}
    if unknown:
        raise ValueError(f"unknown seed entries: {sorted(unknown)}")
    return [e for e in seed.entries if e.name in wanted]


def _body_error(seed: SeedFile, entry: SeedEntry) -> str | None:
    try:
        register_body(seed, entry)
    except (KeyError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"[:500]
    return None


def plan(session: Session | None, seed: SeedFile, only: list[str] | None = None) -> list[PlanItem]:
    """Describe what an import would do, without writing anything.

    Args:
        session: Open session, or None to plan without database state.
        seed: Seed file.
        only: Restrict to these entry names.

    Returns:
        One item per selected entry.
    """
    items = []
    for entry in _select(seed, only):
        item = PlanItem(entry.name, entry.subfolder, entry.card, "register")
        problem = _body_error(seed, entry)
        if entry.skip:
            item.action, item.detail = "skip", entry.skip
        elif problem:
            item.action, item.detail = "invalid", problem
        elif session is not None:
            ref = _existing_ref(session, seed, entry)
            if ref:
                item.action, item.detail = "exists", ref
            elif _adapter_exists(session, seed, entry):
                item.action, item.detail = "new_version", f"{seed.namespace}/{entry.name} at {seed.revision[:12]}"
        items.append(item)
    return items


def ensure_profile(session: Session, owner: User, spec: dict[str, Any]) -> tuple[ServerProfile, bool]:
    """Create the default server profile for ``owner`` unless one with the same name exists.

    Args:
        session: Open session.
        owner: Profile owner (the curator).
        spec: ``server_profile`` block of the seed file.

    Returns:
        ``(profile, created)``.
    """
    body = ServerProfileCreate(**spec)
    row = session.scalar(select(ServerProfile).where(ServerProfile.owner_id == owner.id, ServerProfile.name == body.name))
    if row is not None:
        return row, False
    principal = system_principal(owner)
    row = compat.create_profile(session, principal, body)
    audit.record(
        session, "server_profile.create", principal=principal, target_type="server_profile", target_id=row.id,
        details={"name": row.name, "base_model": row.base_model, "seed": True},
    )  # fmt: skip
    return row, True


def run_import(
    session: Session,
    settings: Settings,
    *,
    path: Path | None = None,
    only: list[str] | None = None,
    with_profile: bool = True,
    profile_owners: list[str] | None = None,
    request: Request | None = None,
) -> SeedReport:
    """Register every seed entry through the ingest path; idempotent.

    Each entry runs in its own savepoint, so one failure (e.g. a transient HF
    error) is reported and the rest still import; re-run to retry it.
    Validation itself happens in the ``ingest_register`` jobs this enqueues.

    Args:
        session: Open session; the caller commits.
        settings: Settings.
        path: Seed file; defaults to the bundled Adaptive Minds catalog.
        only: Restrict to these entry names.
        with_profile: Also create the default server profile.
        profile_owners: HF usernames of existing users who get their own copy of the
            default profile (profiles are owner-only); defaults to the curator.
        request: Current request, for audit rows.

    Returns:
        The report.
    """
    seed = load_seed_file(path)
    curator = ensure_system_user(session, CURATOR_USERNAME, trusted=True, display_name="LoRA House curator")
    drafts = ensure_system_user(session, DRAFTS_USERNAME, trusted=False, display_name="LoRA House curator (drafts)")
    principals = {"full": system_principal(curator), "draft": system_principal(drafts)}
    report = SeedReport(revision=seed.revision)
    for item, entry in zip(plan(session, seed, only), _select(seed, only), strict=True):
        if item.action == "skip":
            report.skipped.append(f"{entry.name}: {item.detail}")
            continue
        if item.action == "exists":
            report.existing.append(item.detail or entry.name)
            continue
        if item.action == "invalid":
            report.failed.append({"name": entry.name, "code": "invalid_seed_entry", "message": item.detail})
            continue
        try:
            with session.begin_nested():
                accepted = ingest.register(
                    session, principals.get(entry.card, principals["draft"]), register_body(seed, entry), settings, request
                )
        except APIError as exc:
            report.failed.append({"name": entry.name, "code": exc.code, "message": exc.message, "details": exc.details})
            log.warning("seed.entry_failed", name=entry.name, code=exc.code, message=exc.message)
            continue
        report.registered.append(accepted.ref)
    if with_profile and seed.server_profile:
        created = []
        for owner in _profile_owners(session, curator, profile_owners, report):
            profile, _ = ensure_profile(session, owner, seed.server_profile)
            created.append(f"{profile.name} ({profile.id}) for {owner.hf_username}")
        report.profile = "; ".join(created) or None
    audit.record(
        session, "seed.import", principal=principals["full"], target_type="seed", target_id=seed.path.stem,
        request=request, details=report.as_dict(),
    )  # fmt: skip
    log.info("seed.import", dataset=seed.path.stem, **report.as_dict())
    return report


def _profile_owners(
    session: Session, curator: User, usernames: list[str] | None, report: SeedReport
) -> list[User]:
    """Resolve profile owners; unknown usernames are reported as failures, not raised.

    Args:
        session: Open session.
        curator: Fallback owner when no usernames are given.
        usernames: HF usernames of users who must already exist (logged in once).
        report: Report that collects ``profile_owner_not_found`` failures.

    Returns:
        Users to create the default profile for.
    """
    if not usernames:
        return [curator]
    owners = []
    for name in usernames:
        user = session.scalar(select(User).where(User.hf_username == name))
        if user is None:
            report.failed.append({
                "name": name, "code": "profile_owner_not_found",
                "message": f"user {name!r} not found; log in once (HF OAuth or dev login), then re-run",
            })  # fmt: skip
            continue
        owners.append(user)
    return owners


def enqueue_import(
    session: Session,
    *,
    dataset: str = DEFAULT_DATASET,
    only: list[str] | None = None,
    with_profile: bool = True,
    profile_owners: list[str] | None = None,
) -> Job:
    """Queue a ``seed_import`` job for the worker.

    Args:
        session: Open session; the caller commits.
        dataset: Bundled seed file stem.
        only: Restrict to these entry names.
        with_profile: Also create the default server profile.
        profile_owners: HF usernames that get their own copy of the default profile.

    Returns:
        The job.
    """
    load_seed_file(data_path(dataset))
    payload = {
        "dataset": dataset, "only": only or [], "with_profile": with_profile, "profile_owners": profile_owners or [],
    }  # fmt: skip
    return queue.enqueue(session, SEED_IMPORT, payload, max_attempts=SEED_JOB_ATTEMPTS)


@handler(SEED_IMPORT)
def handle_seed_import(session: Session, job: Job) -> None:
    """Run the seed import for a queued job.

    Args:
        session: Worker session (committed on return).
        job: Job with payload ``{"dataset", "only", "with_profile", "profile_owners"}``.

    Raises:
        PermanentJobError: Unknown dataset or malformed seed file.
    """
    dataset = str(job.payload.get("dataset") or DEFAULT_DATASET)
    path = data_path(dataset)
    if "/" in dataset or not path.is_file():
        raise PermanentJobError(f"unknown seed dataset {dataset!r}")
    try:
        run_import(
            session, get_settings(), path=path, only=list(job.payload.get("only") or []) or None,
            with_profile=bool(job.payload.get("with_profile", True)),
            profile_owners=list(job.payload.get("profile_owners") or []) or None,
        )  # fmt: skip
    except ValueError as exc:
        raise PermanentJobError(str(exc)) from exc


def report_lines(report: SeedReport) -> list[str]:
    """Human-readable summary of a report (CLI)."""
    lines = [
        f"revision {report.revision}: {len(report.registered)} registered, {len(report.existing)} already present, "
        f"{len(report.skipped)} skipped, {len(report.failed)} failed",
    ]
    lines += [f"  skipped {s}" for s in report.skipped]
    lines += [f"  failed  {f['name']}: {f['code']} {f['message']}" for f in report.failed]
    if report.profile:
        lines.append(f"  server profile {report.profile}")
    return lines
