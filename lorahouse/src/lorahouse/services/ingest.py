"""Register and upload ingest flows, listing management and review (spec §4.3, §7.2, §7.3, §7.7).

Worker handlers: ``ingest_register`` (resolve the pinned SHA, fetch the config and
the safetensors header with two HTTP range reads, validate), ``ingest_upload``
(validate staged files, push to HF with the user's token) and ``upload_cleanup``.

Every HF call goes through ``huggingface_hub`` and its shared HTTP client
(``huggingface_hub.get_session``), so tests can replace the transport.
"""

import hashlib
import json
import re
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import httpx2
import structlog
import yaml
from fastapi import Request
from huggingface_hub import CommitOperationAdd, HfApi, get_session
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.utils import build_hf_headers, hf_raise_for_status
from sqlalchemy import and_, exists, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased

from lorahouse import audit
from lorahouse.auth.crypto import TokenCipher
from lorahouse.auth.deps import ensure_owner
from lorahouse.auth.principal import Principal
from lorahouse.config import Settings, get_settings
from lorahouse.errors import APIError, forbidden, not_found
from lorahouse.models import (
    Adapter,
    AdapterVersion,
    AuditLog,
    EvalResult,
    Job,
    Pool,
    PoolMember,
    UploadSession,
    User,
)
from lorahouse.models.enums import (
    ActorType,
    AdapterStatus,
    Dtype,
    IngestSource,
    InvocationMode,
    JobKind,
    UploadStatus,
    VersionStatus,
)
from lorahouse.schemas.adapters import (
    AdapterMetadata,
    AdapterPatch,
    AdapterRegister,
    DownloadBlock,
    DownloadFile,
    EvalCreated,
    EvalIn,
    EvalOut,
    RegisterAccepted,
    UnlistResponse,
    UploadComplete,
    UploadCreate,
    UploadCreated,
    UploadFileOut,
    VersionDetail,
)
from lorahouse.schemas.admin import (
    AuditEntryOut,
    AuditPage,
    AuditQuery,
    ReviewQueueItem,
    ReviewQueueResponse,
    ValidationSummary,
)
from lorahouse.schemas.common import ValidationIssue
from lorahouse.services import validators as v
from lorahouse.vocab import SPDX_LICENSES
from lorahouse.worker import queue
from lorahouse.worker.registry import PermanentJobError, handler

try:
    from lorahouse.services.embeddings import EMBED_CARD_KIND
except ImportError:
    EMBED_CARD_KIND = "embed_card"

log = structlog.get_logger(__name__)

INGEST_REGISTER = JobKind.ingest_register.value
INGEST_UPLOAD = JobKind.ingest_upload.value
UPLOAD_CLEANUP = "upload_cleanup"
UPLOAD_TTL = timedelta(hours=24)
MAX_OPEN_UPLOADS = 5
SMALL_FILE_MAX = 64 * 1024
HF_TIMEOUT = 30.0
_REVISION = re.compile(r"^[\w.\-/]{1,255}$")


@lru_cache(maxsize=8)
def _alias_file(path: str) -> dict[str, str]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    out: dict[str, str] = {}
    for key, value in data.items():
        for alias in value if isinstance(value, list) else [key]:
            out[str(alias).lower()] = str(key) if isinstance(value, list) else str(value)
    return out


def base_model_aliases(settings: Settings) -> dict[str, str]:
    """``LH_BASE_MODEL_ALIASES`` as ``{alias_lowercase: canonical}`` (``alias: canonical`` or ``canonical: [aliases]``)."""
    return _alias_file(settings.base_model_aliases) if settings.base_model_aliases else {}


@dataclass
class Artifact:
    """What validation needs to know about an adapter folder.

    Attributes:
        filenames: Files directly inside the adapter (sub)folder.
        config_raw: ``adapter_config.json`` bytes, if present.
        header_prefix: First 8 bytes of ``adapter_model.safetensors``, if present.
        header_raw: The JSON header bytes, if the prefix was readable.
        size_bytes: Size of the weights file.
        sha256: sha256 of the weights file.
        hf_license: ``license`` from the HF card, if any.
        added_tokens_raw: ``added_tokens.json`` bytes, if present (register path only).
    """

    filenames: list[str]
    config_raw: bytes | None = None
    header_prefix: bytes | None = None
    header_raw: bytes | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    hf_license: Any = None
    added_tokens_raw: bytes | None = None


@dataclass
class ArtifactResult:
    """Validation outcome: findings plus the ``adapter_versions`` column values."""

    findings: list[v.Finding] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """No error findings."""
        return not v.has_errors(self.findings)


def validate_artifact(
    art: Artifact,
    *,
    declared_base_model: str,
    license: str | None,
    settings: Settings,
    source: Literal["register", "upload"],
) -> ArtifactResult:
    """Run every §6.1–§6.3 validator over an artifact.

    Args:
        art: Fetched or staged artifact.
        declared_base_model: The adapter's ``base_model``.
        license: The listing license, compared with the HF card license.
        settings: Settings (limits, base models, aliases).
        source: ``register`` or ``upload``.

    Returns:
        The result.
    """
    res = ArtifactResult()
    tokens_are_base = False
    if source == "register" and art.added_tokens_raw is not None:
        base_tokens = base_added_tokens(settings.hf_endpoint, declared_base_model)
        tokens_are_base = base_tokens is not None and v.added_tokens_match_base(art.added_tokens_raw, base_tokens)
    res.findings += v.check_files(art.filenames, source=source, added_tokens_are_base=tokens_are_base)
    cfg, cfg_findings = v.parse_config(art.config_raw)
    res.findings += cfg_findings
    if cfg is not None:
        res.findings += v.check_config(cfg, max_rank=settings.max_rank)
        res.fields.update(v.config_fields(cfg), config_json=cfg)
    res.findings += v.check_base_model(
        cfg.get("base_model_name_or_path") if cfg else None,
        declared_base_model,
        supported=settings.base_models,
        aliases=base_model_aliases(settings),
    )
    if art.header_prefix is not None:
        try:
            n = v.header_length(art.header_prefix)
            header = v.parse_header(art.header_raw or b"", n)
        except v.SafetensorsError as exc:
            res.findings.append(v.error("safetensors_invalid", f"Invalid safetensors header: {exc}"))
        else:
            summary, st_findings = v.check_safetensors(header, header_len=n, file_size=art.size_bytes, config=cfg)
            res.findings += st_findings
            res.fields.update(
                tensor_count=summary.tensor_count,
                dtype=Dtype(summary.dtype) if summary.dtype else None,
                has_non_lora_tensors=summary.has_non_lora_tensors,
            )
    res.findings += v.check_size(art.size_bytes, max_bytes=settings.max_adapter_bytes)
    if art.hf_license and license:
        res.findings += [f for f in v.check_license(license, hf_license=art.hf_license)[1] if f.code == "license_mismatch_hf"]
    res.fields.update(safetensors_sha256=art.sha256, size_bytes=art.size_bytes)
    return res


@lru_cache(maxsize=32)
def base_added_tokens(hf_endpoint: str, base_model: str) -> dict[str, int] | None:
    """The base model's added/special tokens from its ``tokenizer_config.json``, cached per process.

    Args:
        hf_endpoint: HF endpoint.
        base_model: Base model repo id.

    Returns:
        ``{token: id}``, or None when the config cannot be read (the strict rule then applies).
    """
    url = f"{hf_endpoint.rstrip('/')}/{base_model}/resolve/main/tokenizer_config.json"
    try:
        cfg = json.loads(read_range(url, 0, 2 * 1024 * 1024))
    except (HfHubHTTPError, httpx2.HTTPError, ValueError, UnicodeDecodeError) as exc:
        log.warning("ingest.base_tokens_unavailable", base_model=base_model, error=type(exc).__name__)
        return None
    decoder = cfg.get("added_tokens_decoder") if isinstance(cfg, dict) else None
    if not isinstance(decoder, dict):
        return None
    return {d["content"]: int(i) for i, d in decoder.items() if isinstance(d, dict) and "content" in d}


def _hf_api(settings: Settings, token: str | None = None) -> HfApi:
    return HfApi(endpoint=settings.hf_endpoint, token=token or False)


def _file_url(settings: Settings, repo_id: str, revision: str, path: str) -> str:
    return f"{settings.hf_endpoint.rstrip('/')}/{repo_id}/resolve/{revision}/{path}"


def read_range(url: str, start: int, length: int) -> bytes:
    """Read ``length`` bytes at ``start`` with an HTTP range request (stops early if the server ignores ranges).

    Args:
        url: File URL.
        start: First byte.
        length: Number of bytes.

    Returns:
        Up to ``length`` bytes (fewer when the file is shorter).

    Raises:
        HfHubHTTPError: On HTTP errors.
    """
    headers = {**build_hf_headers(token=False), "Range": f"bytes={start}-{start + length - 1}"}
    with get_session().stream("GET", url, headers=headers, timeout=HF_TIMEOUT) as resp:
        if resp.status_code >= 400:
            resp.read()
            hf_raise_for_status(resp)
        skip = 0 if resp.status_code == 206 else start
        buf = bytearray()
        for chunk in resp.iter_bytes():
            buf += chunk
            if len(buf) >= skip + length:
                break
    return bytes(buf[skip : skip + length])


def resolve_revision(settings: Settings, repo_id: str, revision: str) -> str:
    """Resolve a branch, tag or SHA of a public, ungated repo to a commit SHA.

    Args:
        settings: Settings.
        repo_id: HF repo id.
        revision: Requested revision.

    Returns:
        The 40-hex commit SHA.

    Raises:
        APIError: 424 ``hf_upstream_error`` if the repo or revision is missing, private or gated.
    """
    try:
        info = _hf_api(settings).model_info(repo_id, revision=revision, timeout=HF_TIMEOUT)
    except (RepositoryNotFoundError, RevisionNotFoundError, HfHubHTTPError, httpx2.HTTPError) as exc:
        raise APIError(424, "hf_upstream_error", f"Cannot read {repo_id}@{revision} on Hugging Face", {
            "repo": repo_id, "revision": revision, "reason": type(exc).__name__,
        }) from exc  # fmt: skip
    if info.private or info.gated:
        raise APIError(424, "hf_upstream_error", f"{repo_id} is private or gated; only public repos can be registered", {
            "repo": repo_id, "private": bool(info.private), "gated": info.gated,
        })  # fmt: skip
    if not info.sha or not re.fullmatch(r"[0-9a-f]{40}", info.sha):
        raise APIError(424, "hf_upstream_error", "Hugging Face returned no commit SHA", {"repo": repo_id})
    return info.sha


def fetch_hf_artifact(settings: Settings, repo_id: str, sha: str, subfolder: str | None) -> Artifact:
    """Fetch file metadata, the config and the safetensors header of a pinned HF folder.

    Uses ``model_info(files_metadata=True)`` for LFS sha256 and size, then two
    range reads (``bytes=0-7`` and the header). For a subfolder, the license is
    read from the subfolder's own ``README.md`` front matter when it declares one,
    falling back to the repo card.

    Args:
        settings: Settings.
        repo_id: HF repo id.
        sha: Pinned commit SHA.
        subfolder: Adapter subfolder, if any.

    Returns:
        The artifact.
    """
    info = _hf_api(settings).model_info(repo_id, revision=sha, files_metadata=True, timeout=HF_TIMEOUT)
    prefix = f"{subfolder.strip('/')}/" if subfolder else ""
    siblings = {s.rfilename[len(prefix) :]: s for s in info.siblings or [] if s.rfilename.startswith(prefix)}
    card = info.card_data.to_dict() if info.card_data is not None else {}
    art = Artifact(filenames=sorted(siblings), hf_license=card.get("license"))
    if prefix and v.README_FILE in siblings:
        readme = read_range(_file_url(settings, repo_id, sha, prefix + v.README_FILE), 0, SMALL_FILE_MAX)
        art.hf_license = _readme_license(readme) or art.hf_license
    if v.CONFIG_FILE in siblings:
        art.config_raw = read_range(_file_url(settings, repo_id, sha, prefix + v.CONFIG_FILE), 0, v.MAX_CONFIG_BYTES + 1)
    if "added_tokens.json" in siblings:
        art.added_tokens_raw = read_range(_file_url(settings, repo_id, sha, prefix + "added_tokens.json"), 0, SMALL_FILE_MAX)
    weights = siblings.get(v.WEIGHTS_FILE)
    if weights is not None:
        url = _file_url(settings, repo_id, sha, prefix + v.WEIGHTS_FILE)
        art.size_bytes = weights.lfs.size if weights.lfs else weights.size
        art.sha256 = weights.lfs.sha256 if weights.lfs else None
        art.header_prefix = read_range(url, 0, 8)
        try:
            art.header_raw = read_range(url, 8, v.header_length(art.header_prefix))
        except v.SafetensorsError:
            art.header_raw = None
        if art.sha256 is None and art.size_bytes is not None and art.size_bytes <= v.MAX_HEADER_BYTES:
            art.sha256 = hashlib.sha256(read_range(url, 0, art.size_bytes)).hexdigest()
    return art


def staged_artifact(directory: Path, files: list[dict[str, Any]]) -> Artifact:
    """Build an artifact from staged upload files.

    Args:
        directory: The upload session directory.
        files: ``upload_sessions.files`` entries (name, size, sha256).

    Returns:
        The artifact.
    """
    by_name = {f["name"]: f for f in files}
    art = Artifact(filenames=sorted(by_name))
    if v.CONFIG_FILE in by_name:
        art.config_raw = (directory / v.CONFIG_FILE).read_bytes()[: v.MAX_CONFIG_BYTES + 1]
    if v.README_FILE in by_name:
        art.hf_license = _readme_license((directory / v.README_FILE).read_bytes())
    weights = by_name.get(v.WEIGHTS_FILE)
    if weights is not None:
        path = directory / v.WEIGHTS_FILE
        art.size_bytes = path.stat().st_size
        art.sha256 = weights["sha256"]
        with path.open("rb") as fh:
            art.header_prefix = fh.read(8)
            try:
                art.header_raw = fh.read(v.header_length(art.header_prefix))
            except v.SafetensorsError:
                art.header_raw = None
    return art


def _readme_license(raw: bytes) -> Any:
    text = raw.decode("utf-8", errors="replace")
    match = re.match(r"^---\s*\n(.*?)\n---", text, re.DOTALL)
    if not match:
        return None
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        return None
    return meta.get("license") if isinstance(meta, dict) else None


def _listing_values(body: AdapterMetadata) -> dict[str, Any]:
    card = body.card
    return {
        "description": body.description,
        "task": body.task,
        "domains": body.domains,
        "tags": body.tags,
        "languages": body.languages,
        "license": body.license,
        "upstream_author": body.upstream_author,
        "paper_url": body.paper_url,
        "training_datasets": body.training_datasets,
        "training_method": body.training_method,
        "card_capability_summary": card.capability_summary,
        "card_use_when": card.use_when,
        "card_avoid_when": card.avoid_when,
        "card_example_inputs": card.example_inputs,
        "card_output_format": card.output_format,
        "card_invocation_mode": card.invocation_mode,
        "card_prompt_template": card.prompt_template,
        "card_system_prompt": card.system_prompt,
        "release_notes": body.release_notes,
    }


def _unprocessable(findings: list[v.Finding], message: str = "Validation failed") -> APIError:
    return APIError(422, "validation_failed", message, {"report": v.report(findings)})


def _check_namespace(principal: Principal, namespace: str, repo_id: str) -> None:
    user = principal.user
    if namespace == "curated":
        if not principal.is_curator:
            raise forbidden("namespace_forbidden", "Only curators may publish under 'curated'", {"namespace": namespace})
        return
    if namespace != user.hf_username:
        raise forbidden("namespace_forbidden", f"You may only publish under '{user.hf_username}'", {"namespace": namespace})
    owner = repo_id.split("/", 1)[0]
    if owner != user.hf_username and owner not in (user.hf_orgs or []):
        raise forbidden(
            "namespace_forbidden",
            f"Repo owner '{owner}' is neither you nor one of your HF organisations",
            {"repo_owner": owner},
        )


def _check_subfolder(subfolder: str | None) -> str | None:
    if subfolder is None or subfolder.strip("/") == "":
        return None
    if subfolder.startswith("/") or ".." in subfolder.split("/") or "\\" in subfolder or len(subfolder) > 200:
        raise APIError(422, "validation_failed", "subfolder must be relative, without '..'", {"field": "subfolder"})
    return subfolder.strip("/")


def _prepare_listing(
    session: Session, principal: Principal, body: AdapterMetadata, repo_id: str
) -> tuple[Adapter, bool, dict[str, Any]]:
    """Validate metadata and find or create the adapter row (not yet flushed if new).

    Returns:
        ``(adapter, is_new, clean_values)``.
    """
    namespace = body.namespace or principal.user.hf_username
    _check_namespace(principal, namespace, repo_id)
    clean, findings, flags = v.validate_listing(_listing_values(body), curated=namespace == "curated")
    if v.has_errors(findings):
        raise _unprocessable(findings, "Listing metadata failed validation")
    adapter = session.scalar(
        select(Adapter).where(Adapter.namespace == namespace, Adapter.name == body.name).with_for_update()
    )
    if adapter is not None:
        ensure_owner(principal, adapter.owner_id)
        if adapter.base_model != body.base_model:
            raise APIError(422, "immutable_field", "base_model is fixed for every version", {
                "field": "base_model", "current": adapter.base_model,
            })  # fmt: skip
        return adapter, False, clean
    terms = SPDX_LICENSES[clean["license"]]
    listing = {k: val for k, val in clean.items() if k != "release_notes"}
    adapter = Adapter(
        namespace=namespace,
        name=body.name,
        owner_id=principal.user.id,
        status=AdapterStatus.pending_review,
        base_model=body.base_model,
        license_commercial=terms.commercial,
        license_derivatives=terms.derivatives,
        license_attribution=terms.attribution,
        injection_flags=flags or None,
        **listing,
    )
    session.add(adapter)
    return adapter, True, clean


def _new_version(
    session: Session,
    adapter: Adapter,
    principal: Principal,
    *,
    source: IngestSource,
    repo_id: str,
    subfolder: str | None,
    requested_revision: str | None,
    hf_revision: str | None,
    release_notes: str | None,
) -> AdapterVersion:
    session.flush()
    number = (session.scalar(select(func.max(AdapterVersion.version)).where(AdapterVersion.adapter_id == adapter.id)) or 0) + 1
    version = AdapterVersion(
        adapter_id=adapter.id,
        version=number,
        status=VersionStatus.validating,
        ingest_source=source,
        hf_repo_id=repo_id,
        hf_subfolder=subfolder,
        requested_revision=requested_revision,
        hf_revision=hf_revision,
        release_notes=release_notes,
        created_by=principal.user.id,
    )
    session.add(version)
    try:
        with session.begin_nested():
            session.flush()
    except IntegrityError as exc:
        raise APIError(409, "conflict", "Concurrent registration; retry", {"ref": adapter.ref}) from exc
    return version


def register(
    session: Session, principal: Principal, body: AdapterRegister, settings: Settings, request: Request | None = None
) -> RegisterAccepted:
    """``POST /v1/adapters``: resolve the SHA, create the adapter/version and enqueue ``ingest_register``.

    Args:
        session: Open session.
        principal: Caller (scope ``write``).
        body: Request body.
        settings: Settings.
        request: Current request, for the audit row.

    Returns:
        The 202 body.

    Raises:
        APIError: 403 ``namespace_forbidden``/``not_owner``, 409 ``already_registered``,
            422 ``validation_failed``/``immutable_field``, 424 ``hf_upstream_error``.
    """
    subfolder = _check_subfolder(body.subfolder)
    if not _REVISION.match(body.revision) or ".." in body.revision:
        raise APIError(422, "validation_failed", "Invalid revision", {"field": "revision"})
    adapter, is_new, clean = _prepare_listing(session, principal, body, body.hf_repo_id)
    sha = resolve_revision(settings, body.hf_repo_id, body.revision)
    existing = session.execute(
        select(Adapter.namespace, Adapter.name, AdapterVersion.version)
        .join(AdapterVersion, AdapterVersion.adapter_id == Adapter.id)
        .where(
            AdapterVersion.hf_repo_id == body.hf_repo_id,
            AdapterVersion.hf_revision == sha,
            func.coalesce(AdapterVersion.hf_subfolder, "") == (subfolder or ""),
        )
    ).first()
    if existing is not None:
        ref = f"{existing.namespace}/{existing.name}@{existing.version}"
        raise APIError(409, "already_registered", f"This artifact is already registered as {ref}", {"ref": ref})
    version = _new_version(
        session, adapter, principal, source=IngestSource.register, repo_id=body.hf_repo_id, subfolder=subfolder,
        requested_revision=body.revision, hf_revision=sha, release_notes=clean.get("release_notes"),
    )  # fmt: skip
    job = queue.enqueue(session, INGEST_REGISTER, {"version_id": str(version.id)})
    ref = f"{adapter.ref}@{version.version}"
    audit.record(
        session, "adapter.register", principal=principal, target_type="adapter", target_id=adapter.id, request=request,
        details={"ref": ref, "hf_repo_id": body.hf_repo_id, "revision": sha, "subfolder": subfolder, "new": is_new,
                 "injection_flags": sorted(adapter.injection_flags or {})},
    )  # fmt: skip
    return RegisterAccepted(ref=ref, version_status=VersionStatus.validating.value, job_id=job.id)


def _apply_result(session: Session, version: AdapterVersion, result: ArtifactResult) -> None:
    for key, value in result.fields.items():
        if hasattr(AdapterVersion, key):
            setattr(version, key, value)
    version.validation_report = v.report(result.findings)
    version.status = VersionStatus.valid if result.valid else VersionStatus.invalid
    session.flush()


def _mark_invalid(session: Session, version: AdapterVersion, finding: v.Finding) -> None:
    version.validation_report = [*(version.validation_report or []), finding.to_dict()]
    version.status = VersionStatus.invalid
    session.flush()


def _after_validation(session: Session, version: AdapterVersion) -> None:
    """Advance the adapter after a version was validated; enqueue the card embedding when valid."""
    adapter = session.get(Adapter, version.adapter_id)
    assert adapter is not None
    audit.record(
        session, "adapter_version.validated", actor_type=ActorType.system, target_type="adapter_version",
        target_id=version.id, details={"ref": f"{adapter.ref}@{version.version}", "status": version.status.value,
                                       "errors": [f["code"] for f in version.validation_report if f["level"] == "error"]},
    )  # fmt: skip
    if version.status != VersionStatus.valid:
        return
    latest = session.get(AdapterVersion, adapter.latest_version_id) if adapter.latest_version_id else None
    if latest is None or latest.version < version.version:
        adapter.latest_version_id = version.id
    if adapter.status in (AdapterStatus.pending_review, AdapterStatus.rejected):
        owner = session.get(User, adapter.owner_id)
        trusted = owner is not None and owner.trusted_publisher
        adapter.status = AdapterStatus.listed if trusted and not adapter.injection_flags else AdapterStatus.pending_review
    session.flush()
    queue.enqueue(session, EMBED_CARD_KIND, {"adapter_id": str(adapter.id), "version_id": str(version.id)})


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, RepositoryNotFoundError | RevisionNotFoundError | GatedRepoError):
        return False
    if isinstance(exc, HfHubHTTPError):
        status = exc.response.status_code if exc.response is not None else 500
        return status >= 500 or status in (408, 429)
    return isinstance(exc, httpx2.HTTPError | OSError)


def _load_version(session: Session, job: Job) -> AdapterVersion:
    try:
        version_id = uuid.UUID(str(job.payload["version_id"]))
    except (KeyError, ValueError) as exc:
        raise PermanentJobError("payload needs version_id") from exc
    version = session.get(AdapterVersion, version_id, with_for_update=True)
    if version is None:
        raise PermanentJobError(f"version {version_id} not found")
    return version


@handler(INGEST_REGISTER)
def handle_ingest_register(session: Session, job: Job) -> None:
    """Validate a registered HF folder at its pinned SHA (spec §4.3 register steps 2–5).

    Args:
        session: Worker session (committed on return).
        job: Job with payload ``{"version_id"}``.

    Raises:
        Exception: Transient HF errors, to retry with backoff.
    """
    settings = get_settings()
    version = _load_version(session, job)
    if version.status != VersionStatus.validating:
        return
    adapter = session.get(Adapter, version.adapter_id)
    assert adapter is not None
    try:
        if version.hf_revision is None:
            version.hf_revision = resolve_revision(settings, version.hf_repo_id, version.requested_revision or "main")
        art = fetch_hf_artifact(settings, version.hf_repo_id, version.hf_revision, version.hf_subfolder)
    except APIError as exc:
        _mark_invalid(session, version, v.error("hf_upstream_error", exc.message))
        _after_validation(session, version)
        return
    except Exception as exc:
        if _is_transient(exc) and job.attempts < job.max_attempts:
            raise
        _mark_invalid(session, version, v.error("hf_upstream_error", f"Hugging Face error: {type(exc).__name__}: {exc}"[:500]))
        _after_validation(session, version)
        return
    result = validate_artifact(
        art, declared_base_model=adapter.base_model, license=adapter.license, settings=settings, source="register"
    )
    _apply_result(session, version, result)
    _after_validation(session, version)


def upload_dir(settings: Settings, upload_id: uuid.UUID) -> Path:
    """Staging directory of one upload session."""
    return Path(settings.upload_dir) / str(upload_id)


def model_card(adapter: Adapter, version: AdapterVersion) -> str:
    """Generate the README.md model card pushed with an upload.

    Args:
        adapter: Listing (sanitised card text).
        version: Version being pushed.

    Returns:
        Markdown with YAML front matter.
    """
    meta = {
        "base_model": adapter.base_model,
        "library_name": "peft",
        "license": adapter.license.lower() if adapter.license != "other" else "other",
        "pipeline_tag": "text-generation",
        "tags": ["lora", "peft", "lorahouse", adapter.task, *adapter.tags],
        "language": adapter.languages,
    }
    bullets = lambda items: "\n".join(f"- {i}" for i in items)  # noqa: E731
    examples = "\n\n".join(f"```text\n{e.replace('```', '')}\n```" for e in adapter.card_example_inputs)
    return (
        f"---\n{yaml.safe_dump(meta, sort_keys=False)}---\n\n"
        f"# {adapter.ref}\n\n{adapter.card_capability_summary}\n\n"
        f"Published through LoRA House as `{adapter.ref}@{version.version}`.\n\n"
        f"## Description\n\n{adapter.description}\n\n"
        f"## Use when\n\n{bullets(adapter.card_use_when)}\n\n"
        f"## Avoid when\n\n{bullets(adapter.card_avoid_when)}\n\n"
        f"## Example inputs\n\n{examples}\n\n"
        f"## Output format\n\n{adapter.card_output_format}\n"
    )


def push_to_hf(settings: Settings, token: str, upload: UploadSession, adapter: Adapter, version: AdapterVersion) -> str:
    """Create the repo if needed and commit the staged files plus a generated README.

    Args:
        settings: Settings.
        token: The user's decrypted HF token (kept only for this call).
        upload: Upload session.
        adapter: Listing.
        version: Version being pushed.

    Returns:
        The commit oid.
    """
    directory = upload_dir(settings, upload.id)
    prefix = f"{upload.subfolder.strip('/')}/" if upload.subfolder else ""
    api = _hf_api(settings, token)
    api.create_repo(upload.target_repo, private=upload.private, exist_ok=True, repo_type="model")
    operations = [
        CommitOperationAdd(path_in_repo=prefix + name, path_or_fileobj=str(directory / name))
        for name in (v.CONFIG_FILE, v.WEIGHTS_FILE)
    ]
    operations.append(
        CommitOperationAdd(path_in_repo=prefix + v.README_FILE, path_or_fileobj=model_card(adapter, version).encode())
    )
    info = api.create_commit(
        upload.target_repo,
        operations=operations,
        commit_message=f"LoRA House upload {adapter.ref}@{version.version}",
        repo_type="model",
    )
    return info.oid


def _close_upload(settings: Settings, upload: UploadSession, status: UploadStatus) -> None:
    upload.status = status
    shutil.rmtree(upload_dir(settings, upload.id), ignore_errors=True)


@handler(INGEST_UPLOAD)
def handle_ingest_upload(session: Session, job: Job) -> None:
    """Re-validate staged files, push them to HF with the user's token and pin the commit (spec §4.3 upload).

    Args:
        session: Worker session.
        job: Job with payload ``{"version_id", "upload_id"}``.

    Raises:
        Exception: Transient HF errors, to retry with backoff.
    """
    settings = get_settings()
    version = _load_version(session, job)
    upload = session.get(UploadSession, uuid.UUID(str(job.payload.get("upload_id"))), with_for_update=True)
    if upload is None:
        raise PermanentJobError("upload session not found")
    if version.status != VersionStatus.validating:
        return
    adapter = session.get(Adapter, version.adapter_id)
    owner = session.get(User, upload.user_id)
    assert adapter is not None and owner is not None
    directory = upload_dir(settings, upload.id)
    if not directory.is_dir():
        _mark_invalid(session, version, v.error("upload_missing", "Staged files are gone (expired or aborted)"))
        _close_upload(settings, upload, UploadStatus.aborted)
        _after_validation(session, version)
        return
    result = validate_artifact(
        staged_artifact(directory, upload.files),
        declared_base_model=adapter.base_model, license=adapter.license, settings=settings, source="upload",
    )  # fmt: skip
    if not result.valid:
        _apply_result(session, version, result)
        _close_upload(settings, upload, UploadStatus.aborted)
        _after_validation(session, version)
        return
    if owner.hf_token_enc is None:
        _mark_invalid(session, version, v.error("hf_write_not_granted", "The stored HF write token was revoked"))
        _close_upload(settings, upload, UploadStatus.aborted)
        _after_validation(session, version)
        return
    try:
        token = TokenCipher.from_settings(settings).decrypt(owner.hf_token_enc)
        oid = push_to_hf(settings, token, upload, adapter, version)
    except Exception as exc:
        if _is_transient(exc) and job.attempts < job.max_attempts:
            raise
        _mark_invalid(session, version, v.error("hf_upstream_error", f"HF push failed: {type(exc).__name__}"))
        _close_upload(settings, upload, UploadStatus.aborted)
        _after_validation(session, version)
        return
    _apply_result(session, version, result)
    version.hf_revision = oid
    session.flush()
    audit.record(
        session, "adapter.hf_push", actor_type=ActorType.system, actor_user_id=owner.id, target_type="adapter_version",
        target_id=version.id, details={"repo": upload.target_repo, "commit": oid, "ref": f"{adapter.ref}@{version.version}"},
    )  # fmt: skip
    _close_upload(settings, upload, UploadStatus.completed)
    _after_validation(session, version)


@handler(UPLOAD_CLEANUP)
def handle_upload_cleanup(session: Session, job: Job) -> None:
    """Expire an upload session left open past its TTL and delete its staged files.

    Args:
        session: Worker session.
        job: Job with payload ``{"upload_id"}``.
    """
    settings = get_settings()
    upload = session.get(UploadSession, uuid.UUID(str(job.payload.get("upload_id"))), with_for_update=True)
    if upload is None:
        return
    if upload.status in (UploadStatus.open, UploadStatus.expired):
        _close_upload(settings, upload, UploadStatus.expired)
    elif upload.status != UploadStatus.completing:
        shutil.rmtree(upload_dir(settings, upload.id), ignore_errors=True)


def get_adapter_row(session: Session, ns: str, name: str, *, for_update: bool = False) -> Adapter:
    """Load an adapter by ``ns/name``.

    Raises:
        APIError: 404.
    """
    stmt = select(Adapter).where(Adapter.namespace == ns, Adapter.name == name)
    adapter = session.scalar(stmt.with_for_update() if for_update else stmt)
    if adapter is None:
        raise not_found(f"Adapter {ns}/{name}")
    return adapter


def _visible(adapter: Adapter, principal: Principal | None) -> bool:
    if adapter.status in (AdapterStatus.listed, AdapterStatus.unlisted):
        return True
    return principal is not None and principal.can_manage(adapter.owner_id)


def _delta(e: EvalResult) -> float | None:
    if e.base_value is None:
        return None
    return round(e.value - e.base_value if e.higher_is_better else e.base_value - e.value, 10)


def patch(
    session: Session, principal: Principal, ns: str, name: str, body: AdapterPatch, request: Request | None = None
) -> Adapter:
    """``PATCH /v1/adapters/{ns}/{name}``: edit mutable fields, bump ``card_revision``, re-flag and re-embed.

    Returns:
        The updated adapter.

    Raises:
        APIError: 404, 403 ``not_owner``, 422 ``immutable_field``/``validation_failed``.
    """
    adapter = get_adapter_row(session, ns, name, for_update=True)
    ensure_owner(principal, adapter.owner_id)
    for fixed in ("base_model", "task"):
        value = getattr(body, fixed)
        if value is not None and value != getattr(adapter, fixed):
            raise APIError(422, "immutable_field", f"{fixed} cannot be changed", {"field": fixed})
    meta: dict[str, Any] = {
        k: val
        for k, val in body.model_dump(exclude_unset=True).items()
        if k not in ("card", "base_model", "task") and val is not None
    }
    for k in ("paper_url", "upstream_author"):
        if k in body.model_fields_set and getattr(body, k) is None:
            meta[k] = None
    if body.card is not None:
        meta.update(
            card_capability_summary=body.card.capability_summary,
            card_use_when=body.card.use_when,
            card_avoid_when=body.card.avoid_when,
            card_example_inputs=body.card.example_inputs,
            card_output_format=body.card.output_format,
            card_invocation_mode=body.card.invocation_mode,
            card_prompt_template=body.card.prompt_template,
            card_system_prompt=body.card.system_prompt,
        )
    if not meta:
        return adapter
    clean, findings, new_flags = v.validate_listing(meta, partial=True, curated=adapter.namespace == "curated")
    if v.has_errors(findings):
        raise _unprocessable(findings, "Listing metadata failed validation")
    for key, value in clean.items():
        if key == "card_invocation_mode":
            value = InvocationMode(value)
        setattr(adapter, key, value)
    if "license" in clean:
        terms = SPDX_LICENSES[clean["license"]]
        adapter.license_commercial, adapter.license_derivatives, adapter.license_attribution = terms
    kept = {k: hits for k, hits in (adapter.injection_flags or {}).items() if k.split("[")[0] not in meta}
    flags = {**kept, **new_flags}
    adapter.injection_flags = flags or None
    if flags and adapter.status == AdapterStatus.listed:
        adapter.status = AdapterStatus.pending_review
    adapter.card_revision += 1
    session.flush()
    if adapter.latest_version_id is not None:
        queue.enqueue(session, EMBED_CARD_KIND, {"adapter_id": str(adapter.id), "version_id": str(adapter.latest_version_id)})
    audit.record(
        session, "adapter.update", principal=principal, target_type="adapter", target_id=adapter.id, request=request,
        details={"ref": adapter.ref, "fields": sorted(meta), "card_revision": adapter.card_revision,
                 "injection_flags": sorted(flags)},
    )  # fmt: skip
    return adapter


def _pools_with(adapter_id: uuid.UUID) -> Any:
    return (
        select(PoolMember.pool_id)
        .join(AdapterVersion, AdapterVersion.id == PoolMember.adapter_version_id)
        .where(AdapterVersion.adapter_id == adapter_id)
        .distinct()
    )


def unlist(
    session: Session, principal: Principal, ns: str, name: str, reason: str | None, request: Request | None = None
) -> UnlistResponse:
    """``DELETE /v1/adapters/{ns}/{name}``: soft delete; HF is never called. Idempotent.

    Raises:
        APIError: 404, 403 ``not_owner``.
    """
    adapter = get_adapter_row(session, ns, name, for_update=True)
    ensure_owner(principal, adapter.owner_id)
    pool_ids = session.scalars(_pools_with(adapter.id)).all()
    if adapter.status != AdapterStatus.unlisted:
        adapter.pre_unlist_status = adapter.status.value
        adapter.status = AdapterStatus.unlisted
        adapter.unlisted_at = datetime.now(UTC)
        adapter.unlisted_by = principal.user.id
        adapter.unlist_reason = v.sanitise(reason)[:500] if reason else None
        if pool_ids:
            session.execute(update(Pool).where(Pool.id.in_(pool_ids)).values(has_unlisted_members=True))
        audit.record(
            session, "adapter.unlist", principal=principal, target_type="adapter", target_id=adapter.id, request=request,
            details={"ref": adapter.ref, "reason": adapter.unlist_reason, "affected_pools": len(pool_ids)},
        )  # fmt: skip
    session.flush()
    return UnlistResponse(ref=adapter.ref, affected_pools=len(pool_ids))


def restore(session: Session, principal: Principal, ns: str, name: str, request: Request | None = None) -> str:
    """``POST …/restore``: return to the pre-unlist status (``pending_review`` if injection flags are present).

    Returns:
        The new status.

    Raises:
        APIError: 404, 403 ``not_owner``, 409 ``not_unlisted``.
    """
    adapter = get_adapter_row(session, ns, name, for_update=True)
    ensure_owner(principal, adapter.owner_id)
    if adapter.status != AdapterStatus.unlisted:
        raise APIError(409, "not_unlisted", f"{adapter.ref} is not unlisted", {"status": adapter.status.value})
    previous = AdapterStatus(adapter.pre_unlist_status or AdapterStatus.listed.value)
    if previous == AdapterStatus.listed and adapter.injection_flags:
        previous = AdapterStatus.pending_review
    adapter.status = previous
    adapter.pre_unlist_status = None
    adapter.unlisted_at = adapter.unlisted_by = adapter.unlist_reason = None
    session.flush()
    member_adapter = aliased(Adapter)
    still_unlisted = exists(
        select(PoolMember.pool_id)
        .join(AdapterVersion, AdapterVersion.id == PoolMember.adapter_version_id)
        .join(member_adapter, member_adapter.id == AdapterVersion.adapter_id)
        .where(PoolMember.pool_id == Pool.id, member_adapter.status == AdapterStatus.unlisted)
    )
    session.execute(
        update(Pool)
        .where(Pool.id.in_(_pools_with(adapter.id)))
        .values(has_unlisted_members=still_unlisted)
        .execution_options(synchronize_session=False)
    )
    audit.record(
        session, "adapter.restore", principal=principal, target_type="adapter", target_id=adapter.id, request=request,
        details={"ref": adapter.ref, "status": adapter.status.value},
    )  # fmt: skip
    return adapter.status.value


def _version_row(session: Session, adapter: Adapter, v_ref: str) -> AdapterVersion:
    if v_ref == "latest":
        version = session.get(AdapterVersion, adapter.latest_version_id) if adapter.latest_version_id else None
    elif v_ref.isdigit():
        version = session.scalar(
            select(AdapterVersion).where(AdapterVersion.adapter_id == adapter.id, AdapterVersion.version == int(v_ref))
        )
    else:
        raise APIError(400, "invalid_request", "Version must be an integer or 'latest'", {"v": v_ref})
    if version is None:
        raise not_found(f"Version {adapter.ref}@{v_ref}")
    return version


def _eval_out(e: EvalResult) -> EvalOut:
    return EvalOut.model_validate(e, from_attributes=True).model_copy(update={"delta_vs_base": _delta(e), "source": e.source.value})


def version_detail(session: Session, principal: Principal | None, ns: str, name: str, v_ref: str) -> VersionDetail:
    """``GET …/versions/{v}``: version fields, report, evals and download block.

    Raises:
        APIError: 404 (also for pending/rejected adapters the caller may not see), 400.
    """
    adapter = get_adapter_row(session, ns, name)
    if not _visible(adapter, principal):
        raise not_found(f"Adapter {ns}/{name}")
    ver = _version_row(session, adapter, v_ref)
    evals = session.scalars(
        select(EvalResult).where(EvalResult.adapter_version_id == ver.id).order_by(EvalResult.created_at)
    ).all()
    download = None
    if ver.hf_revision and ver.status == VersionStatus.valid:
        prefix = f"{ver.hf_subfolder}/" if ver.hf_subfolder else ""
        include = f" --include '{prefix}*'" if prefix else f" --include '{v.CONFIG_FILE}' --include '{v.WEIGHTS_FILE}'"
        download = DownloadBlock(
            hf_repo_id=ver.hf_repo_id,
            revision=ver.hf_revision,
            subfolder=ver.hf_subfolder,
            files=[
                DownloadFile(path=prefix + v.CONFIG_FILE),
                DownloadFile(path=prefix + v.WEIGHTS_FILE, sha256=ver.safetensors_sha256, size=ver.size_bytes),
            ],
            snippet=f"huggingface-cli download {ver.hf_repo_id} --revision {ver.hf_revision}{include}",
        )
    return VersionDetail(
        ref=f"{adapter.ref}@{ver.version}",
        version=ver.version,
        status=ver.status.value,
        ingest_source=ver.ingest_source.value,
        hf_repo_id=ver.hf_repo_id,
        hf_revision=ver.hf_revision,
        hf_subfolder=ver.hf_subfolder,
        peft_type=ver.peft_type,
        r=ver.r,
        lora_alpha=float(ver.lora_alpha) if ver.lora_alpha is not None else None,
        target_modules=ver.target_modules,
        task_type=ver.task_type,
        base_model_name_or_path=ver.base_model_name_or_path,
        base_revision=ver.base_revision,
        use_dora=ver.use_dora,
        use_rslora=ver.use_rslora,
        bias=ver.bias,
        modules_to_save=ver.modules_to_save,
        rank_pattern_present=ver.rank_pattern_present,
        alpha_pattern_present=ver.alpha_pattern_present,
        safetensors_sha256=ver.safetensors_sha256,
        size_bytes=ver.size_bytes,
        tensor_count=ver.tensor_count,
        dtype=ver.dtype.value if ver.dtype else None,
        has_non_lora_tensors=ver.has_non_lora_tensors,
        config_json=ver.config_json,
        validation_report=[ValidationIssue.model_validate(f) for f in ver.validation_report or []],
        release_notes=ver.release_notes,
        created_at=ver.created_at,
        evals=[_eval_out(e) for e in evals],
        download=download,
    )


def add_eval(
    session: Session, principal: Principal, ns: str, name: str, v_ref: str, body: EvalIn, request: Request | None = None
) -> EvalCreated:
    """``POST …/versions/{v}/evals``: attach a self-reported eval.

    Raises:
        APIError: 404, 403 ``not_owner``, 422 ``value_out_of_range``/``primary_exists``/``version_not_valid``/``invalid_url``.
    """
    adapter = get_adapter_row(session, ns, name)
    ensure_owner(principal, adapter.owner_id)
    ver = _version_row(session, adapter, v_ref)
    if ver.status != VersionStatus.valid:
        raise APIError(422, "version_not_valid", "Evals can only be attached to valid versions", {"status": ver.status.value})
    if not body.value_min < body.value_max or not body.value_min <= body.value <= body.value_max:
        raise APIError(422, "value_out_of_range", "value must lie in [value_min, value_max]", {
            "value": body.value, "value_min": body.value_min, "value_max": body.value_max,
        })  # fmt: skip
    if body.base_value is not None and not body.value_min <= body.base_value <= body.value_max:
        raise APIError(422, "value_out_of_range", "base_value must lie in [value_min, value_max]", {"base_value": body.base_value})
    if body.evidence_url and not re.match(r"^https://\S+$", body.evidence_url):
        raise APIError(422, "invalid_url", "evidence_url must be an https URL", {"field": "evidence_url"})
    if body.is_primary and session.scalar(
        select(EvalResult.id).where(EvalResult.adapter_version_id == ver.id, EvalResult.is_primary)
    ):
        raise APIError(422, "primary_exists", "This version already has a primary eval")
    texts = {k: v.sanitise(getattr(body, k)) for k in ("task", "dataset", "dataset_split", "metric", "harness") if getattr(body, k)}
    if not texts.get("task") or not texts.get("dataset") or not texts.get("metric"):
        raise APIError(422, "validation_failed", "task, dataset and metric must be non-empty after sanitisation")
    row = EvalResult(
        adapter_version_id=ver.id,
        value=body.value,
        higher_is_better=body.higher_is_better,
        value_min=body.value_min,
        value_max=body.value_max,
        base_value=body.base_value,
        n_samples=body.n_samples,
        evidence_url=body.evidence_url,
        is_primary=body.is_primary,
        created_by=principal.user.id,
        dataset_split=texts.get("dataset_split"),
        harness=texts.get("harness"),
        task=texts["task"],
        dataset=texts["dataset"],
        metric=texts["metric"],
    )
    session.add(row)
    session.flush()
    audit.record(
        session, "eval.create", principal=principal, target_type="eval", target_id=row.id, request=request,
        details={"ref": f"{adapter.ref}@{ver.version}", "metric": row.metric, "value": row.value, "primary": row.is_primary},
    )  # fmt: skip
    return EvalCreated(id=row.id, delta_vs_base=_delta(row))


def delete_eval(session: Session, principal: Principal, eval_id: uuid.UUID, request: Request | None = None) -> None:
    """``DELETE /v1/evals/{id}``.

    Raises:
        APIError: 404, 403 ``not_owner``.
    """
    row = session.get(EvalResult, eval_id)
    if row is None:
        raise not_found("Eval")
    ver = session.get(AdapterVersion, row.adapter_version_id)
    adapter = session.get(Adapter, ver.adapter_id) if ver else None
    assert adapter is not None and ver is not None
    ensure_owner(principal, adapter.owner_id)
    session.delete(row)
    session.flush()
    audit.record(
        session, "eval.delete", principal=principal, target_type="eval", target_id=eval_id, request=request,
        details={"ref": f"{adapter.ref}@{ver.version}"},
    )  # fmt: skip


def create_upload(
    session: Session, principal: Principal, body: UploadCreate, settings: Settings, request: Request | None = None
) -> UploadCreated:
    """``POST /v1/uploads``.

    Raises:
        APIError: 403 ``hf_write_not_granted``/``namespace_forbidden``, 422, 429 ``rate_limited``.
    """
    user = principal.user
    if not user.hf_write_access:
        raise forbidden("hf_write_not_granted", "Grant HF write access first (GET /auth/login?write=1)")
    owner = body.hf_repo_id.split("/", 1)[0]
    if owner != user.hf_username and owner not in (user.hf_orgs or []):
        raise forbidden("namespace_forbidden", f"You cannot push to '{owner}'", {"repo_owner": owner})
    subfolder = _check_subfolder(body.subfolder)
    now = datetime.now(UTC)
    open_count = session.scalar(
        select(func.count()).where(
            UploadSession.user_id == user.id,
            UploadSession.status.in_([UploadStatus.open, UploadStatus.completing]),
            UploadSession.expires_at > now,
        )
    )
    if (open_count or 0) >= MAX_OPEN_UPLOADS:
        raise APIError(429, "rate_limited", f"At most {MAX_OPEN_UPLOADS} concurrent upload sessions", headers={"Retry-After": "60"})
    upload = UploadSession(
        user_id=user.id, target_repo=body.hf_repo_id, subfolder=subfolder, private=body.private, files=[],
        status=UploadStatus.open, expires_at=now + UPLOAD_TTL,
    )  # fmt: skip
    session.add(upload)
    session.flush()
    upload_dir(settings, upload.id).mkdir(parents=True, exist_ok=False)
    queue.enqueue(session, UPLOAD_CLEANUP, {"upload_id": str(upload.id)}, run_after=upload.expires_at + timedelta(minutes=1))
    audit.record(
        session, "upload.create", principal=principal, target_type="upload", target_id=upload.id, request=request,
        details={"repo": body.hf_repo_id, "subfolder": subfolder, "private": body.private},
    )  # fmt: skip
    return UploadCreated(upload_id=upload.id, expires_at=upload.expires_at, max_bytes=settings.max_adapter_bytes)


def open_upload(session: Session, principal: Principal, upload_id: uuid.UUID, *, lock: bool = True) -> UploadSession:
    """Load the caller's upload session and require it to be open.

    Raises:
        APIError: 404 (missing or not the caller's), 409 ``upload_closed``.
    """
    stmt = select(UploadSession).where(UploadSession.id == upload_id)
    upload = session.scalar(stmt.with_for_update() if lock else stmt)
    if upload is None or upload.user_id != principal.user.id:
        raise not_found("Upload")
    if upload.status == UploadStatus.open and upload.expires_at <= datetime.now(UTC):
        upload.status = UploadStatus.expired
    if upload.status != UploadStatus.open:
        raise APIError(409, "upload_closed", f"Upload is {upload.status.value}", {"status": upload.status.value})
    return upload


def file_limit(filename: str, settings: Settings) -> int:
    """Byte limit of one upload file.

    Raises:
        APIError: 400 ``file_not_allowed``.
    """
    if filename not in v.UPLOAD_ALLOWED_FILES:
        raise APIError(400, "file_not_allowed", f"{filename} is not accepted", {"allowed": sorted(v.UPLOAD_ALLOWED_FILES)})
    return settings.max_adapter_bytes if filename == v.WEIGHTS_FILE else SMALL_FILE_MAX


def record_upload_file(
    session: Session,
    principal: Principal,
    upload_id: uuid.UUID,
    filename: str,
    size: int,
    sha256: str,
    request: Request | None = None,
) -> UploadFileOut:
    """Record a staged file on its upload session (after the body was streamed to disk).

    Raises:
        APIError: 404, 409 ``upload_closed``.
    """
    upload = open_upload(session, principal, upload_id)
    entry: dict[str, Any] = {"name": filename, "size": size, "sha256": sha256, "uploaded_at": datetime.now(UTC).isoformat()}
    previous = next((f for f in upload.files if f["name"] == filename), None)
    if previous is not None:
        # Overwritten bytes still count towards the daily upload quota.
        entry["replaced_bytes"] = int(previous.get("size", 0)) + int(previous.get("replaced_bytes", 0))
    upload.files = [f for f in upload.files if f["name"] != filename] + [entry]
    session.flush()
    audit.record(
        session, "upload.file", principal=principal, target_type="upload", target_id=upload.id, request=request,
        details={"filename": filename, "size": size, "sha256": sha256},
    )  # fmt: skip
    return UploadFileOut(filename=filename, size=size, sha256=sha256)


def complete_upload(
    session: Session,
    principal: Principal,
    upload_id: uuid.UUID,
    body: UploadComplete,
    settings: Settings,
    request: Request | None = None,
) -> RegisterAccepted:
    """``POST /v1/uploads/{id}/complete``: validate metadata and staged files, then enqueue ``ingest_upload``.

    Raises:
        APIError: 404, 409 ``upload_closed``, 403, 422 ``validation_failed`` (no HF push happens).
    """
    upload = open_upload(session, principal, upload_id)
    adapter, is_new, clean = _prepare_listing(session, principal, body, upload.target_repo)
    result = validate_artifact(
        staged_artifact(upload_dir(settings, upload.id), upload.files),
        declared_base_model=body.base_model, license=clean["license"], settings=settings, source="upload",
    )  # fmt: skip
    if not result.valid:
        raise _unprocessable(result.findings, "Uploaded files failed validation")
    version = _new_version(
        session, adapter, principal, source=IngestSource.upload, repo_id=upload.target_repo, subfolder=upload.subfolder,
        requested_revision=None, hf_revision=None, release_notes=clean.get("release_notes"),
    )  # fmt: skip
    upload.status = UploadStatus.completing
    job = queue.enqueue(session, INGEST_UPLOAD, {"version_id": str(version.id), "upload_id": str(upload.id)})
    ref = f"{adapter.ref}@{version.version}"
    audit.record(
        session, "upload.complete", principal=principal, target_type="adapter", target_id=adapter.id, request=request,
        details={"ref": ref, "upload_id": str(upload.id), "repo": upload.target_repo, "new": is_new},
    )  # fmt: skip
    return RegisterAccepted(ref=ref, version_status=VersionStatus.validating.value, job_id=job.id)


def abort_upload(
    session: Session, principal: Principal, upload_id: uuid.UUID, settings: Settings, request: Request | None = None
) -> None:
    """``DELETE /v1/uploads/{id}``: abort and delete staged files.

    Raises:
        APIError: 404, 409 ``upload_closed`` while the push is running.
    """
    upload = session.scalar(select(UploadSession).where(UploadSession.id == upload_id).with_for_update())
    if upload is None or upload.user_id != principal.user.id:
        raise not_found("Upload")
    if upload.status == UploadStatus.completing:
        raise APIError(409, "upload_closed", "Upload is being pushed", {"status": upload.status.value})
    if upload.status == UploadStatus.open:
        _close_upload(settings, upload, UploadStatus.aborted)
        session.flush()
    audit.record(session, "upload.abort", principal=principal, target_type="upload", target_id=upload.id, request=request)


def review_queue(session: Session) -> ReviewQueueResponse:
    """Pending adapters that have a valid version, oldest first, with flags and validation counts."""
    rows = session.execute(
        select(Adapter, User.hf_username, AdapterVersion.validation_report)
        .join(User, User.id == Adapter.owner_id)
        .join(AdapterVersion, AdapterVersion.id == Adapter.latest_version_id)
        .where(Adapter.status == AdapterStatus.pending_review)
        .order_by(Adapter.created_at)
        .limit(200)
    ).all()
    items = []
    for adapter, owner, report in rows:
        levels = [f.get("level") for f in report or []]
        items.append(
            ReviewQueueItem(
                ref=adapter.ref,
                owner=owner,
                capability_summary=adapter.card_capability_summary,
                injection_flags=adapter.injection_flags,
                validation=ValidationSummary(errors=levels.count("error"), warnings=levels.count("warn")),
                created_at=adapter.created_at,
            )
        )
    return ReviewQueueResponse(items=items)


def review(
    session: Session,
    principal: Principal,
    ns: str,
    name: str,
    decision: Literal["approve", "reject"],
    reason: str | None = None,
    request: Request | None = None,
) -> str:
    """Approve (``listed``) or reject (``rejected``) an adapter.

    Raises:
        APIError: 404, 409 ``not_pending``/``no_valid_version``.
    """
    adapter = get_adapter_row(session, ns, name, for_update=True)
    allowed = (AdapterStatus.pending_review,) if decision == "approve" else (AdapterStatus.pending_review, AdapterStatus.listed)
    if adapter.status not in allowed:
        raise APIError(409, "not_pending", f"{adapter.ref} is {adapter.status.value}", {"status": adapter.status.value})
    if decision == "approve" and adapter.latest_version_id is None:
        raise APIError(409, "no_valid_version", f"{adapter.ref} has no valid version yet")
    adapter.status = AdapterStatus.listed if decision == "approve" else AdapterStatus.rejected
    adapter.reviewed_by = principal.user.id
    adapter.reviewed_at = datetime.now(UTC)
    adapter.review_note = v.sanitise(reason)[:500] if reason else None
    session.flush()
    audit.record(
        session, f"adapter.{decision}", principal=principal, target_type="adapter", target_id=adapter.id, request=request,
        details={"ref": adapter.ref, "reason": adapter.review_note, "injection_flags": sorted(adapter.injection_flags or {})},
    )  # fmt: skip
    return adapter.status.value


def set_trusted(
    session: Session, principal: Principal, user_id: uuid.UUID, trusted: bool, request: Request | None = None
) -> str:
    """Set or clear ``trusted_publisher``.

    Returns:
        ``trusted`` or ``untrusted``.

    Raises:
        APIError: 404.
    """
    user = session.get(User, user_id, with_for_update=True)
    if user is None:
        raise not_found("User")
    user.trusted_publisher = trusted
    session.flush()
    audit.record(
        session, "user.trusted", principal=principal, target_type="user", target_id=user.id, request=request,
        details={"hf_username": user.hf_username, "trusted": trusted},
    )  # fmt: skip
    return "trusted" if trusted else "untrusted"


def audit_page(session: Session, params: AuditQuery) -> AuditPage:
    """Filter the audit log, newest first, with an id cursor.

    Args:
        session: Open session.
        params: ``actor`` (user id, key id or HF username), ``action`` (exact, or a
            prefix ending in ``*``), ``target`` (``type:id`` or an id), ``since``.

    Returns:
        One page.

    Raises:
        APIError: 400 ``invalid_filter`` for a bad cursor.
    """
    stmt = select(AuditLog)
    if params.actor:
        try:
            actor_id = uuid.UUID(params.actor)
            stmt = stmt.where((AuditLog.actor_user_id == actor_id) | (AuditLog.actor_api_key_id == actor_id))
        except ValueError:
            stmt = stmt.join(User, User.id == AuditLog.actor_user_id).where(User.hf_username == params.actor)
    if params.action:
        if params.action.endswith("*"):
            stmt = stmt.where(AuditLog.action.startswith(params.action[:-1], autoescape=True))
        else:
            stmt = stmt.where(AuditLog.action == params.action)
    if params.target:
        kind, sep, ident = params.target.partition(":")
        stmt = stmt.where(and_(AuditLog.target_type == kind, AuditLog.target_id == ident)) if sep else stmt.where(
            AuditLog.target_id == params.target
        )
    if params.since:
        stmt = stmt.where(AuditLog.ts >= params.since)
    if params.cursor:
        if not params.cursor.isdigit():
            raise APIError(400, "invalid_filter", "Invalid cursor", {"cursor": params.cursor})
        stmt = stmt.where(AuditLog.id < int(params.cursor))
    rows = session.scalars(stmt.order_by(AuditLog.id.desc()).limit(params.limit + 1)).all()
    page = rows[: params.limit]
    items = [
        AuditEntryOut(
            id=r.id, ts=r.ts, actor_type=r.actor_type.value, actor_user_id=r.actor_user_id,
            actor_api_key_id=r.actor_api_key_id, action=r.action, target_type=r.target_type, target_id=r.target_id,
            outcome=r.outcome.value, request_id=r.request_id, ip=str(r.ip) if r.ip is not None else None,
            details=r.details or {},
        )  # fmt: skip
        for r in page
    ]
    return AuditPage(items=items, next_cursor=str(page[-1].id) if len(rows) > params.limit else None)
