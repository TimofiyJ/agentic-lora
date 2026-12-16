"""Hybrid semantic + lexical search, ranking and adapter detail (spec §7.2, §11).

Pipeline: hard filters (plus the compat predicate for a profile) on each adapter's
latest valid version, then HNSW top-K by cosine unioned with full-text top-K,
re-scored in Python as ``w_sim·sim + w_lex·lex + w_eval·eval``, cut off on raw
cosine and paginated with an opaque offset cursor. Without ``q`` every filtered
row is a candidate (pure browse).
"""

import base64
import binascii
import json
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from prometheus_client import Histogram
from sqlalchemy import (
    ColumnElement,
    Select,
    Text,
    and_,
    func,
    literal_column,
    select,
    text,
    union,
)
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.orm import Session, aliased, join

from lorahouse.auth.principal import Principal
from lorahouse.config import Settings
from lorahouse.errors import APIError, not_found
from lorahouse.models import Adapter, AdapterVersion, EvalResult, User
from lorahouse.models.enums import AdapterStatus, VersionStatus
from lorahouse.schemas.adapters import (
    AdapterDetail,
    AdapterSearchItem,
    AdapterSearchQuery,
    AdapterSearchResponse,
    CardFullOut,
    CardSummaryOut,
    EvalSummary,
    LicenseFlags,
    Provenance,
    ScoreBreakdown,
    VersionSummary,
)
from lorahouse.schemas.compat import CompatSummary
from lorahouse.services import compat
from lorahouse.services.embeddings import Embedder, get_embedder
from lorahouse.vocab import DOMAINS, TASKS

VECTOR_TOP_K = 200
LEXICAL_TOP_K = 50
HNSW_EF_SEARCH = 100
TS_CONFIG = literal_column("'english'::regconfig")
WEBSEARCH_SYNTAX = re.compile(r'"|\bOR\b|(?:^|\s)-\S')

SEARCH_LATENCY = Histogram("search_latency_seconds", "Adapter search latency", ["mode"])
SEARCH_RESULTS = Histogram("search_results_count", "Adapter search result count", buckets=(0, 1, 5, 10, 20, 50))

_pgvector_version: tuple[int, ...] | None = None


@dataclass
class Candidate:
    """One filtered adapter with its raw ranking signals."""

    id: uuid.UUID
    ref: str
    version_id: uuid.UUID
    version: int
    created_at: datetime
    cosine: float | None = None
    lex_raw: float = 0.0
    eval_value: float | None = None
    eval_min: float | None = None
    eval_max: float | None = None
    higher_is_better: bool | None = None
    base_value: float | None = None
    similarity: float | None = None
    lexical: float | None = None
    eval: float = 0.0
    total: float = 0.0


def eval_score(
    value: float | None,
    value_min: float | None,
    value_max: float | None,
    higher_is_better: bool | None,
    base_value: float | None,
    default: float,
) -> float:
    """Normalise the primary eval to [0, 1] (spec §11 step 3).

    Args:
        value: Metric value, or None when there is no primary eval.
        value_min: Metric range minimum.
        value_max: Metric range maximum.
        higher_is_better: Direction of the metric.
        base_value: Base-model value on the same setup, if reported.
        default: Score for a missing eval (``LH_EVAL_DEFAULT``).

    Returns:
        ``norm``, or ``0.5·norm + 0.5·clip(0.5 + Δnorm, 0, 1)`` with a base value.
    """
    if value is None or value_min is None or value_max is None or value_max <= value_min:
        return default
    span = value_max - value_min
    norm = min(1.0, max(0.0, (value - value_min) / span))
    if higher_is_better is False:
        norm = 1.0 - norm
    if base_value is None:
        return norm
    delta = (value - base_value) / span
    if higher_is_better is False:
        delta = -delta
    return 0.5 * norm + 0.5 * min(1.0, max(0.0, 0.5 + delta))


def score_candidates(candidates: list[Candidate], settings: Settings, has_query: bool) -> list[Candidate]:
    """Fill the score breakdown of every candidate and apply the cosine cut-off.

    Args:
        candidates: Candidates with raw signals.
        settings: Ranking weights, ``eval_default`` and ``min_similarity``.
        has_query: Whether ``q`` was given (browse scores by eval only).

    Returns:
        The candidates that survive the cut-off.
    """
    for c in candidates:
        c.eval = eval_score(c.eval_value, c.eval_min, c.eval_max, c.higher_is_better, c.base_value, settings.eval_default)
    if not has_query:
        for c in candidates:
            c.total = c.eval
        return candidates
    cosines = [c.cosine if c.cosine is not None else 0.0 for c in candidates]
    lo, hi = (min(cosines), max(cosines)) if cosines else (0.0, 0.0)
    max_lex = max((c.lex_raw for c in candidates), default=0.0)
    kept: list[Candidate] = []
    for c, cos in zip(candidates, cosines, strict=True):
        c.similarity = (cos - lo) / (hi - lo) if hi > lo else 1.0
        c.lexical = c.lex_raw / max_lex if max_lex > 0 else 0.0
        c.total = settings.rank_w_sim * c.similarity + settings.rank_w_lex * c.lexical + settings.rank_w_eval * c.eval
        if cos >= settings.min_similarity:
            kept.append(c)
    return kept


def _sort(candidates: list[Candidate], sort: str) -> list[Candidate]:
    if sort == "name":
        return sorted(candidates, key=lambda c: c.ref)
    if sort == "newest":
        return sorted(candidates, key=lambda c: (-c.created_at.timestamp(), c.ref))
    if sort == "eval":
        return sorted(candidates, key=lambda c: (-c.eval, c.ref))
    return sorted(candidates, key=lambda c: (-c.total, c.ref))


def encode_cursor(offset: int) -> str:
    """Opaque cursor for the next page."""
    return base64.urlsafe_b64encode(json.dumps({"o": offset}).encode()).decode().rstrip("=")


def decode_cursor(cursor: str | None) -> int:
    """Offset from a cursor.

    Raises:
        APIError: 400 ``invalid_filter`` on a malformed cursor.
    """
    if not cursor:
        return 0
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        offset = int(json.loads(base64.urlsafe_b64decode(padded))["o"])
    except (binascii.Error, ValueError, KeyError, TypeError) as exc:
        raise APIError(400, "invalid_filter", "Malformed cursor", {"field": "cursor"}) from exc
    if offset < 0:
        raise APIError(400, "invalid_filter", "Malformed cursor", {"field": "cursor"})
    return offset


def _validate(params: AdapterSearchQuery) -> None:
    if params.rank_min is not None and params.rank_max is not None and params.rank_min > params.rank_max:
        raise APIError(400, "invalid_filter", "rank_min must be <= rank_max", {"field": "rank_min"})
    if params.task is not None and params.task not in TASKS:
        raise APIError(400, "invalid_filter", f"Unknown task {params.task!r}", {"field": "task"})
    unknown = [d for d in params.domain if d not in DOMAINS]
    if unknown:
        raise APIError(400, "invalid_filter", f"Unknown domain {unknown[0]!r}", {"field": "domain"})


def _tune_hnsw(session: Session) -> None:
    global _pgvector_version
    if _pgvector_version is None:
        raw = session.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")) or "0"
        _pgvector_version = tuple(int(p) for p in raw.split(".") if p.isdigit())
    session.execute(text("SELECT set_config('hnsw.ef_search', :v, true)"), {"v": str(HNSW_EF_SEARCH)})
    if _pgvector_version >= (0, 8):
        session.execute(text("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"))
    else:
        session.execute(text("SELECT set_config('hnsw.ef_search', :v, true)"), {"v": str(VECTOR_TOP_K)})


def lexical_query(q: str) -> ColumnElement[Any]:
    """Full-text query for ``q`` (spec §11, Appendix B).

    Args:
        q: The search text.

    Returns:
        ``websearch_to_tsquery(q)`` when ``q`` uses its operators (quotes, ``OR``,
        ``-term``); otherwise an OR over the stemmed lexemes, so a card matching any
        term is a candidate and ``ts_rank_cd`` favours cards matching more of them.
    """
    if WEBSEARCH_SYNTAX.search(q):
        return func.websearch_to_tsquery(TS_CONFIG, q)
    return func.replace(func.plainto_tsquery(TS_CONFIG, q).cast(Text), " & ", " | ").cast(TSQUERY)


class _Query:
    """FROM clause and hard filters shared by every candidate query."""

    def __init__(self, params: AdapterSearchQuery, profile: compat.ProfileSpec | None, aliases: dict[str, str]) -> None:
        self.v = aliased(AdapterVersion, name="v")
        self.e = aliased(EvalResult, name="e")
        lv = aliased(AdapterVersion, name="lv")
        latest = (
            select(lv.id)
            .where(lv.adapter_id == Adapter.id, lv.status == VersionStatus.valid)
            .order_by(lv.version.desc())
            .limit(1)
            .correlate(Adapter)
            .scalar_subquery()
        )
        self.from_ = join(Adapter, self.v, self.v.id == latest).outerjoin(
            self.e, and_(self.e.adapter_version_id == self.v.id, self.e.is_primary)
        )
        v = self.v
        f: list[Any] = [Adapter.status == AdapterStatus.listed]
        if params.base_model:
            f.append(func.lower(Adapter.base_model).in_(compat.equivalent_base_models(params.base_model, aliases)))
        if params.task:
            f.append(Adapter.task == params.task)
        if params.domain:
            f.append(Adapter.domains.overlap(params.domain))
        if params.tag:
            f.append(Adapter.tags.contains([t.lower() for t in params.tag]))
        if params.license:
            f.append(Adapter.license.in_(params.license))
        if params.commercial:
            f.append(Adapter.license_commercial.is_(True))
        if params.rank_min is not None:
            f.append(v.r >= params.rank_min)
        if params.rank_max is not None:
            f.append(v.r <= params.rank_max)
        if profile is not None:
            f.append(compat.sql_predicate(profile, aliases, Adapter, v))
        self.filters = f

    def light(self, *extra: Any) -> Select[Any]:
        e = self.e
        return select(
            Adapter.id, Adapter.namespace, Adapter.name, self.v.id.label("version_id"), self.v.version,
            self.v.created_at.label("version_created_at"), e.value, e.value_min, e.value_max, e.higher_is_better,
            e.base_value, *extra,
        ).select_from(self.from_)


def _candidates(session: Session, query: _Query, q: str | None, embedder: Embedder) -> list[Candidate]:
    if q:
        qv = embedder.embed_query(q)
        tsq = lexical_query(q)
        dist = Adapter.embedding.cosine_distance(qv)
        lex = func.ts_rank_cd(Adapter.search_tsv, tsq)
        vec_ids = (
            select(Adapter.id).select_from(query.from_)
            .where(*query.filters, Adapter.embedding.is_not(None)).order_by(dist).limit(VECTOR_TOP_K)
        )
        lex_ids = (
            select(Adapter.id).select_from(query.from_)
            .where(*query.filters, Adapter.search_tsv.op("@@")(tsq)).order_by(lex.desc()).limit(LEXICAL_TOP_K)
        )
        cand = union(vec_ids, lex_ids).cte("cand")
        stmt = query.light((1 - dist).label("cosine"), lex.label("lex")).join(cand, cand.c.id == Adapter.id)
        _tune_hnsw(session)
    else:
        stmt = query.light().where(*query.filters)
    out = []
    for row in session.execute(stmt).mappings():
        out.append(
            Candidate(
                id=row["id"], ref=f"{row['namespace']}/{row['name']}", version_id=row["version_id"],
                version=row["version"], created_at=row["version_created_at"],
                cosine=row.get("cosine"), lex_raw=float(row.get("lex") or 0.0),
                eval_value=row["value"], eval_min=row["value_min"], eval_max=row["value_max"],
                higher_is_better=row["higher_is_better"], base_value=row["base_value"],
            )
        )
    return out


def _eval_summary(ev: EvalResult | None) -> EvalSummary | None:
    if ev is None:
        return None
    delta = ev.value - ev.base_value if ev.base_value is not None else None
    return EvalSummary(metric=ev.metric, dataset=ev.dataset, value=ev.value, delta_vs_base=delta)


def _card_summary(a: Adapter) -> CardSummaryOut:
    return CardSummaryOut(
        capability_summary=a.card_capability_summary, use_when=list(a.card_use_when),
        avoid_when=list(a.card_avoid_when), output_format=a.card_output_format,
    )


def _primary_evals(session: Session, version_ids: list[uuid.UUID]) -> dict[uuid.UUID, EvalResult]:
    if not version_ids:
        return {}
    rows = session.scalars(
        select(EvalResult).where(EvalResult.adapter_version_id.in_(version_ids), EvalResult.is_primary)
    ).all()
    return {r.adapter_version_id: r for r in rows}


def search(
    session: Session,
    params: AdapterSearchQuery,
    principal: Principal | None,
    settings: Settings,
    embedder: Embedder | None = None,
) -> AdapterSearchResponse:
    """Run ``GET /v1/adapters``.

    Args:
        session: Open session.
        params: Query parameters.
        principal: Caller (a ``profile`` must be one of theirs).
        settings: Ranking settings and alias map.
        embedder: Query embedder; the configured one when omitted.

    Returns:
        One page of results with score breakdowns and, for a profile, compat verdicts.

    Raises:
        APIError: 400 ``invalid_filter``, 404 ``profile_not_found``.
    """
    started = time.perf_counter()
    _validate(params)
    offset = decode_cursor(params.cursor)
    aliases = compat.base_model_aliases(settings)
    profile = None
    if params.profile is not None:
        profile = compat.ProfileSpec.from_row(compat.load_profile(session, principal, params.profile))
    q = (params.q or "").strip() or None
    query = _Query(params, profile, aliases)
    candidates = _candidates(session, query, q, embedder or get_embedder(settings))
    ranked = _sort(score_candidates(candidates, settings, q is not None), params.sort)
    page = ranked[offset : offset + params.limit]
    next_cursor = encode_cursor(offset + params.limit) if offset + params.limit < len(ranked) else None

    adapters = {a.id: a for a in session.scalars(select(Adapter).where(Adapter.id.in_([c.id for c in page]))).all()}
    versions = {
        v.id: v
        for v in session.scalars(select(AdapterVersion).where(AdapterVersion.id.in_([c.version_id for c in page]))).all()
    }
    evals = _primary_evals(session, list(versions))
    items = []
    for c in page:
        a, v = adapters[c.id], versions[c.version_id]
        compat_summary = None
        if profile is not None:
            verdict = compat.check(compat.Subject.of(a, v), profile, aliases)
            compat_summary = CompatSummary(profile=profile.id, result=verdict.result, reasons=verdict.notices())
        items.append(
            AdapterSearchItem(
                ref=f"{c.ref}@{c.version}", status=str(a.status), base_model=a.base_model, task=a.task,
                domains=list(a.domains), tags=list(a.tags), license=a.license, rank=v.r, card=_card_summary(a),
                eval=_eval_summary(evals.get(v.id)), compat=compat_summary,
                score=ScoreBreakdown(
                    total=round(c.total, 6),
                    similarity=None if c.similarity is None else round(c.similarity, 6),
                    lexical=None if c.lexical is None else round(c.lexical, 6),
                    eval=round(c.eval, 6),
                    cosine=None if c.cosine is None else round(float(c.cosine), 6),
                ),
            )
        )
    SEARCH_LATENCY.labels(mode="query" if q else "browse").observe(time.perf_counter() - started)
    SEARCH_RESULTS.observe(len(items))
    return AdapterSearchResponse(items=items, next_cursor=next_cursor)


def adapter_detail(session: Session, ns: str, name: str, principal: Principal | None) -> AdapterDetail:
    """Run ``GET /v1/adapters/{ns}/{name}``.

    Unlisted adapters are returned (pinned pools still resolve); pending and
    rejected ones only to owners and curators. ``unlist_reason`` is shown only
    to owners and curators.

    Args:
        session: Open session.
        ns: Namespace.
        name: Adapter name.
        principal: Caller.

    Returns:
        The full adapter.

    Raises:
        APIError: 404 ``not_found``.
    """
    a = session.scalar(select(Adapter).where(Adapter.namespace == ns, Adapter.name == name))
    if a is None or not compat.can_view(a, principal):
        raise not_found("Adapter")
    manager = principal is not None and principal.can_manage(a.owner_id)
    owner = session.get(User, a.owner_id)
    latest = compat.latest_valid_version(session, a.id)
    versions = session.scalars(
        select(AdapterVersion).where(AdapterVersion.adapter_id == a.id).order_by(AdapterVersion.version)
    ).all()
    ev = _primary_evals(session, [latest.id]).get(latest.id) if latest else None
    return AdapterDetail(
        ref=f"{a.namespace}/{a.name}@{latest.version}" if latest else f"{a.namespace}/{a.name}",
        namespace=a.namespace, name=a.name, owner=owner.hf_username if owner else "", status=str(a.status),
        base_model=a.base_model, task=a.task, domains=list(a.domains), tags=list(a.tags),
        languages=list(a.languages), license=a.license,
        license_flags=LicenseFlags(
            commercial=a.license_commercial, derivatives=a.license_derivatives, attribution=a.license_attribution
        ),
        rank=latest.r if latest else None, description=a.description,
        card=CardFullOut(
            **_card_summary(a).model_dump(exclude={"trust"}), example_inputs=list(a.card_example_inputs),
            invocation_mode=str(a.card_invocation_mode), prompt_template=a.card_prompt_template,
            system_prompt=a.card_system_prompt,
        ),
        card_revision=a.card_revision,
        provenance=Provenance(
            upstream_author=a.upstream_author, paper_url=a.paper_url, training_datasets=list(a.training_datasets),
            training_method=str(a.training_method) if a.training_method else None,
        ),
        eval=_eval_summary(ev),
        versions=[
            VersionSummary(version=v.version, hf_revision=v.hf_revision, created_at=v.created_at, status=str(v.status))
            for v in versions
        ],
        unlist_reason=a.unlist_reason if manager else None, created_at=a.created_at, updated_at=a.updated_at,
    )
