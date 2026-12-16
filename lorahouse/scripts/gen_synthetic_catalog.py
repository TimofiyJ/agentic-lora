"""Generate a synthetic adapter catalog for load testing (spec §13.1 exit criterion).

Writes users, adapters, versions and evals straight into the database named by
``DATABASE_URL`` (never point it at a shared catalog). Cards are assembled from
per-task and per-domain phrase banks, embedded with the configured embedder in
batches, and get varied ranks, target modules, licenses, statuses and versions.
Synthetic publishers are ``synth-*`` users, so ``--purge`` removes everything
this script wrote.

Usage::

    DATABASE_URL=postgresql+psycopg://lh:lh@localhost:5432/lorahouse_load \\
        .venv/bin/python scripts/gen_synthetic_catalog.py --count 10000 [--seed 7] [--purge]
"""

import argparse
import hashlib
import random
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.orm import Session

from lorahouse.config import get_settings
from lorahouse.db import make_engine, make_sessionmaker
from lorahouse.models import Adapter, AdapterVersion, EvalResult, User
from lorahouse.models.enums import AdapterStatus, Dtype, IngestSource, InvocationMode, TrainingMethod, VersionStatus
from lorahouse.services.embeddings import get_embedder
from lorahouse.vocab import DOMAINS, SPDX_LICENSES, TASKS

USER_PREFIX = "synth-"
N_USERS = 150
BATCH = 500
BASE_MODELS = [("Qwen/Qwen2.5-7B-Instruct", 0.75), ("meta-llama/Llama-3.1-8B-Instruct", 0.25)]
RANKS = [(4, 0.05), (8, 0.15), (16, 0.3), (32, 0.3), (64, 0.15), (128, 0.05)]
TARGETS = [
    (["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 0.6),
    (["q_proj", "v_proj"], 0.2),
    (["q_proj", "k_proj", "v_proj", "o_proj"], 0.2),
]
LICENSES = [
    ("Apache-2.0", 0.4), ("MIT", 0.25), ("CC-BY-4.0", 0.08), ("CC-BY-NC-4.0", 0.1),
    ("CC-BY-SA-4.0", 0.04), ("GPL-3.0-only", 0.03), ("OpenRAIL", 0.05), ("other", 0.05),
]  # fmt: skip
STATUSES = [
    (AdapterStatus.listed, 0.85), (AdapterStatus.pending_review, 0.08),
    (AdapterStatus.unlisted, 0.04), (AdapterStatus.rejected, 0.03),
]  # fmt: skip
DTYPES = [(Dtype.BF16, 0.6), (Dtype.F16, 0.25), (Dtype.F32, 0.15)]

TASK_PHRASES: dict[str, dict[str, list[str]]] = {
    "text-to-sql": {
        "verb": ["Translates natural-language questions into SQL", "Writes SQL queries from plain-English requests",
                 "Generates {dialect} SELECT statements from questions"],
        "use": ["Querying a {topic} database in plain English", "Drafting reporting SQL over {topic} tables",
                "Turning analyst questions into joins and aggregates"],
        "ex": ["Schema: orders(id, customer_id, total, created_at). How many orders over $100 last month?",
               "Tables: patients, visits. List patients with more than three visits in 2024."],
        "out": "A single SQL query",
    },
    "code-generation": {
        "verb": ["Writes {lang} functions from docstrings", "Generates {lang} code for {topic} tasks",
                 "Completes and refactors {lang} snippets"],
        "use": ["Scaffolding {lang} helpers for {topic}", "Writing unit-testable {lang} functions",
                "Converting pseudo-code into {lang}"],
        "ex": ["Write a {lang} function that parses ISO dates and returns weekday names.",
               "Implement an LRU cache in {lang} with get and put."],
        "out": "A {lang} code block",
    },
    "summarization": {
        "verb": ["Summarises {topic} documents into short abstracts", "Condenses long {topic} reports into bullet points",
                 "Writes executive summaries of {topic} texts"],
        "use": ["Shortening {topic} reports for a quick read", "Producing TL;DR bullets from meeting notes",
                "Abstracting long {topic} articles"],
        "ex": ["Summarise this {topic} report in five bullets: ...", "Give a two-sentence abstract of the following text."],
        "out": "A short summary or bullet list",
    },
    "classification": {
        "verb": ["Classifies {topic} texts into fixed categories", "Labels {topic} messages by intent and urgency",
                 "Detects sentiment in {topic} reviews"],
        "use": ["Routing {topic} tickets to the right queue", "Tagging {topic} documents by category",
                "Sentiment triage of customer feedback"],
        "ex": ["Classify: 'My card was charged twice this month.'", "Label the urgency of this {topic} message."],
        "out": "One label from the given set",
    },
    "extraction": {
        "verb": ["Extracts structured fields from {topic} documents", "Pulls named entities out of {topic} text as JSON",
                 "Parses {topic} records into key-value pairs"],
        "use": ["Turning {topic} PDFs into JSON records", "Extracting dates, amounts and parties",
                "Named-entity extraction for {topic}"],
        "ex": ["Extract the invoice number, date and total from: ...", "List every drug and dosage mentioned in this note."],
        "out": "A JSON object with the requested fields",
    },
    "question-answering": {
        "verb": ["Answers questions about {topic}", "Answers {topic} questions from a supplied context passage",
                 "Gives grounded short answers on {topic}"],
        "use": ["Closed-book {topic} Q&A", "Reading-comprehension over {topic} passages",
                "FAQ answering for {topic}"],
        "ex": ["What is the statute of limitations for breach of contract?", "Context: ... Question: who signed the agreement?"],
        "out": "A short answer, optionally with a quote from the context",
    },
    "translation": {
        "verb": ["Translates {topic} text between English and {lang2}", "Translates technical {topic} documents into {lang2}",
                 "Localises {topic} UI strings into {lang2}"],
        "use": ["Translating {topic} documents into {lang2}", "Localising product strings",
                "Bilingual {topic} communication"],
        "ex": ["Translate to {lang2}: 'Please review the attached contract.'", "Translate this paragraph from {lang2} to English."],
        "out": "The translated text only",
    },
    "rewriting": {
        "verb": ["Rewrites {topic} text for clarity and tone", "Corrects grammar and style in {topic} writing",
                 "Simplifies {topic} jargon into plain language"],
        "use": ["Polishing {topic} emails", "Plain-language rewrites of {topic} notices",
                "Grammar and spelling correction"],
        "ex": ["Rewrite more politely: 'Send me the file now.'", "Fix the grammar: 'Their going too the meeting tomorow.'"],
        "out": "The rewritten text",
    },
    "reasoning": {
        "verb": ["Solves multi-step {topic} reasoning problems", "Performs chain-of-thought reasoning over {topic} scenarios",
                 "Checks logical consistency of {topic} arguments"],
        "use": ["Multi-hop {topic} questions", "Step-by-step {topic} problem solving",
                "Evaluating arguments for logical flaws"],
        "ex": ["If all A are B and some B are C, are some A C?", "Plan the steps to diagnose a failing {topic} process."],
        "out": "Step-by-step reasoning followed by an answer",
    },
    "math": {
        "verb": ["Solves grade-school and competition math word problems", "Works through algebra and calculus problems",
                 "Computes {topic} quantities step by step"],
        "use": ["Arithmetic word problems", "Symbolic algebra and calculus", "{topic} calculations"],
        "ex": ["A train travels 120 km in 1.5 hours. What is its speed?", "Differentiate x^3 sin x."],
        "out": "Worked solution ending with the final answer",
    },
    "chat": {
        "verb": ["Holds helpful {topic} conversations", "Acts as a friendly {topic} assistant",
                 "Chats about {topic} in a concise style"],
        "use": ["General {topic} assistance", "Multi-turn {topic} dialogue", "Persona-driven support chat"],
        "ex": ["Hi, can you help me understand my {topic} options?", "What should I check first?"],
        "out": "A conversational reply",
    },
    "tool-use": {
        "verb": ["Selects tools and fills JSON arguments for {topic} APIs", "Emits function calls from tool schemas",
                 "Plans API call sequences for {topic} workflows"],
        "use": ["Function calling against {topic} APIs", "Choosing among provided tool schemas",
                "Agent tool selection"],
        "ex": ["Tools: get_weather(city). User: weather in Oslo?", "Functions: create_ticket(title, priority). File a P1 for the outage."],
        "out": "A function call with JSON arguments",
    },
    "other": {
        "verb": ["Specialised {topic} adapter for niche workflows", "Generates {topic} content in a house style",
                 "Formats {topic} data into templates"],
        "use": ["Niche {topic} formatting tasks", "House-style {topic} content"],
        "ex": ["Format this {topic} entry using the template.", "Produce the standard {topic} header."],
        "out": "Free text in the requested format",
    },
}

DOMAIN_TOPICS: dict[str, list[str]] = {
    "general": ["everyday", "news", "productivity", "travel", "e-commerce"],
    "medical": ["clinical notes", "radiology", "pharmacology", "patient triage", "discharge summary"],
    "legal": ["contract", "case law", "compliance", "privacy policy", "court filing"],
    "finance": ["earnings report", "invoice", "banking", "tax", "insurance claim"],
    "science": ["physics", "climate", "materials", "astronomy", "lab report"],
    "chemistry": ["SMILES", "reaction", "spectroscopy", "chemical safety", "polymer"],
    "biology": ["genomics", "protein", "ecology", "microbiology", "neuroscience"],
    "cybersecurity": ["threat intel", "log analysis", "malware", "vulnerability", "incident response"],
    "code": ["backend", "data pipeline", "frontend", "devops", "algorithms"],
    "education": ["tutoring", "exam", "curriculum", "language learning", "homework"],
    "customer-support": ["helpdesk", "refund", "telecom", "shipping", "account recovery"],
    "other": ["gaming", "music", "sports", "recipes", "real estate"],
}
LANGS = ["Python", "TypeScript", "Go", "Rust", "Java", "C++", "SQL", "Bash"]
LANGS2 = ["German", "French", "Spanish", "Ukrainian", "Japanese", "Chinese", "Portuguese", "Italian"]
DIALECTS = ["PostgreSQL", "MySQL", "SQLite", "BigQuery", "Snowflake"]
AVOID = [
    "Open-ended creative writing", "Tasks outside {domain}", "Long documents beyond 4k tokens",
    "Safety-critical decisions without human review", "Languages other than English", "Real-time data lookups",
]
EVAL_SETS: dict[str, tuple[str, str, bool]] = {
    "text-to-sql": ("spider", "execution_accuracy", True), "code-generation": ("humaneval", "pass@1", True),
    "summarization": ("cnn_dailymail", "rougeL", True), "classification": ("custom-intents", "accuracy", True),
    "extraction": ("custom-ner", "f1", True), "question-answering": ("squad_v2", "f1", True),
    "translation": ("wmt22", "bleu", True), "rewriting": ("jfleg", "gleu", True),
    "reasoning": ("bbh", "accuracy", True), "math": ("gsm8k", "accuracy", True),
    "chat": ("mt_bench", "score", True), "tool-use": ("bfcl_v3", "accuracy", True), "other": ("custom", "loss", False),
}  # fmt: skip


def _pick(rng: random.Random, weighted: list[tuple[Any, float]]) -> Any:
    return rng.choices([v for v, _ in weighted], weights=[w for _, w in weighted])[0]


def _fill(text: str, ctx: dict[str, str]) -> str:
    return text.format(**ctx)


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-").replace("--", "-")


def _card(rng: random.Random, i: int) -> dict[str, Any]:
    task = rng.choice(TASKS)
    domains = rng.sample(DOMAINS, k=rng.choice([1, 1, 1, 2, 2, 3]))
    topic = rng.choice(DOMAIN_TOPICS[domains[0]])
    ctx = {"topic": topic, "lang": rng.choice(LANGS), "lang2": rng.choice(LANGS2), "dialect": rng.choice(DIALECTS),
           "domain": domains[0]}  # fmt: skip
    bank = TASK_PHRASES[task]
    summary = _fill(rng.choice(bank["verb"]), ctx) + rng.choice(
        ["", f" with a focus on {topic}.", ", tuned on curated instruction data.", ", trained with LoRA on a 7-8B base."]
    )
    use_when = [_fill(u, ctx) for u in rng.sample(bank["use"], k=min(len(bank["use"]), rng.choice([2, 3])))]
    avoid_when = [_fill(a, ctx) for a in rng.sample(AVOID, k=rng.choice([1, 2, 3]))]
    examples = [_fill(e, ctx) for e in bank["ex"]]
    tags = list(dict.fromkeys([task, _slug(topic), *[_slug(d) for d in domains], _slug(ctx["lang"]),
                               rng.choice(["lora", "peft", "sft", "instruct", "dpo", "qlora"])]))[:10]  # fmt: skip
    name = f"{_slug(topic)}-{task}-{i:05d}"[:63]
    return {
        "name": name, "task": task, "domains": domains, "tags": tags, "topic": topic,
        "card_capability_summary": summary.rstrip(".") + ".", "card_use_when": use_when,
        "card_avoid_when": avoid_when, "card_example_inputs": examples, "card_output_format": _fill(bank["out"], ctx),
        "description": f"{summary} Synthetic load-test adapter #{i} for the {', '.join(domains)} domain(s); "
                       f"covers {topic} {task.replace('-', ' ')} use cases.",
    }  # fmt: skip


def _users(session: Session) -> list[User]:
    existing = {u.hf_username: u for u in session.scalars(select(User).where(User.hf_username.like(f"{USER_PREFIX}%")))}
    for n in range(N_USERS):
        name = f"{USER_PREFIX}user-{n:03d}"
        if name not in existing:
            existing[name] = User(hf_user_id=f"{USER_PREFIX}{n}", hf_username=name, display_name=f"Synthetic {n}",
                                  trusted_publisher=n % 10 == 0)  # fmt: skip
            session.add(existing[name])
    session.flush()
    return sorted(existing.values(), key=lambda u: u.hf_username)


def _version(rng: random.Random, adapter_id: uuid.UUID, owner: User, n: int, status: VersionStatus,
             base: str, r: int, targets: list[str], created: datetime) -> dict[str, Any]:  # fmt: skip
    sha = hashlib.sha1(f"{adapter_id}-{n}".encode()).hexdigest()
    dtype = _pick(rng, DTYPES)
    alpha = float(r * rng.choice([1, 2, 2, 4]))
    size = int(r * len(targets) * 28 * 2 * 4096 * (4 if dtype == Dtype.F32 else 2) * rng.uniform(0.9, 1.3))
    valid = status == VersionStatus.valid
    cfg = {"r": r, "bias": "none", "peft_type": "LORA", "task_type": "CAUSAL_LM", "lora_alpha": alpha,
           "lora_dropout": 0.05, "target_modules": targets, "base_model_name_or_path": base}  # fmt: skip
    return {
        "id": uuid.uuid4(), "adapter_id": adapter_id, "version": n, "status": status,
        "ingest_source": IngestSource.register, "hf_repo_id": f"{owner.hf_username}/lora-{str(adapter_id)[:8]}",
        "requested_revision": "main", "hf_revision": sha, "hf_subfolder": None, "peft_type": "LORA", "r": r,
        "lora_alpha": alpha, "target_modules": targets, "task_type": "CAUSAL_LM", "base_model_name_or_path": base,
        "safetensors_sha256": hashlib.sha256(sha.encode()).hexdigest(), "size_bytes": size,
        "tensor_count": len(targets) * 28 * 2, "dtype": dtype, "config_json": cfg,
        "validation_report": [] if valid else [{"code": "weights_empty", "level": "error", "message": "synthetic"}],
        "release_notes": f"v{n}: synthetic release", "created_by": owner.id, "created_at": created,
    }  # fmt: skip


def generate(session: Session, count: int, rng: random.Random, embed_batch: int) -> dict[str, int]:
    """Insert ``count`` synthetic adapters with versions and evals.

    Args:
        session: Open session (committed per batch).
        count: Number of adapters.
        rng: Seeded random source.
        embed_batch: Texts per embedder call.

    Returns:
        Row counts written.
    """
    users = _users(session)
    session.commit()
    start_i = session.scalar(
        select(func.count()).select_from(Adapter).where(Adapter.owner_id.in_([u.id for u in users]))
    ) or 0
    embedder = get_embedder()
    now = datetime.now(UTC)
    totals = {"adapters": 0, "versions": 0, "evals": 0}
    for lo in range(0, count, BATCH):
        cards = [_card(rng, start_i + i) for i in range(lo, min(count, lo + BATCH))]
        texts = [f"{c['card_capability_summary']}\nUse when: {'; '.join(c['card_use_when'])}\n"
                 f"Examples: {' | '.join(c['card_example_inputs'])}" for c in cards]  # fmt: skip
        vectors: list[list[float]] = []
        for j in range(0, len(texts), embed_batch):
            vectors.extend(embedder.embed_documents(texts[j : j + embed_batch]))
        adapters, versions, evals, latest = [], [], [], []
        for c, vec in zip(cards, vectors, strict=True):
            owner = rng.choice(users)
            base = _pick(rng, BASE_MODELS)
            lic = _pick(rng, LICENSES)
            terms = SPDX_LICENSES[lic]
            created = now - timedelta(days=rng.uniform(0, 540))
            aid = uuid.uuid4()
            topic = c.pop("topic")
            adapters.append({
                **c, "id": aid, "namespace": owner.hf_username, "owner_id": owner.id, "status": _pick(rng, STATUSES),
                "base_model": base, "languages": ["en"] if c["task"] != "translation" else ["en", "de", "fr"],
                "license": lic, "license_commercial": terms.commercial, "license_derivatives": terms.derivatives,
                "license_attribution": terms.attribution, "upstream_author": owner.hf_username,
                "paper_url": rng.choice([None, None, "https://arxiv.org/abs/2106.09685"]),
                "training_datasets": rng.sample(["tatsu-lab/alpaca", "Open-Orca/OpenOrca", f"synthetic/{_slug(topic)}"], 2),
                "training_method": _pick(rng, [(TrainingMethod.sft, 0.7), (TrainingMethod.dpo, 0.15),
                                               (TrainingMethod.grpo, 0.05), (None, 0.1)]),
                "card_invocation_mode": InvocationMode.chat if rng.random() < 0.85 else InvocationMode.completion,
                "embedding": vec, "created_at": created, "updated_at": created,
            })  # fmt: skip
            n_versions = _pick(rng, [(1, 0.6), (2, 0.25), (3, 0.15)])
            r = _pick(rng, RANKS)
            targets = _pick(rng, TARGETS)
            latest_valid = None
            for n in range(1, n_versions + 1):
                status = VersionStatus.invalid if n == n_versions and n > 1 and rng.random() < 0.15 else VersionStatus.valid
                if n == 1 and rng.random() < 0.02:
                    status = VersionStatus.invalid
                if n > 1 and rng.random() < 0.3:
                    r = _pick(rng, RANKS)
                v = _version(rng, aid, owner, n, status, base, r, targets, created + timedelta(days=20 * (n - 1)))
                versions.append(v)
                if status == VersionStatus.valid:
                    latest_valid = v
            if latest_valid is not None:
                latest.append({"id": aid, "latest_version_id": latest_valid["id"]})
                if rng.random() < 0.4:
                    dataset, metric, hib = EVAL_SETS[c["task"]]
                    value_max = 10.0 if metric == "score" else (100.0 if metric == "bleu" else 1.0)
                    value = rng.uniform(0.2, 0.95) * value_max
                    evals.append({
                        "adapter_version_id": latest_valid["id"], "task": c["task"], "dataset": dataset,
                        "dataset_split": "test", "metric": metric, "value": value, "higher_is_better": hib,
                        "value_min": 0.0, "value_max": value_max,
                        "base_value": value * rng.uniform(0.6, 1.0) if rng.random() < 0.6 else None,
                        "n_samples": rng.choice([200, 500, 1000]), "harness": "lm-eval-harness",
                        "is_primary": True, "created_by": owner.id,
                    })  # fmt: skip
        session.execute(insert(Adapter), adapters)
        session.execute(insert(AdapterVersion), versions)
        if latest:
            session.execute(update(Adapter), latest)
        if evals:
            session.execute(insert(EvalResult), evals)
        session.commit()
        totals["adapters"] += len(adapters)
        totals["versions"] += len(versions)
        totals["evals"] += len(evals)
        print(f"  {totals['adapters']}/{count} adapters", flush=True)
    return totals


def purge(session: Session) -> int:
    """Delete every adapter, version, eval and user created by this script.

    Returns:
        Number of adapters removed.
    """
    owners = select(User.id).where(User.hf_username.like(f"{USER_PREFIX}%")).scalar_subquery()
    ids = select(Adapter.id).where(Adapter.owner_id.in_(owners)).scalar_subquery()
    session.execute(update(Adapter).where(Adapter.id.in_(ids)).values(latest_version_id=None))
    session.execute(delete(EvalResult).where(
        EvalResult.adapter_version_id.in_(select(AdapterVersion.id).where(AdapterVersion.adapter_id.in_(ids)))
    ))  # fmt: skip
    session.execute(delete(AdapterVersion).where(AdapterVersion.adapter_id.in_(ids)))
    n = session.execute(delete(Adapter).where(Adapter.owner_id.in_(owners))).rowcount
    session.execute(delete(User).where(User.hf_username.like(f"{USER_PREFIX}%")))
    session.commit()
    return n


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Arguments (defaults to ``sys.argv``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--embed-batch", type=int, default=256)
    parser.add_argument("--purge", action="store_true", help="Delete earlier synthetic rows first")
    args = parser.parse_args(argv)
    settings = get_settings()
    db = settings.database_url.rsplit("/", 1)[-1]
    if db == "lorahouse":
        print("refusing to write synthetic rows into the 'lorahouse' database; use a dedicated DB", file=sys.stderr)
        return 2
    with make_sessionmaker(make_engine(settings.database_url))() as session:
        if args.purge:
            print(f"purged {purge(session)} synthetic adapters")
        started = time.perf_counter()
        totals = generate(session, args.count, random.Random(args.seed), args.embed_batch)
    print(f"wrote {totals} into {db} in {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
