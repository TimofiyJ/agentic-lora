"""Build ``src/lorahouse/seed/adaptive_minds.yaml`` from the HF repo and ``benchmarks/am_catalog.yaml``.

Anonymous, read-only HF access: resolves ``main`` to a commit SHA, lists the
``qwen2.5-7b/`` adapter folders at that SHA, reads each ``adapter_config.json``
(observed base model and rank, informational only) and writes one entry per
folder. Adapters described in ``am_catalog.yaml`` get full capability cards; the
rest get ``card: draft`` with fields inferred from the folder name only.
Hand-written entries in the existing file (``card: full`` or any entry with ``use_when``) are preserved.

Usage::

    .venv/bin/python scripts/build_seed_adaptive_minds.py [--revision main] [--catalog PATH] [--out PATH]
"""

import argparse
import concurrent.futures as cf
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, get_session, hf_hub_url
from huggingface_hub.hf_api import RepoFile, RepoFolder
from huggingface_hub.utils import build_hf_headers

from lorahouse.services.validators import TAG_PATTERN
from lorahouse.vocab import DOMAINS, TASKS

ROOT = Path(__file__).resolve().parents[1]
REPO = "pavan01729/adaptive-minds-loras"
FOLDER = "qwen2.5-7b"
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_OUT = ROOT / "src" / "lorahouse" / "seed" / "adaptive_minds.yaml"
DEFAULT_CATALOG = ROOT.parent / "benchmarks" / "am_catalog.yaml"
REQUIRED_FILES = ("adapter_config.json", "adapter_model.safetensors")

FULL_CARDS: dict[str, dict[str, Any]] = {
    "qwen25_sql_v1": {
        "task": "text-to-sql",
        "domains": ["code"],
        "tags": ["sql", "query", "join", "group-by", "schema"],
        "capability_summary": "Translates natural-language questions into executable SQL queries over a schema given in the prompt.",
        "use_when": [
            "You need a SQL query that answers a natural-language question",
            "The relevant table schema can be included in the prompt",
            "The query needs joins, filters, grouping or aggregation",
        ],
        "avoid_when": [
            "No schema is available and table or column names would have to be guessed",
            "Database administration, index tuning or query-plan analysis",
            "Graph or RDF query languages such as Cypher, SPARQL or GraphQL",
        ],
        "example_inputs": [
            "Schema: employees(id, name, dept_id, salary), departments(id, name). "
            "Question: average salary per department, highest first.",
            "Schema: orders(id, customer_id, total, created_at). Question: how many orders were placed in March 2024?",
        ],
        "output_format": "A single SQL query, optionally wrapped in a sql code block.",
    },
    "qwen25_medicine_v1": {
        "task": "question-answering",
        "domains": ["medical"],
        "tags": ["clinical", "healthcare", "diagnosis", "pharmacology"],
        "capability_summary": "Answers clinical and medical questions with evidence-based reasoning grounded in healthcare knowledge.",
        "use_when": [
            "Clinical or medical knowledge questions such as diagnosis, pharmacology or physiology",
            "Explaining conditions, treatments or drug mechanisms",
            "Medical exam style multiple-choice questions",
        ],
        "avoid_when": [
            "Real patient-care decisions without review by a qualified clinician",
            "Emergencies that need immediate professional help",
            "Non-medical questions, including general biology research",
        ],
        "example_inputs": [
            "A 54-year-old presents with crushing chest pain radiating to the left arm. "
            "What is the most likely diagnosis and the first-line workup?",
            "What is the mechanism of action of metformin and its main contraindication?",
        ],
        "output_format": "A concise clinical answer in prose; names the chosen option for multiple-choice questions.",
    },
    "qwen25_legal_v1_grpo": {
        "task": "classification",
        "domains": ["legal"],
        "tags": ["contracts", "clauses", "law", "liability"],
        "training_method": "grpo",
        "capability_summary": "Interprets legal documents, classifies contract clauses and drafts precise legal text.",
        "use_when": [
            "Classifying a contract clause by type, for example indemnity, termination or liability",
            "Explaining what a legal provision means and its obligations",
            "Drafting or tightening a clause in formal legal language",
        ],
        "avoid_when": [
            "Jurisdiction-specific legal advice that a lawyer must give",
            "Case-law research that needs citations to real judgments",
            "Non-legal text such as code or financial statements",
        ],
        "example_inputs": [
            "Classify this clause: 'Either party may terminate this Agreement upon thirty days written notice.'",
            "Explain the liability exposure created by: 'Supplier shall indemnify Customer against all losses "
            "arising from any breach of this Agreement.'",
        ],
        "output_format": "A clause label or a short legal analysis in prose; drafted clauses as plain text.",
    },
    "qwen25_chem_v1_grpo": {
        "task": "question-answering",
        "domains": ["chemistry", "science"],
        "tags": ["molecule", "reaction", "compound", "smiles", "formula"],
        "training_method": "grpo",
        "capability_summary": "Answers chemistry questions, writes SMILES strings and predicts reaction products with mechanism-grounded reasoning.",
        "use_when": [
            "Chemistry knowledge questions about compounds, bonding or reactions",
            "Converting a molecule name to a SMILES string or reading one",
            "Predicting the product of a named reaction",
        ],
        "avoid_when": [
            "Lab safety or synthesis guidance for hazardous substances",
            "Molecule property optimisation, for example QED, which needs a dedicated optimiser",
            "Questions outside chemistry",
        ],
        "example_inputs": [
            "Give the SMILES for acetylsalicylic acid.",
            "What is the major product when propene reacts with HBr in the presence of peroxides? Explain the mechanism.",
        ],
        "output_format": "A short answer with reasoning; SMILES strings and formulas inline.",
    },
    "qwen25_finance_v1": {
        "task": "question-answering",
        "domains": ["finance"],
        "tags": ["economics", "market", "revenue", "investment", "sec-filings", "ratios"],
        "capability_summary": "Analyzes financial data, interprets SEC filings and computes financial ratios.",
        "use_when": [
            "Computing ratios such as margins, ROE or debt-to-equity from given figures",
            "Interpreting sections of a 10-K, 10-Q or earnings release",
            "Explaining finance and market concepts",
        ],
        "avoid_when": [
            "Personalised investment advice or trading recommendations",
            "Questions that need live market data",
            "Accounting tasks that need the full ledger rather than a summary",
        ],
        "example_inputs": [
            "Revenue was $4.2B and net income $630M. Compute the net margin and comment on it.",
            "What does an increase in days sales outstanding from 38 to 52 suggest about a company?",
        ],
        "output_format": "A short financial analysis in prose with the computed figures.",
    },
    "qwen25_biology_v1": {
        "task": "question-answering",
        "domains": ["biology", "science"],
        "tags": ["genetics", "cell", "ecology", "biochemistry"],
        "capability_summary": "Answers biology questions covering genetics, cell biology, ecology and biochemistry.",
        "use_when": [
            "Biology knowledge questions on genetics, cells, ecology or biochemistry",
            "Explaining a biological process step by step",
            "Biology exam style multiple-choice questions",
        ],
        "avoid_when": [
            "Clinical diagnosis or treatment questions",
            "Wet-lab protocols that need verified procedures",
            "Questions outside the life sciences",
        ],
        "example_inputs": [
            "Explain how a nonsense mutation affects the resulting protein.",
            "Which organelle is the site of the Krebs cycle, and what are its main products?",
        ],
        "output_format": "A scientifically accurate answer in prose.",
    },
    "qwen25_cti_v1_grpo": {
        "task": "classification",
        "domains": ["cybersecurity"],
        "tags": ["threat-intelligence", "security", "vulnerability", "attack", "mitre-attack"],
        "training_method": "grpo",
        "capability_summary": "Analyzes cyber threat intelligence and classifies security incidents, threats and attack techniques.",
        "use_when": [
            "Classifying an incident or alert by threat type or attack technique",
            "Summarising a threat report into actors, techniques and indicators",
            "Explaining a vulnerability or attack pattern",
        ],
        "avoid_when": [
            "Writing detection rules such as Snort or YARA signatures",
            "Live incident response that needs access to real systems",
            "Producing offensive tooling or exploit code",
        ],
        "example_inputs": [
            "An attacker sent emails with a macro-enabled document that downloaded a second-stage payload. "
            "Which MITRE ATT&CK technique is this?",
            "Classify this alert: repeated failed SSH logins from many IPs followed by one success.",
        ],
        "output_format": "A threat or technique label with a short justification.",
    },
}

DRAFT_RULES: tuple[tuple[str, str, str, list[str], list[str]], ...] = (
    (r"med-refl", "medical reasoning with reflection", "reasoning", ["medical"], ["clinical", "reflection"]),
    (r"medical_genetics", "medical genetics questions", "question-answering", ["medical", "biology"], ["genetics"]),
    (r"flowertune_med|medicine", "medical question answering", "question-answering", ["medical"], ["clinical"]),
    (r"duckdb", "DuckDB SQL generation", "text-to-sql", ["code"], ["sql", "duckdb"]),
    (r"(^|_)sql", "text-to-SQL generation", "text-to-sql", ["code"], ["sql"]),
    (r"cypher", "Cypher graph query generation", "code-generation", ["code"], ["cypher", "graph-query"]),
    (r"sparql", "SPARQL query generation", "code-generation", ["code"], ["sparql", "knowledge-graph"]),
    (r"graphql", "GraphQL query generation", "code-generation", ["code"], ["graphql"]),
    (r"promql", "PromQL query generation", "code-generation", ["code"], ["promql", "observability"]),
    (r"observability", "observability queries and configuration", "code-generation", ["code"], ["observability", "devops"]),
    (r"kubectl", "kubectl command generation", "code-generation", ["code"], ["kubernetes", "kubectl", "devops"]),
    (r"k8s_manifest|kubernetes", "Kubernetes manifest generation", "code-generation", ["code"], ["kubernetes", "devops"]),
    (r"helm", "Helm chart template generation", "code-generation", ["code"], ["helm", "kubernetes", "devops"]),
    (r"docker_compose", "Docker Compose file generation", "code-generation", ["code"], ["docker", "docker-compose", "devops"]),
    (r"dockerfile", "Dockerfile generation", "code-generation", ["code"], ["docker", "devops"]),
    (r"terraform", "Terraform configuration generation", "code-generation", ["code"], ["terraform", "infrastructure-as-code"]),
    (r"cloudformation", "AWS CloudFormation template generation", "code-generation", ["code"], ["cloudformation", "aws", "infrastructure-as-code"]),
    (r"makefile", "Makefile generation", "code-generation", ["code"], ["makefile", "build"]),
    (r"cron", "cron expression generation", "code-generation", ["code"], ["cron", "scheduling"]),
    (r"bash", "Bash shell command generation", "code-generation", ["code"], ["bash", "shell"]),
    (r"json_schema", "JSON Schema generation", "code-generation", ["code"], ["json-schema"]),
    (r"openapi", "OpenAPI specification generation", "code-generation", ["code"], ["openapi", "api"]),
    (r"latex", "LaTeX table generation", "code-generation", ["code"], ["latex", "tables"]),
    (r"mermaid", "Mermaid diagram generation", "code-generation", ["code"], ["mermaid", "diagrams"]),
    (r"regex", "regular expression generation", "code-generation", ["code"], ["regex"]),
    (r"leetcode", "LeetCode-style Python problem solving", "code-generation", ["code"], ["python", "algorithms"]),
    (r"python_exec", "Python code execution reasoning", "code-generation", ["code"], ["python", "execution"]),
    (r"code_completion", "code completion", "code-generation", ["code"], ["code-completion"]),
    (r"dataframe", "dataframe and data-science code", "code-generation", ["code"], ["pandas", "data-science"]),
    (r"kernel", "GPU kernel programming", "code-generation", ["code"], ["kernels", "gpu"]),
    (r"lua", "Lua programming", "code-generation", ["code"], ["lua"]),
    (r"rust", "Rust programming", "code-generation", ["code"], ["rust"]),
    (r"racket", "Racket programming", "code-generation", ["code"], ["racket", "lisp"]),
    (r"(^|_)r_v", "R programming", "code-generation", ["code"], ["r-lang", "statistics"]),
    (r"verilog", "Verilog hardware description", "code-generation", ["code"], ["verilog", "hardware"]),
    (r"solidity", "Solidity smart contract generation", "code-generation", ["code"], ["solidity", "smart-contracts"]),
    (r"snort", "Snort IDS rule generation", "code-generation", ["cybersecurity", "code"], ["snort", "ids-rules"]),
    (r"yara", "YARA rule generation", "code-generation", ["cybersecurity", "code"], ["yara", "malware"]),
    (r"cti", "cyber threat intelligence analysis", "classification", ["cybersecurity"], ["threat-intelligence"]),
    (r"bfcl|funccall", "function calling", "tool-use", ["general"], ["function-calling"]),
    (r"general_agent", "general agent tool use", "tool-use", ["general"], ["agent"]),
    (r"qed", "molecule QED optimisation", "other", ["chemistry"], ["qed", "molecule-optimisation"]),
    (r"smiles", "SMILES molecule generation", "other", ["chemistry"], ["smiles", "molecule"]),
    (r"chem", "chemistry question answering", "question-answering", ["chemistry", "science"], ["chemistry"]),
    (r"biology", "biology question answering", "question-answering", ["biology", "science"], ["biology"]),
    (r"astrophysics", "astrophysics question answering", "question-answering", ["science"], ["astrophysics", "physics"]),
    (r"quantum", "quantum physics and computing", "question-answering", ["science"], ["quantum"]),
    (r"theorem", "theorem proving", "math", ["science"], ["theorem-proving", "proofs"]),
    (r"math_reasoning", "mathematical reasoning", "math", ["education"], ["math"]),
    (r"case_law", "case-law questions", "question-answering", ["legal"], ["case-law"]),
    (r"legal", "legal analysis", "classification", ["legal"], ["contracts"]),
    (r"econometrics", "econometrics questions", "question-answering", ["finance"], ["econometrics"]),
    (r"economics", "economics questions", "question-answering", ["finance"], ["economics"]),
    (r"finance", "financial analysis", "question-answering", ["finance"], ["finance"]),
    (r"marketing", "marketing questions", "question-answering", ["other"], ["marketing"]),
    (r"global_facts", "global facts trivia", "question-answering", ["education"], ["trivia"]),
    (r"history", "history questions", "question-answering", ["education"], ["history"]),
    (r"philosophy", "philosophy questions", "question-answering", ["education"], ["philosophy"]),
    (r"psychology", "psychology questions", "question-answering", ["education"], ["psychology"]),
    (r"sociology", "sociology questions", "question-answering", ["education"], ["sociology"]),
    (r"music_theory", "music theory questions", "question-answering", ["education"], ["music-theory"]),
    (r"pii", "PII detection and redaction", "extraction", ["general"], ["pii", "privacy"]),
    (r"query_rewriter", "search query rewriting", "rewriting", ["general"], ["query-rewriting", "search"]),
    (r"router", "routing queries to domain experts", "classification", ["general"], ["routing"]),
    (r"reasoning", "general reasoning", "reasoning", ["general"], ["reasoning"]),
)


def slug(folder: str) -> str:
    """Lowercase a folder name into a LoRA House name candidate (``[a-z0-9-]``).

    Args:
        folder: HF folder name.

    Returns:
        The slug.
    """
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", folder.lower())).strip("-")


def names_for(folders: list[str]) -> dict[str, str]:
    """Pick a unique name per folder, dropping a ``_v1``/``_v1_grpo`` suffix when that stays unique.

    Args:
        folders: Folder names.

    Returns:
        ``{folder: name}``.
    """
    short = {f: slug(re.sub(r"_v1(_grpo)?$", "", f)) for f in folders}
    counts: dict[str, int] = {}
    for name in short.values():
        counts[name] = counts.get(name, 0) + 1
    out = {f: (short[f] if counts[short[f]] == 1 or short[f] == slug(f) else slug(f)) for f in folders}
    if len(set(out.values())) != len(out):
        raise SystemExit(f"name collision: {sorted(out.values())}")
    for name in out.values():
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", name):
            raise SystemExit(f"invalid name {name!r}")
    return out


def variant_note(folder: str) -> tuple[str | None, list[str], str | None]:
    """Describe a training-stage suffix in the folder name.

    Args:
        folder: Folder name.

    Returns:
        ``(training_method, extra_tags, note)``.
    """
    low = folder.lower()
    method = "grpo" if "grpo" in low else "dpo" if "dpo" in low else "sft" if "sft" in low else None
    tags: list[str] = []
    notes: list[str] = []
    if re.search(r"_s[12]$", low):
        notes.append(f"Intermediate training stage {low[-1]} checkpoint.")
        tags.append("checkpoint")
    if re.search(r"step\d+", low):
        notes.append("Early training-step checkpoint.")
        tags.append("checkpoint")
    if re.search(r"hacked|stuck|cpt|midtrain|warm", low):
        notes.append("Experimental run (per the folder name).")
        tags.append("experimental")
    return method, tags, " ".join(notes) or None


def draft_fields(folder: str) -> dict[str, Any]:
    """Infer task, domains, tags and a summary from the folder name only.

    Args:
        folder: Folder name.

    Returns:
        Entry fields for a draft card.
    """
    low = folder.lower()
    for pattern, topic, task, domains, tags in DRAFT_RULES:
        if re.search(pattern, low):
            break
    else:
        topic, task, domains, tags = folder.replace("_", " "), "other", ["other"], []
    method, extra, note = variant_note(folder)
    summary = f"Draft card: {topic} adapter, inferred from the folder name '{folder}' only. Not yet verified by a curator."
    out: dict[str, Any] = {
        "task": task,
        "domains": domains,
        "tags": list(dict.fromkeys([*tags, *extra])),
        "training_method": method,
        "topic": topic,
        "capability_summary": summary[:200],
    }
    if note:
        out["notes"] = note
    return out


def list_folders(api: HfApi, sha: str) -> tuple[list[str], dict[str, set[str]]]:
    """List adapter folders under ``qwen2.5-7b/`` and the files directly inside each.

    Args:
        api: Anonymous HF client.
        sha: Pinned commit.

    Returns:
        ``(folder_names, {folder: {filename}})``.
    """
    top = api.list_repo_tree(REPO, path_in_repo=FOLDER, recursive=False, revision=sha)
    folders = sorted(item.path.split("/")[-1] for item in top if isinstance(item, RepoFolder))
    files: dict[str, set[str]] = {f: set() for f in folders}
    for item in api.list_repo_tree(REPO, path_in_repo=FOLDER, recursive=True, revision=sha):
        parts = item.path.split("/")
        if isinstance(item, RepoFile) and len(parts) == 3 and parts[1] in files:
            files[parts[1]].add(parts[2])
    return folders, files


def read_configs(sha: str, folders: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch each folder's ``adapter_config.json`` anonymously.

    Args:
        sha: Pinned commit.
        folders: Folder names.

    Returns:
        ``{folder: config}`` (empty dict when unreadable).
    """

    def fetch(folder: str) -> tuple[str, dict[str, Any]]:
        url = hf_hub_url(REPO, f"{FOLDER}/{folder}/adapter_config.json", revision=sha)
        resp = get_session().get(url, headers=build_hf_headers(token=False), follow_redirects=True, timeout=30)
        try:
            return folder, resp.json() if resp.status_code == 200 else {}
        except ValueError:
            return folder, {}

    with cf.ThreadPoolExecutor(8) as pool:
        return dict(pool.map(fetch, folders))


def observed(config: dict[str, Any]) -> dict[str, Any]:
    """Informational ``adapter_config.json`` values recorded at build time."""
    return {
        "base_model_name_or_path": config.get("base_model_name_or_path"),
        "peft_type": config.get("peft_type"),
        "r": config.get("r"),
        "target_modules": len(config.get("target_modules") or []) or None,
    }


def config_warnings(obs: dict[str, Any]) -> list[str]:
    """Notes for curators about config values that the ingest validators or compat checks will surface."""
    out = []
    base = obs.get("base_model_name_or_path") or ""
    if base.startswith("/") and "instruct" not in base.lower():
        out.append(f"adapter_config names a local non-Instruct base path ({base}); confirm the base model (spec Q8).")
    if (obs.get("r") or 0) > 64:
        out.append(f"Rank {obs['r']} exceeds max_lora_rank 64 of the local-qwen profile.")
    return out


class _NoAliases(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def full_entry(folder: str, catalog: dict[str, Any]) -> dict[str, Any]:
    """Merge a hand-written card with the ``am_catalog.yaml`` description and system prompt.

    Args:
        folder: Folder name.
        catalog: The ``am_catalog.yaml`` adapter entry.

    Returns:
        Entry fields for a full card.
    """
    card = dict(FULL_CARDS[folder])
    method = card.pop("training_method", None)
    return {
        "task": card.pop("task"),
        "domains": card.pop("domains"),
        "tags": card.pop("tags"),
        "training_method": method,
        "description": (
            f"{catalog['description']} Adaptive Minds '{catalog['name']}' expert LoRA for Qwen2.5-7B-Instruct "
            f"(folder {FOLDER}/{folder}), as used by the Adaptive Minds router and the LoRA House benchmarks."
        ),
        **card,
        "system_prompt": catalog.get("system_prompt"),
    }


def check_entry(entry: dict[str, Any]) -> None:
    """Fail the build on vocabulary or length errors the ingest validators would reject."""
    assert entry["task"] in TASKS, entry
    assert all(d in DOMAINS for d in entry["domains"]) and 1 <= len(entry["domains"]) <= 3, entry
    assert len(entry["tags"]) <= 10 and all(TAG_PATTERN.match(t) for t in entry["tags"]), entry
    assert 20 <= len(entry["capability_summary"]) <= 200, entry["capability_summary"]


def main() -> None:
    """Resolve the SHA, list folders, merge cards and write the YAML."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", default="main", help="Branch, tag or SHA to pin (default: main)")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    api = HfApi(token=False)
    info = api.model_info(REPO, revision=args.revision)
    sha = info.sha
    assert sha and re.fullmatch(r"[0-9a-f]{40}", sha), sha
    folders, files = list_folders(api, sha)
    configs = read_configs(sha, folders)
    catalog = {
        item["hf_subdir"].split("/")[-1]: item
        for item in (yaml.safe_load(args.catalog.read_text()) or {}).get("lora_adapters", [])
    }
    missing = sorted(set(catalog) - set(FULL_CARDS)) + sorted(set(catalog) - set(folders))
    if missing:
        raise SystemExit(f"catalog adapters without a card or folder: {missing}")
    previous: dict[str, dict[str, Any]] = {}
    if args.out.exists():
        old = yaml.safe_load(args.out.read_text()) or {}
        previous = {e["subfolder"]: e for e in old.get("adapters", []) if e.get("card") == "full" or e.get("use_when")}

    names = names_for(folders)
    entries: list[dict[str, Any]] = []
    for folder in folders:
        subfolder = f"{FOLDER}/{folder}"
        entry: dict[str, Any] = {"name": names[folder], "subfolder": subfolder}
        if folder in catalog:
            entry |= {"card": "full", **full_entry(folder, catalog[folder])}
        elif subfolder in previous:
            entry |= {k: v for k, v in previous[subfolder].items() if k not in ("name", "subfolder", "observed", "skip")}
        else:
            entry |= {"card": "draft", **draft_fields(folder)}
        missing_files = [f for f in REQUIRED_FILES if f not in files[folder]]
        if missing_files or not configs[folder].get("peft_type"):
            entry["skip"] = f"not a PEFT LoRA folder (missing {', '.join(missing_files) or 'peft_type'})"
        entry["observed"] = observed(configs[folder])
        warnings = config_warnings(entry["observed"])
        new_warnings = [w for w in warnings if w not in (entry.get("notes") or "")]
        if new_warnings:
            entry["notes"] = " ".join(filter(None, [entry.get("notes"), *new_warnings]))
        check_entry(entry)
        entries.append({k: v for k, v in entry.items() if v is not None})

    doc = {
        "source": {
            "hf_repo": REPO,
            "revision": sha,
            "requested_revision": args.revision,
            "resolved_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "folder": FOLDER,
            "folder_count": len(folders),
        },
        "defaults": {
            "namespace": "curated",
            "base_model": BASE_MODEL,
            "license": "MIT",
            "upstream_author": "pavan01729",
            "languages": ["en"],
        },
        "server_profile": {
            "name": "local-qwen",
            "engine_version": "0.28.0",
            "base_model": BASE_MODEL,
            "max_loras": 4,
            "max_lora_rank": 64,
            "controller_url": "http://localhost:8001",
            "runner_adapters_dir": "/data/lorahouse",
            "vllm_adapters_dir": "/data/lorahouse",
            "adapters_yaml_path": "/app/adapters.yaml",
        },
        "adapters": entries,
    }
    header = (
        "# Adaptive Minds seed catalog for LoRA House (spec US10, §14 M6, Q7-Q9).\n"
        "# Generated by scripts/build_seed_adaptive_minds.py; hand-written cards (full, or drafts with use_when) are preserved on rebuild.\n"
        "# `observed` is informational (adapter_config.json at the pinned revision); validation happens at ingest.\n"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header + yaml.dump(doc, Dumper=_NoAliases, sort_keys=False, allow_unicode=True, width=120))
    full = sum(e["card"] == "full" for e in entries)
    skipped = sum("skip" in e for e in entries)
    print(f"{len(entries)} folders at {sha}: {full} full cards, {len(entries) - full} drafts, {skipped} skipped -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
