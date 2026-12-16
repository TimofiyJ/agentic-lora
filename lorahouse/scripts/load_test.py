"""Closed-loop HTTP load test of the read paths against spec §13.1 targets.

Each scenario (``search``, ``browse``, ``get_adapter``, ``get_pool``, ``compat``) runs
for a fixed duration at each concurrency level: ``C`` async workers share one
``httpx.AsyncClient``. With ``--think 0`` (default) they send requests back to back
(closed loop, a saturation test); with ``--think S`` each worker is a session that
waits an exponential think time of mean ``S`` seconds between requests. Reports
p50/p95/p99 latency, errors and throughput per cell, and optionally writes JSON.

Setup gathers listed refs by browsing ``GET /v1/adapters`` and creates (or reuses)
a 16-member pool owned by the key's user. The key needs ``read`` and ``write``;
raise the server's ``LH_RATE_LIMITS`` or the run measures the limiter instead.

Usage::

    LH_API_KEY=lh_... .venv/bin/python scripts/load_test.py --base-url http://127.0.0.1:8181 \\
        --profile-id <uuid> --concurrency 1,10,50,100 --duration 30 [--json out.json]
"""

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

QWEN = "Qwen/Qwen2.5-7B-Instruct"
POOL_NAME = "loadtest-pool"
TARGETS_P95 = {"search": 300.0, "browse": 300.0, "get_adapter": 100.0, "get_pool": 100.0, "compat": 200.0}
TARGETS_P99 = {"search": 800.0, "browse": 800.0}
QUERIES = [
    "convert questions to sql", "write python functions", "summarize legal contracts", "medical note extraction",
    "translate to german", "fix grammar", "function calling for apis", "math word problems", "classify support tickets",
    "extract invoice fields", "answer questions about case law", "radiology report summary", "smiles chemistry",
    "threat intel log analysis", "chat assistant for refunds", "polite email rewrite", "postgres query generation",
    "step by step reasoning", "protein function question answering", "tax calculations", "typescript code completion",
    "named entity recognition json", "plain language rewrite of privacy policy", "tutoring for exams",
    "bfcl tool use", "sentiment of product reviews", "earnings report summary", "translate ui strings to japanese",
    "sql", "code", "legal", "regex", "summarization of meeting notes", "insurance claim extraction",
]  # fmt: skip
TASKS = ["text-to-sql", "code-generation", "summarization", "extraction", "question-answering", "translation",
         "rewriting", "tool-use", "math", "classification"]  # fmt: skip
DOMAINS = ["general", "medical", "legal", "finance", "code", "cybersecurity", "education", "customer-support"]
LICENSES = ["Apache-2.0", "MIT", "CC-BY-4.0"]


@dataclass
class Cell:
    """Results of one scenario at one concurrency."""

    scenario: str
    concurrency: int
    latencies_ms: list[float] = field(default_factory=list)
    errors: dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def pct(self, p: float) -> float:
        """Latency percentile in ms (nearest rank)."""
        if not self.latencies_ms:
            return float("nan")
        xs = sorted(self.latencies_ms)
        return xs[min(len(xs) - 1, max(0, int(round(p / 100 * len(xs))) - 1))]

    def summary(self) -> dict[str, Any]:
        """Row for the report."""
        n = len(self.latencies_ms) + sum(self.errors.values())
        return {
            "scenario": self.scenario, "concurrency": self.concurrency, "requests": n,
            "ok": len(self.latencies_ms), "errors": dict(self.errors),
            "rps": round(n / self.elapsed_s, 1) if self.elapsed_s else 0.0,
            "p50": round(self.pct(50), 1), "p95": round(self.pct(95), 1), "p99": round(self.pct(99), 1),
            "mean": round(statistics.fmean(self.latencies_ms), 1) if self.latencies_ms else None,
            "target_p95": TARGETS_P95.get(self.scenario), "target_p99": TARGETS_P99.get(self.scenario),
        }  # fmt: skip


class Workload:
    """Request generators sharing setup data."""

    def __init__(self, client: httpx.AsyncClient, profile_id: str | None, rng: random.Random) -> None:
        self.client = client
        self.profile_id = profile_id
        self.rng = rng
        self.refs: list[str] = []
        self.qwen_refs: list[str] = []
        self.pool_path = ""

    async def setup(self, n_refs: int) -> None:
        """Collect listed refs and ensure the load-test pool exists."""
        cursor = None
        while len(self.refs) < n_refs:
            params: dict[str, Any] = {"sort": "newest", "limit": 50}
            if cursor:
                params["cursor"] = cursor
            r = await self.client.get("/v1/adapters", params=params)
            r.raise_for_status()
            body = r.json()
            for item in body["items"]:
                self.refs.append(item["ref"])
                if item["base_model"] == QWEN and item["rank"] is not None and item["rank"] <= 64:
                    self.qwen_refs.append(item["ref"])
            cursor = body.get("next_cursor")
            if not cursor:
                break
        members = [{"adapter": ref, "alias": f"m{i}"} for i, ref in enumerate(self.qwen_refs[:16])]
        r = await self.client.post("/v1/pools", json={"name": POOL_NAME, "base_model": QWEN, "members": members,
                                                      "description": "load test"})  # fmt: skip
        if r.status_code == 201:
            self.pool_path = f"/v1/pools/{r.json()['ref']}"
        else:
            r = await self.client.get("/v1/pools", params={"q": POOL_NAME})
            r.raise_for_status()
            self.pool_path = f"/v1/pools/{r.json()['items'][0]['ref']}"
        print(f"setup: {len(self.refs)} refs ({len(self.qwen_refs)} qwen<=r64), pool {self.pool_path}")

    def search(self) -> Awaitable[httpx.Response]:
        """Mixed search: plain q, q+filters, q+profile badges, filtered browse, full browse."""
        rng = self.rng
        roll = rng.random()
        params: dict[str, Any] = {"limit": 20}
        if roll < 0.95:
            params["q"] = rng.choice(QUERIES)
        if 0.45 <= roll < 0.95 or roll >= 0.98:
            if rng.random() < 0.5:
                params["task"] = rng.choice(TASKS)
            if rng.random() < 0.4:
                params["domain"] = rng.choice(DOMAINS)
            if rng.random() < 0.2:
                params["license"] = rng.choice(LICENSES)
            if rng.random() < 0.2:
                params["rank_max"] = rng.choice([16, 32, 64])
            if rng.random() < 0.3:
                params["base_model"] = QWEN
        if 0.70 <= roll < 0.95 and self.profile_id:
            params["profile"] = self.profile_id
        return self.client.get("/v1/adapters", params=params)

    def browse(self) -> Awaitable[httpx.Response]:
        """No ``q``: the web catalog page, optionally filtered and sorted."""
        rng = self.rng
        params: dict[str, Any] = {"limit": 20, "sort": rng.choice(["relevance", "newest", "eval", "name"])}
        if rng.random() < 0.5:
            params["task"] = rng.choice(TASKS)
        if rng.random() < 0.3:
            params["domain"] = rng.choice(DOMAINS)
        if rng.random() < 0.2 and self.profile_id:
            params["profile"] = self.profile_id
        return self.client.get("/v1/adapters", params=params)

    def get_adapter(self) -> Awaitable[httpx.Response]:
        """Detail of a random listed adapter."""
        ref = self.rng.choice(self.refs).split("@")[0]
        return self.client.get(f"/v1/adapters/{ref}")

    def get_pool(self) -> Awaitable[httpx.Response]:
        """The load-test pool, half the time with per-member compat."""
        params = {"profile_id": self.profile_id} if self.profile_id and self.rng.random() < 0.5 else None
        return self.client.get(self.pool_path, params=params)

    def compat(self) -> Awaitable[httpx.Response]:
        """32 random refs against the profile."""
        refs = self.rng.sample(self.refs, 32)
        return self.client.post("/v1/compat", json={"adapters": refs, "profile_id": self.profile_id})


async def run_cell(
    make: Callable[[], Awaitable[httpx.Response]], cell: Cell, duration: float, think: float, rng: random.Random
) -> None:
    """Drive ``cell.concurrency`` workers for ``duration`` seconds (``think`` = mean pause, 0 = closed loop)."""
    deadline = time.perf_counter() + duration

    async def worker() -> None:
        if think:
            await asyncio.sleep(rng.uniform(0, think))
        while time.perf_counter() < deadline:
            t0 = time.perf_counter()
            try:
                r = await make()
                ms = (time.perf_counter() - t0) * 1000
                if r.status_code < 400:
                    cell.latencies_ms.append(ms)
                else:
                    cell.errors[str(r.status_code)] = cell.errors.get(str(r.status_code), 0) + 1
            except httpx.HTTPError as exc:
                cell.errors[type(exc).__name__] = cell.errors.get(type(exc).__name__, 0) + 1
            if think:
                await asyncio.sleep(rng.expovariate(1 / think))

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(cell.concurrency)))
    cell.elapsed_s = time.perf_counter() - started


def _print(rows: list[dict[str, Any]]) -> None:
    head = f"{'scenario':<12}{'C':>5}{'req':>7}{'rps':>8}{'p50':>8}{'p95':>8}{'p99':>8}  {'target':<16}errors"
    print(head)
    for r in rows:
        target = f"p95<{r['target_p95']:.0f}" + (f" p99<{r['target_p99']:.0f}" if r["target_p99"] else "")
        ok = r["p95"] < r["target_p95"] and (r["target_p99"] is None or r["p99"] < r["target_p99"])
        print(f"{r['scenario']:<12}{r['concurrency']:>5}{r['requests']:>7}{r['rps']:>8}{r['p50']:>8}{r['p95']:>8}"
              f"{r['p99']:>8}  {target + (' ok' if ok else ' MISS'):<16}{r['errors'] or ''}")  # fmt: skip


async def main_async(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run setup, warm-up and every scenario × concurrency cell."""
    limits = httpx.Limits(max_connections=max(args.concurrency) + 10, max_keepalive_connections=max(args.concurrency))
    headers = {"Authorization": f"Bearer {args.key}"}
    async with httpx.AsyncClient(base_url=args.base_url, headers=headers, timeout=args.timeout, limits=limits) as client:
        wl = Workload(client, args.profile_id, random.Random(args.seed))
        await wl.setup(args.refs)
        rows = []
        for scenario in args.scenarios:
            make = getattr(wl, scenario)
            await run_cell(make, Cell(scenario, 4), args.warmup, 0.0, wl.rng)
            for c in args.concurrency:
                cell = Cell(scenario, c)
                await run_cell(make, cell, args.duration, args.think, wl.rng)
                rows.append(cell.summary())
                _print([rows[-1]])
        return rows


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Arguments (defaults to ``sys.argv``).

    Returns:
        Process exit code: 0 when every cell meets its target, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8181")
    parser.add_argument("--key", default=os.environ.get("LH_API_KEY"), help="API key (default $LH_API_KEY)")
    parser.add_argument("--profile-id", default=os.environ.get("LH_PROFILE_ID"))
    parser.add_argument("--concurrency", default="1,10,50,100", type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--scenarios", default="search,browse,get_adapter,get_pool,compat", type=lambda s: s.split(","))
    parser.add_argument("--duration", type=float, default=30.0, help="Seconds per cell")
    parser.add_argument("--think", type=float, default=0.0, help="Mean think time per session in seconds; 0 = closed loop")
    parser.add_argument("--warmup", type=float, default=3.0, help="Seconds of warm-up per scenario")
    parser.add_argument("--refs", type=int, default=500, help="Listed refs to collect in setup")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--json", help="Write the result rows to this file")
    args = parser.parse_args(argv)
    if not args.key:
        parser.error("--key or LH_API_KEY is required")
    rows = asyncio.run(main_async(args))
    print()
    _print(rows)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=2)
    ok = all(r["p95"] < r["target_p95"] and (r["target_p99"] is None or r["p99"] < r["target_p99"]) for r in rows)
    return 0 if ok and not any(r["errors"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
