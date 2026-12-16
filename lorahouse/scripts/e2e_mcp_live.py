"""Live MVP exit-criterion run: an agent, through MCP alone, searches, checks, pools, pulls and infers.

Drives the deployed MCP server over streamable HTTP with an API key, then calls the
controller's ``/infer/{alias}`` for each pool member. Needs the full stack (api, worker,
mcp, runner, lora_controller, vLLM). Prints a JSON report and exits non-zero on failure.

Usage:
    LORAHOUSE_API_KEY=lh_... python scripts/e2e_mcp_live.py \
        --mcp-url http://localhost:8190/mcp --controller-url http://localhost:8001 \
        --profile-id <uuid> [--pool e2e-agent-pool] [--keep]
"""

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from typing import Any

import httpx
from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

STEPS = [
    ("sql", "Write a SQL query from a natural-language question and a table schema",
     "Schema: employees(id, name, dept, salary). Question: average salary per department, highest first."),
    ("legal", "Explain a contract clause or legal concept in plain language",
     "What does an indemnification clause in a services contract do?"),
    ("medical", "Answer a medical knowledge question",
     "What is the first-line drug treatment for type 2 diabetes and how does it work?"),
]


def _structured(result: Any) -> dict[str, Any]:
    """Return a tool result's structured content, raising on tool errors.

    Args:
        result: A ``CallToolResult``.

    Returns:
        The structured content dict.

    Raises:
        RuntimeError: If the tool reported an error.
    """
    if result.is_error:
        text = " ".join(getattr(c, "text", "") for c in result.content)
        raise RuntimeError(text)
    return result.structured_content or {}


async def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the agent flow and return a report.

    Args:
        args: Parsed CLI arguments.

    Returns:
        A report dict with per-step timings and outputs.
    """
    key = os.environ["LORAHOUSE_API_KEY"]
    report: dict[str, Any] = {"steps": {}, "ok": False}
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {key}"},)
    async with Client(streamable_http_client(args.mcp_url, http_client=http)) as client:
        tools = await client.list_tools()
        report["tools"] = sorted(t.name for t in tools.tools)

        t0 = time.monotonic()
        profiles = _structured(await client.call_tool("list_server_profiles", {}))
        report["steps"]["list_server_profiles_ms"] = round((time.monotonic() - t0) * 1000)
        profile_ids = [p["id"] for p in profiles.get("profiles", profiles.get("items", []))]
        assert args.profile_id in profile_ids, f"profile {args.profile_id} not visible: {profile_ids}"

        members = []
        for alias, query, _ in STEPS:
            t0 = time.monotonic()
            found = _structured(await client.call_tool(
                "search_adapters", {"query": query, "profile_id": args.profile_id, "limit": 3}))
            ms = round((time.monotonic() - t0) * 1000)
            items = found.get("items") or found.get("results") or []
            assert items, f"no search results for {alias}"
            ref = items[0]["ref"]
            report["steps"][f"search_{alias}"] = {"ms": ms, "top3": [i["ref"] for i in items]}
            members.append({"ref": ref, "alias": alias, "preload_priority": len(members) + 1})

        t0 = time.monotonic()
        compat = _structured(await client.call_tool(
            "check_compatibility", {"refs": [m["ref"] for m in members], "profile_id": args.profile_id}))
        report["steps"]["check_compatibility"] = {"ms": round((time.monotonic() - t0) * 1000), "result": compat}
        results = compat.get("results", [])
        assert results and all(r["result"] != "fail" for r in results), f"compat failed: {compat}"

        pool_name = args.pool or f"e2e-{uuid.uuid4().hex[:6]}"
        t0 = time.monotonic()
        pool = _structured(await client.call_tool("create_pool", {
            "name": pool_name, "base_model": "Qwen/Qwen2.5-7B-Instruct", "members": members,
            "description": "MCP-only E2E pool"}))
        report["steps"]["create_pool"] = {"ms": round((time.monotonic() - t0) * 1000), "ref": pool.get("ref")}
        pool_ref = pool.get("ref") or f"{pool['namespace']}/{pool['name']}"

        t0 = time.monotonic()
        pulled = _structured(await client.call_tool("pull_pool", {
            "ref": pool_ref, "profile_id": args.profile_id, "wait_seconds": 300}))
        job_id = pulled.get("job_id")
        while pulled.get("status") in ("queued", "claimed", "running"):
            await asyncio.sleep(3)
            pulled = _structured(await client.call_tool("get_pull_job", {"job_id": job_id}))
        report["steps"]["pull_pool"] = {"ms": round((time.monotonic() - t0) * 1000), "result": pulled}
        assert pulled.get("status") == "succeeded", f"pull did not succeed: {pulled}"

    infer = {}
    async with httpx.AsyncClient(base_url=args.controller_url, timeout=300) as ctl:
        for alias, _, prompt in STEPS:
            t0 = time.monotonic()
            r = await ctl.post(f"/infer/{alias}", json={"prompt": prompt, "max_tokens": 160, "temperature": 0})
            r.raise_for_status()
            body = r.json()
            infer[alias] = {"ms": round((time.monotonic() - t0) * 1000),
                            "output": (body.get("output") or body.get("text") or json.dumps(body))[:400]}
        report["controller_loaded"] = sorted((await ctl.get("/adapters/loaded")).json())
    report["steps"]["infer"] = infer

    if not args.keep:
        async with Client(streamable_http_client(args.mcp_url, http_client=create_mcp_http_client(
                headers={"Authorization": f"Bearer {key}"}))) as client:
            unl = _structured(await client.call_tool("pull_pool", {
                "ref": pool_ref, "profile_id": args.profile_id, "action": "unload", "wait_seconds": 120}))
            report["steps"]["unload"] = unl.get("status")
    report["ok"] = True
    return report


def main() -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mcp-url", default="http://localhost:8190/mcp")
    p.add_argument("--controller-url", default="http://localhost:8001")
    p.add_argument("--profile-id", required=True)
    p.add_argument("--pool")
    p.add_argument("--keep", action="store_true", help="Leave the pool loaded")
    args = p.parse_args()
    try:
        report = asyncio.run(run(args))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return 1
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
