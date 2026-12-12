"""Executes one pull job against ``lora_controller`` (spec §10.2).

Load: preflight → register each member (``PUT /registry/adapters/{name}``) →
capacity plan → sequential ``POST /adapters/{name}/load`` → verify. Unload: delete
the pool's LoRA House entries. Every step is reported as an event with its timing.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lorahouse.runner.clients import ControllerClient, ControllerError

OWNER_TAG = "lorahouse"
CONFLICT_PREFIX = "lh_"
SOURCE_KEYS = ("hf_repo", "revision", "subfolder")
SAFETENSORS_FILE = "adapter_model.safetensors"
LAZY_NOTE = "registered; the controller auto-loads it on /infer/{name} with LRU eviction"

Emit = Callable[..., None]


class JobFailed(Exception):
    """The whole job failed (e.g. controller unhealthy)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Member:
    """Runtime state of one manifest member during a job."""

    alias: str
    ref: str
    priority: int
    meta: dict[str, Any]
    name: str | None = None
    state: str | None = None
    download_ms: int | None = None
    load_ms: int | None = None
    note: str | None = None
    error_code: str | None = None

    def fail(self, code: str, note: str) -> None:
        """Mark the member failed."""
        self.state, self.error_code, self.note = "failed", code, note[:300]

    def result(self) -> dict[str, Any]:
        """``PullMemberResult`` body."""
        out = {"alias": self.alias, "ref": self.ref, "state": self.state or "failed", "name": self.name}
        for key in ("download_ms", "load_ms", "note", "error_code"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        return out


def owned(entry: dict[str, Any]) -> bool:
    """Whether a controller entry was written by LoRA House (carries the ``lorahouse`` tag)."""
    return OWNER_TAG in (entry.get("tags") or [])


def desired_meta(entry: dict[str, Any], sha256: str | None = None) -> dict[str, Any]:
    """Full ``AdapterMeta`` body for a manifest ``controller_entry`` (``path`` empty, pinned HF source).

    Args:
        entry: The manifest's controller entry.
        sha256: Fallback safetensors digest (the member's ``sha256`` map) for
            entries rendered before ``controller_entry.sha256`` existed.

    Returns:
        A dict with every ``AdapterMeta`` field, the ownership tag included.
    """
    tags = list(entry.get("tags") or [])
    if OWNER_TAG not in tags:
        tags.append(OWNER_TAG)
    return {
        "path": "",
        "hf_repo": entry.get("hf_repo"),
        "revision": entry.get("revision"),
        "subfolder": (entry.get("subfolder") or "").strip("/") or None,
        "sha256": entry.get("sha256") or sha256 or None,
        "description": entry["description"],
        "rank": entry["rank"],
        "base_model": entry["base_model"],
        "tags": tags,
        "passthrough": False,
        "system_prompt": entry.get("system_prompt") or "",
        "prompt_template": entry.get("prompt_template") or "",
    }


def _same(existing: dict[str, Any], desired: dict[str, Any], keys: tuple[str, ...] | None = None) -> bool:
    return all(existing.get(k) == desired[k] for k in (keys or tuple(desired)))


def _ms(start: float) -> int:
    return int((time.monotonic() - start) * 1000)


class JobExecutor:
    """Runs one job; ``emit(step, alias=None, status="ok", ms=None, message=None)`` reports events.

    Args:
        controller: Controller client.
        emit: Event callback.
    """

    def __init__(self, controller: ControllerClient, emit: Emit) -> None:
        self.controller = controller
        self.emit = emit
        self.warnings: list[dict[str, str]] = []

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        """Execute a job and build the ``RunnerComplete`` report.

        Args:
            job: ``RunnerJob`` payload (``job_id``, ``action``, ``options``, ``manifest``).

        Returns:
            The completion report.
        """
        options = job.get("options") or {}
        members = [
            Member(
                alias=m["alias"],
                ref=m["ref"],
                priority=m["preload_priority"],
                meta=desired_meta(m["controller_entry"], (m.get("sha256") or {}).get(SAFETENSORS_FILE)),
            )
            for m in sorted(job["manifest"]["members"], key=lambda m: (m["preload_priority"], m["alias"]))
        ]
        error_code: str | None = None
        health: dict[str, Any] | None = None
        try:
            health = self._preflight()
            if job["action"] == "unload":
                self._unload(members)
            else:
                self._load(members, health, options)
        except JobFailed as exc:
            error_code = exc.code
            for m in members:
                if m.state is None:
                    m.fail(exc.code, exc.message)
        try:
            health = self.controller.health()
        except ControllerError:
            pass
        failed = [m for m in members if m.state == "failed"]
        if error_code is not None or (members and len(failed) == len(members)):
            status = "failed"
            error_code = error_code or failed[0].error_code
        elif failed:
            status = "partial"
        else:
            status = "succeeded"
        report: dict[str, Any] = {
            "status": status,
            "members": [m.result() for m in members],
            "warnings": self.warnings,
            "error_code": error_code,
        }
        if health and isinstance(health.get("max_loras"), int):
            report["controller_health"] = {
                "max_loras": health["max_loras"],
                "loaded_adapters": int(health.get("loaded_adapters") or 0),
                "max_lora_rank": health.get("max_lora_rank"),
            }
        return report

    def _preflight(self) -> dict[str, Any]:
        start = time.monotonic()
        try:
            health = self.controller.health()
        except ControllerError as exc:
            self.emit("preflight", status="error", ms=_ms(start), message=str(exc))
            raise JobFailed("controller_unreachable", f"controller /health failed: {exc.detail}") from exc
        if health.get("status") != "ok" or not health.get("vllm_reachable"):
            self.emit("preflight", status="error", ms=_ms(start), message=f"unhealthy: {health}")
            raise JobFailed("controller_unhealthy", "controller or vLLM is not healthy")
        self.emit(
            "preflight",
            ms=_ms(start),
            message=f"max_loras={health.get('max_loras')} max_lora_rank={health.get('max_lora_rank')}",
        )
        return health

    def _snapshot(self, step: str) -> tuple[dict[str, Any], dict[str, Any]]:
        start = time.monotonic()
        try:
            registry, loaded = self.controller.registry(), self.controller.loaded()
        except ControllerError as exc:
            self.emit(step, status="error", ms=_ms(start), message=str(exc))
            raise JobFailed("controller_error", f"reading controller state failed: {exc.detail}") from exc
        self.emit(step, ms=_ms(start), message=f"{len(registry)} registered, {len(loaded)} loaded")
        return registry, loaded

    def _register(self, m: Member, registry: dict[str, Any], prefix_on_conflict: bool, max_rank: int | None) -> None:
        start = time.monotonic()
        if max_rank is not None and m.meta["rank"] > max_rank:
            m.fail("rank_exceeds_max", f"rank {m.meta['rank']} > controller max_lora_rank {max_rank}")
            self.emit("register", alias=m.alias, status="error", ms=_ms(start), message=m.note)
            return
        candidates = [m.alias, CONFLICT_PREFIX + m.alias] if prefix_on_conflict else [m.alias]
        for name in candidates:
            existing = registry.get(name)
            if existing is None or owned(existing):
                break
        else:
            m.fail("alias_conflict", f"'{candidates[-1]}' exists on the controller and was not written by LoRA House")
            self.emit("register", alias=m.alias, status="error", ms=_ms(start), message=m.note)
            return
        m.name = name
        if existing is not None and _same(existing, m.meta):
            self.emit("register", alias=m.alias, status="skipped", ms=_ms(start), message=f"'{name}' unchanged")
            return
        try:
            resp = self.controller.put_entry(name, m.meta, create_only=existing is None)
        except ControllerError as exc:
            if exc.status is None:
                raise JobFailed("controller_unreachable", exc.detail) from exc
            code = {409: "alias_conflict", 422: "controller_rejected"}.get(exc.status, "controller_error")
            m.fail(code, exc.detail)
            self.emit("register", alias=m.alias, status="error", ms=_ms(start), message=exc.detail)
            return
        registry[name] = m.meta
        self.emit("register", alias=m.alias, ms=_ms(start), message=f"'{name}' {resp.get('status')}")

    def _load(self, members: list[Member], health: dict[str, Any], options: dict[str, Any]) -> None:
        registry, loaded = self._snapshot("snapshot")
        prefix = options.get("on_alias_conflict") == "prefix"
        for m in members:
            self._register(m, registry, prefix, health.get("max_lora_rank"))
        registered = [m for m in members if m.state is None]
        pool_names = {m.name for m in registered}
        preload_opt = options.get("preload", "auto")
        if preload_opt == "none":
            preload: list[Member] = []
        elif isinstance(preload_opt, list):
            preload = [m for m in registered if m.alias in preload_opt]
        else:
            preload = list(registered)
        for m in registered:
            if m.name in loaded:
                m.state = "already_loaded"
        want = [m for m in preload if m.state is None]
        max_loras = int(health.get("max_loras") or 0)
        start = time.monotonic()
        if options.get("evict_non_pool"):
            target = max(min(len(preload), max_loras) - sum(1 for m in preload if m.state == "already_loaded"), 0)
            free = max_loras - len(loaded)
            non_pool = sorted((n for n in loaded if n not in pool_names), key=lambda n: loaded[n].get("last_used") or "")
            for victim in non_pool[: max(target - free, 0)]:
                t0 = time.monotonic()
                try:
                    self.controller.unload(victim)
                except ControllerError as exc:
                    self.emit("evict", alias=victim, status="error", ms=_ms(t0), message=exc.detail)
                    continue
                free += 1
                self.emit("evict", alias=victim, ms=_ms(t0), message="non-pool adapter unloaded (evict_non_pool)")
            n_new = min(target, max(free, 0))
        else:
            n_new = min(len(want), max(max_loras - len(loaded), 0))
        to_load = want[:n_new]
        self.emit("plan", ms=_ms(start), message=f"load {len(to_load)}, lazy {len(registered) - len(to_load)}, "
                  f"max_loras={max_loras}, loaded={len(loaded)}")
        if len(registered) > max_loras:
            self.warnings.append(
                {"code": "exceeds_max_loras", "message": f"{len(registered)} members > max_loras {max_loras}"}
            )
        if len(to_load) < len(want):
            self.warnings.append(
                {
                    "code": "insufficient_free_slots",
                    "message": f"{len(want) - len(to_load)} members registered lazily: {max_loras - len(loaded)} free slots"
                    + ("" if options.get("evict_non_pool") else " (evict_non_pool=false keeps other adapters)"),
                }
            )
        for m in to_load:
            t0 = time.monotonic()
            try:
                resp = self.controller.load(m.name or m.alias)
            except ControllerError as exc:
                if exc.status is None:
                    raise JobFailed("controller_unreachable", exc.detail) from exc
                m.fail("controller_load_failed", exc.detail)
                self.emit("load", alias=m.alias, status="error", ms=_ms(t0), message=exc.detail)
                continue
            m.load_ms = _ms(t0)
            m.download_ms = resp.get("download_ms")
            m.state = "already_loaded" if resp.get("status") == "already_loaded" else "loaded"
            msg = f"{resp.get('status')}" + (f" (download {m.download_ms} ms)" if m.download_ms is not None else "")
            self.emit("load", alias=m.alias, ms=m.load_ms, message=msg)
        for m in registered:
            if m.state is None:
                m.state = "registered_lazy"
                reason = "not in preload set" if m not in preload else "exceeds free capacity"
                m.note = f"{reason}; {LAZY_NOTE.format(name=m.name)}"
        self._verify(registered)

    def _verify(self, members: list[Member]) -> None:
        start = time.monotonic()
        try:
            resident = self.controller.loaded()
        except ControllerError as exc:
            self.emit("verify", status="error", ms=_ms(start), message=exc.detail)
            return
        missing = [m for m in members if m.state in ("loaded", "already_loaded") and m.name not in resident]
        for m in missing:
            m.fail("not_resident", "loaded but missing from /adapters/loaded (evicted concurrently?)")
        self.emit(
            "verify",
            status="error" if missing else "ok",
            ms=_ms(start),
            message=f"{len(resident)} resident" + (f"; missing {[m.alias for m in missing]}" if missing else ""),
        )

    def _unload(self, members: list[Member]) -> None:
        registry, _ = self._snapshot("snapshot")
        for m in members:
            start = time.monotonic()
            for name in (m.alias, CONFLICT_PREFIX + m.alias):
                entry = registry.get(name)
                if entry is not None and owned(entry) and _same(entry, m.meta, SOURCE_KEYS):
                    break
            else:
                m.state, m.note = "skipped", "no LoRA House entry with this source on the controller"
                self.emit("unregister", alias=m.alias, status="skipped", ms=_ms(start), message=m.note)
                continue
            m.name = name
            try:
                resp = self.controller.delete_entry(name)
            except ControllerError as exc:
                if exc.status is None:
                    raise JobFailed("controller_unreachable", exc.detail) from exc
                if exc.status == 404:
                    m.state, m.note = "skipped", "already removed"
                    self.emit("unregister", alias=m.alias, status="skipped", ms=_ms(start), message=m.note)
                    continue
                m.fail("controller_error", exc.detail)
                self.emit("unregister", alias=m.alias, status="error", ms=_ms(start), message=exc.detail)
                continue
            m.state = "removed"
            m.note = "unloaded and removed" if resp.get("unloaded") else "removed"
            self.emit("unregister", alias=m.alias, ms=_ms(start), message=f"'{name}' {m.note}")
