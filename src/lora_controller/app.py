"""LoRA Controller — FastAPI service wrapping vLLM's dynamic LoRA endpoints.

Adds a registry, LRU eviction, and auto-load on inference on top of vLLM's
native load/unload API.

Environment variables:
    VLLM_URL:         vLLM server URL (default: http://localhost:8000)
    ADAPTERS_CONFIG:  Path to adapters.yaml (default: adapters.yaml)
    MAX_LORAS:        Max simultaneous adapters (default: 4)
    MAX_LORA_RANK:    Max adapter rank accepted in the registry; match vLLM's
                      --max-lora-rank (default: 64)
    ADAPTERS_DIR:     Where pinned HF adapter sources are downloaded; must be
                      readable by vLLM at the same path (default: ./adapter_cache)
    VLLM_TIMEOUT:     HTTP timeout in seconds (default: 30)
    CONTROLLER_HF_TOKEN: Hugging Face token for pinned HF downloads; may be
                      set in .env. Falls back to ``HF_TOKEN`` from the real
                      process environment, then to huggingface_hub's stored
                      login token.

A ``.env`` file is loaded for the variables above without overriding the
process environment. ``HF_TOKEN`` and ``HUGGING_FACE_HUB_TOKEN`` in ``.env``
are ignored, so a repo-root ``.env`` written for other tools never silently
authenticates the controller's downloads; use ``CONTROLLER_HF_TOKEN`` instead.

Pinned HF downloads fetch only ``adapter_config.json`` and
``adapter_model.safetensors`` (see ``sources.py``). An adapter's optional
``sha256`` is checked against the safetensors file; a mismatch deletes the
cached copy and fails the load with 502 ``sha256_mismatch``. The load
response carries ``download_ms`` (null when nothing was downloaded).

Prompt templates:
    An adapter with a non-empty ``prompt_template`` (must contain ``{prompt}``,
    validated on PUT /registry/adapters and reload) is served on /infer by
    rendering the template and sending the result verbatim to vLLM's
    /v1/completions, so it replaces the base model's chat template and
    ``raw_completion`` is ignored. ``{prompt}`` becomes the request prompt and
    ``{system_prompt}`` the adapter's ``system_prompt``; substitution is a
    single pass, so braces in either value (or any other braces in the
    template) are kept literally. ``system_prompt`` is only used through that
    placeholder. ``InferRequest.raw=True`` skips the template; adapters without
    one behave exactly as before.
"""

import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager

import httpx
from dotenv import dotenv_values, find_dotenv
from fastapi import FastAPI, Header, HTTPException, Query

_HF_TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _load_dotenv_without_hf_token() -> None:
    """Load ``.env`` like ``load_dotenv()`` (no override), skipping HF token variables."""
    for key, value in dotenv_values(find_dotenv()).items():
        if value is not None and key not in _HF_TOKEN_VARS and key not in os.environ:
            os.environ[key] = value


_load_dotenv_without_hf_token()

from .client import VLLMClient
from .models import AdapterMeta, AdapterStatus, InferRequest, LoadAdapterRequest
from .registry import AdapterRegistry, RegistryConflict, RegistryError
from .scheduler import AdapterScheduler
from .sources import AdapterSourceError, AdapterSourceResolver, ResolvedSource

log = logging.getLogger("uvicorn.error").getChild("lora_controller")


registry: AdapterRegistry
scheduler: AdapterScheduler
vllm: VLLMClient
resolver: AdapterSourceResolver
load_lock: asyncio.Lock

_SOURCE_FIELDS = ("path", "hf_repo", "revision", "subfolder", "sha256", "passthrough", "base_model")
_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{(prompt|system_prompt)\}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global registry, scheduler, vllm, resolver, load_lock
    registry = AdapterRegistry(
        os.getenv("ADAPTERS_CONFIG", "adapters.yaml"),
        max_lora_rank=int(os.getenv("MAX_LORA_RANK", "64")),
    )
    scheduler = AdapterScheduler(int(os.getenv("MAX_LORAS", "4")))
    vllm = VLLMClient(os.getenv("VLLM_URL", "http://localhost:8000"), float(os.getenv("VLLM_TIMEOUT", "30")))
    resolver = AdapterSourceResolver(
        os.getenv("ADAPTERS_DIR", "./adapter_cache"),
        token=os.getenv("CONTROLLER_HF_TOKEN") or os.getenv("HF_TOKEN") or None,
    )
    load_lock = asyncio.Lock()
    yield


app = FastAPI(
    title="LoRA Controller",
    description="Adapter pool service wrapping vLLM's dynamic LoRA management",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/adapters", response_model=list[AdapterStatus])
def list_adapters():
    """List all registered adapters with their current GPU load status."""
    loaded = scheduler.all_loaded()
    return [
        AdapterStatus(
            name=name,
            description=meta.description,
            rank=meta.rank,
            base_model=meta.base_model,
            tags=meta.tags,
            loaded=name in loaded,
            last_used=loaded[name].last_used if name in loaded else None,
            use_count=loaded[name].use_count if name in loaded else 0,
        )
        for name, meta in registry.all().items()
    ]


@app.get("/adapters/loaded")
def list_loaded():
    """Return adapters currently resident on GPU.

    The planner calls this to know what is available without a load penalty.
    """
    return {
        name: {
            "loaded_at": state.loaded_at.isoformat(),
            "last_used": state.last_used.isoformat(),
            "use_count": state.use_count,
            "rank": state.meta.rank,
            "description": state.meta.description,
        }
        for name, state in scheduler.all_loaded().items()
    }


@app.get("/adapters/{name}", response_model=AdapterStatus)
def get_adapter(name: str):
    """Return status for a single adapter.

    Args:
        name: Adapter name as defined in adapters.yaml.

    Raises:
        HTTPException: 404 if the adapter is not in the registry.
    """
    meta = _require(name)
    state = scheduler.get(name)
    return AdapterStatus(
        name=name,
        description=meta.description,
        rank=meta.rank,
        base_model=meta.base_model,
        tags=meta.tags,
        loaded=scheduler.is_loaded(name),
        last_used=state.last_used if state else None,
        use_count=state.use_count if state else 0,
    )


@app.post("/adapters/{name}/load")
async def load_adapter(name: str, body: LoadAdapterRequest | None = None):
    """Load an adapter into vLLM GPU memory, evicting LRU if at capacity.

    The request body is optional; send none, or ``{"load_inplace": true}`` to
    hot-swap weights. Loading an already-loaded adapter is a no-op returning
    ``already_loaded``. Capacity check, eviction and load run under one lock,
    so concurrent loads never exceed ``MAX_LORAS``.

    A passthrough adapter (``meta.passthrough``) has no real LoRA weights —
    it routes straight to the base model — so no vLLM load call is made,
    but it still occupies a scheduler slot and shows up as "loaded" like
    any other adapter.

    Args:
        name: Adapter name to load.
        body: Optional request body carrying the ``load_inplace`` flag.

    Returns:
        ``{"status": "loaded" | "already_loaded", "adapter": name,
        "download_ms": int | None}``; ``download_ms`` is set only when HF
        files were fetched for this load.

    Raises:
        HTTPException: 404 if the adapter is not in the registry, 502 if its
            pinned HF source cannot be downloaded or fails the sha256 check.
    """
    status, download_ms = await _ensure_loaded(name, load_inplace=body.load_inplace if body else False)
    return {"status": status, "adapter": name, "download_ms": download_ms}


@app.post("/adapters/{name}/unload")
async def unload_adapter(name: str):
    """Unload an adapter from vLLM GPU memory.

    Args:
        name: Adapter name to unload.
    """
    async with load_lock:
        if not scheduler.is_loaded(name):
            return {"status": "not_loaded", "adapter": name}
        await _evict(name)
    return {"status": "unloaded", "adapter": name}


@app.post("/infer/{adapter_name}")
async def infer(adapter_name: str, body: InferRequest):
    """Run inference with a specific adapter, auto-loading it if needed.

    Passthrough adapters (``meta.passthrough``) route to their own
    ``base_model`` instead of the adapter name, since vLLM never has a LoRA
    registered under that name. If the adapter has a ``prompt_template`` and
    ``body.raw`` is False, the rendered template is sent to /v1/completions.

    Args:
        adapter_name: Adapter to use. Auto-loaded (with LRU eviction) if not on GPU.
        body: Inference request parameters.

    Raises:
        HTTPException: 404 if the adapter is not in the registry.
    """
    meta = _require(adapter_name)

    if not scheduler.is_loaded(adapter_name):
        await _ensure_loaded(adapter_name)

    model_name = meta.base_model if meta.passthrough else adapter_name
    use_template = bool(meta.prompt_template) and not body.raw

    if use_template or body.raw_completion:
        result = await vllm.completions(
            model=model_name,
            prompt=_render_template(meta, body.prompt) if use_template else body.prompt,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            stop=body.stop,
            repetition_penalty=body.repetition_penalty,
        )
    else:
        chat_result = await vllm.chat_completions(
            model=model_name,
            prompt=body.prompt,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            stop=body.stop,
            repetition_penalty=body.repetition_penalty,
            system_prompt=meta.system_prompt,
        )
        # Normalize to the /v1/completions shape so callers can always read
        # choices[0]["text"] regardless of which vLLM endpoint served the request.
        result = {
            **chat_result,
            "choices": [
                {**c, "text": c["message"]["content"]} for c in chat_result["choices"]
            ],
        }
    scheduler.touch(adapter_name)
    return result


@app.post("/registry/reload")
def reload_registry():
    """Hot-reload adapters.yaml without restarting the service.

    The whole file is parsed and validated before it replaces the registry.

    Raises:
        HTTPException: 422 if the file is missing or invalid; the previous
            registry stays active.
    """
    try:
        count = registry.reload()
    except (RegistryError, FileNotFoundError) as e:
        raise HTTPException(status_code=422, detail=f"Reload rejected, previous registry kept: {e}")
    return {"status": "reloaded", "adapter_count": count}


@app.get("/registry/adapters", response_model=dict[str, AdapterMeta])
def list_registry_entries():
    """Return the full registry entries (all AdapterMeta fields) keyed by name."""
    return registry.all()


@app.get("/registry/adapters/{name}", response_model=AdapterMeta)
def get_registry_entry(name: str):
    """Return the full registry entry for one adapter.

    Args:
        name: Adapter name.

    Raises:
        HTTPException: 404 if the adapter is not in the registry.
    """
    return _require(name)


@app.put("/registry/adapters/{name}")
async def upsert_registry_entry(
    name: str,
    meta: AdapterMeta,
    expected_path: str | None = Query(default=None, description="Fail with 409 unless the existing entry has this path."),
    if_match: str | None = Header(default=None, description="Same as expected_path; '*' disables the check."),
    if_none_match: str | None = Header(default=None, description="'*' makes the call create-only (409 if it exists)."),
):
    """Create or replace an adapter entry and persist it to adapters.yaml.

    Comments and ordering in the file are preserved. If the adapter is loaded
    and its weights source changed, it is unloaded so the next load picks up
    the new weights; otherwise its stored metadata is refreshed in place.

    Args:
        name: Adapter name.
        meta: Adapter metadata.
        expected_path: Optional precondition on the existing entry's path.
        if_match: Optional precondition, equivalent to ``expected_path``.
        if_none_match: ``*`` to require that the adapter does not exist yet.

    Returns:
        ``{"status": "created" | "updated", "adapter": name, "unloaded": bool}``.

    Raises:
        HTTPException: 409 on a failed precondition, 422 on invalid name,
            entry or rank above ``MAX_LORA_RANK``.
    """
    expected = expected_path if expected_path is not None else _match_header(if_match)
    async with load_lock:
        try:
            previous = registry.upsert(name, meta, expected_path=expected, create_only=if_none_match == "*")
        except RegistryConflict as e:
            raise HTTPException(status_code=409, detail=str(e))
        except RegistryError as e:
            raise HTTPException(status_code=422, detail=str(e))
        unloaded = False
        state = scheduler.get(name)
        if state is not None:
            if _source_changed(state.meta, meta):
                await _evict_or_502(name, "registry updated but unloading stale weights failed")
                unloaded = True
            else:
                scheduler.update_meta(name, meta)
    return {"status": "created" if previous is None else "updated", "adapter": name, "unloaded": unloaded}


@app.delete("/registry/adapters/{name}")
async def delete_registry_entry(
    name: str,
    expected_path: str | None = Query(default=None, description="Fail with 409 unless the entry has this path."),
    if_match: str | None = Header(default=None, description="Same as expected_path; '*' disables the check."),
):
    """Unregister an adapter, unloading it from vLLM first if it is loaded.

    Args:
        name: Adapter name.
        expected_path: Optional precondition on the entry's path.
        if_match: Optional precondition, equivalent to ``expected_path``.

    Returns:
        ``{"status": "deleted", "adapter": name, "unloaded": bool}``.

    Raises:
        HTTPException: 404 if not registered, 409 on a failed precondition,
            502 if vLLM refuses the unload (entry kept).
    """
    expected = expected_path if expected_path is not None else _match_header(if_match)
    async with load_lock:
        meta = registry.get(name)
        if meta is not None and expected is not None and meta.path != expected:
            raise HTTPException(status_code=409, detail=f"adapter '{name}' has path '{meta.path}', expected '{expected}'")
        unloaded = False
        if scheduler.is_loaded(name):
            await _evict_or_502(name, "unload failed, adapter kept in registry")
            unloaded = True
        try:
            registry.delete(name, expected_path=expected)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Adapter '{name}' not in registry")
        except RegistryConflict as e:
            raise HTTPException(status_code=409, detail=str(e))
        except RegistryError as e:
            raise HTTPException(status_code=422, detail=str(e))
    return {"status": "deleted", "adapter": name, "unloaded": unloaded}


@app.get("/health")
async def health():
    """Return service health, vLLM reachability and capacity settings."""
    return {
        "status": "ok",
        "vllm_reachable": await vllm.health(),
        "loaded_adapters": len(scheduler.loaded_names()),
        "max_loras": scheduler.max_loras,
        "max_lora_rank": registry.max_lora_rank,
        "adapters_dir": str(resolver.adapters_dir),
        "registered_adapters": len(registry.all()),
    }


def _require(name: str) -> AdapterMeta:
    """Return an adapter's metadata or raise 404.

    Args:
        name: Adapter name.

    Raises:
        HTTPException: 404 if the adapter is not in the registry.
    """
    meta = registry.get(name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Adapter '{name}' not in registry")
    return meta


async def _resolve(name: str, meta: AdapterMeta) -> ResolvedSource:
    """Return the vLLM ``lora_path`` for an adapter, downloading pinned HF sources.

    Args:
        name: Adapter name, used in logs.
        meta: Adapter metadata.

    Returns:
        The resolved source with its ``download_ms``.

    Raises:
        HTTPException: 502 if the HF source cannot be resolved or verified;
            the detail starts with the error code, e.g. ``sha256_mismatch:``.
    """
    if meta.passthrough:
        return ResolvedSource(meta.path)
    try:
        source = await resolver.resolve(meta)
    except AdapterSourceError as e:
        log.warning("adapter %s source failed: %s", name, e)
        raise HTTPException(status_code=502, detail=str(e))
    if source.download_ms is not None:
        log.info("adapter %s downloaded from %s in download_ms=%d", name, meta.hf_repo, source.download_ms)
    return source


async def _ensure_loaded(name: str, load_inplace: bool = False) -> tuple[str, int | None]:
    """Load an adapter if needed, evicting the LRU adapter when at capacity.

    HF downloads happen before taking the load lock so a slow download does
    not block other loads; the capacity check, eviction and vLLM load are
    serialized.

    Args:
        name: Adapter name.
        load_inplace: Passed to vLLM to hot-swap weights.

    Returns:
        ``("loaded" | "already_loaded", download_ms)``; ``download_ms`` is
        None unless HF files were fetched during this call.

    Raises:
        HTTPException: 404 if not registered, 502 if the HF source fails.
    """
    if scheduler.is_loaded(name):
        return "already_loaded", None
    meta = _require(name)
    source = await _resolve(name, meta)
    download_ms = source.download_ms
    async with load_lock:
        if scheduler.is_loaded(name):
            return "already_loaded", download_ms
        current = _require(name)
        if current != meta:
            meta, source = current, await _resolve(name, current)
            if source.download_ms is not None:
                download_ms = (download_ms or 0) + source.download_ms
        lora_path = source.path
        if scheduler.at_capacity():
            victim = scheduler.eviction_candidate()
            if victim:
                await _evict(victim)
        if not meta.passthrough:
            vllm_meta = meta if lora_path == meta.path else meta.model_copy(update={"path": lora_path})
            await vllm.load_adapter(name, vllm_meta, load_inplace=load_inplace)
        scheduler.record_load(name, meta)
    log.info("adapter %s loaded (download_ms=%s)", name, download_ms)
    return "loaded", download_ms


async def _evict(name: str) -> None:
    """Unload an adapter from vLLM and remove it from scheduler state.

    Callers must hold ``load_lock``.

    Args:
        name: Adapter name to evict.
    """
    state = scheduler.get(name)
    if state is None or not state.meta.passthrough:
        await vllm.unload_adapter(name)
    scheduler.record_unload(name)


async def _evict_or_502(name: str, context: str) -> None:
    """Evict an adapter, mapping vLLM HTTP failures to a 502.

    Args:
        name: Adapter name to evict.
        context: Prefix for the error detail.

    Raises:
        HTTPException: 502 if vLLM rejects the unload.
    """
    try:
        await _evict(name)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"{context}: {e}")


def _render_template(meta: AdapterMeta, prompt: str) -> str:
    """Render an adapter's ``prompt_template`` for one request.

    Replaces ``{prompt}`` and ``{system_prompt}`` in a single pass, so
    placeholders or braces inside the substituted values are never expanded.

    Args:
        meta: Adapter metadata with a non-empty ``prompt_template``.
        prompt: Request prompt.

    Returns:
        The rendered prompt text.
    """
    values = {"prompt": prompt, "system_prompt": meta.system_prompt}
    return _TEMPLATE_PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], meta.prompt_template)


def _match_header(value: str | None) -> str | None:
    """Extract the expected path from an ``If-Match`` header value.

    Args:
        value: Raw header value.

    Returns:
        The unquoted path, or None if absent or ``*``.
    """
    if value is None:
        return None
    value = value.strip()
    if value.startswith("W/"):
        value = value[2:]
    value = value.strip('"')
    return None if value == "*" else value


def _source_changed(old: AdapterMeta, new: AdapterMeta) -> bool:
    """Return True if the weights an adapter resolves to may have changed.

    Args:
        old: Metadata the adapter was loaded with.
        new: New registry metadata.
    """
    return any(getattr(old, f) != getattr(new, f) for f in _SOURCE_FIELDS)
