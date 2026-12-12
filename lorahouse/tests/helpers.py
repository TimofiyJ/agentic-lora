"""Plain helpers shared by tests (import as ``from tests.helpers import …``)."""

import re
import uuid

TEST_PEPPER = "p" * 40
ALL_SCOPES = ["read", "pull", "write", "delete"]

_UUID_PARAMS = {"key_id", "eval_id", "upload_id", "profile_id", "job_id", "user_id"}


def bearer(key: str) -> dict[str, str]:
    """Authorization header for an API key."""
    return {"Authorization": f"Bearer {key}"}


def fill_path(path: str) -> str:
    """Replace ``{param}`` placeholders with plausible values."""

    def value(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in _UUID_PARAMS:
            return str(uuid.uuid4())
        return {"v": "1", "filename": "adapter_config.json"}.get(name, "x")

    return re.sub(r"\{(\w+)\}", value, path)


def assert_envelope(resp, status: int, code: str | None = None) -> dict:  # type: ignore[no-untyped-def]
    """Assert an error envelope with the given status (and code) and return the error object."""
    assert resp.status_code == status, resp.text
    err = resp.json()["error"]
    assert set(err) >= {"code", "message", "request_id"}
    assert err["request_id"] == resp.headers["x-request-id"]
    if code is not None:
        assert err["code"] == code, err
    return err


QWEN = "Qwen/Qwen2.5-7B-Instruct"
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
ATTN_MLP = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def seed_listed_adapter(session, owner, name: str, **kw):  # type: ignore[no-untyped-def]
    """Insert an adapter with one valid version (and an optional primary eval) straight through the models.

    Adapter fields come from ``kw`` (``summary``, ``use_when``, ``examples``, ``description`` set the card);
    version fields from ``version`` (dict); ``eval`` (dict) adds a primary eval; ``embed`` (default True)
    embeds the card with the process embedder. Returns ``(adapter, version)``.
    """
    from lorahouse.models import Adapter, AdapterVersion, EvalResult
    from lorahouse.models.enums import AdapterStatus, VersionStatus
    from lorahouse.services.embeddings import embed_adapter

    version_kw = dict(kw.pop("version", {}))
    eval_kw = kw.pop("eval", None)
    embed = kw.pop("embed", True)
    summary = kw.pop("summary", f"Adapter {name} does a specific task well.")
    adapter = Adapter(
        namespace=kw.pop("namespace", "curated"), name=name, owner_id=owner.id,
        status=kw.pop("status", AdapterStatus.listed),
        description=kw.pop("description", f"{summary} " * 3),
        base_model=kw.pop("base_model", QWEN), task=kw.pop("task", "other"), domains=kw.pop("domains", ["general"]),
        tags=kw.pop("tags", []), license=kw.pop("license", "MIT"),
        license_commercial=kw.pop("license_commercial", True),
        card_capability_summary=summary, card_use_when=kw.pop("use_when", ["the task matches"]),
        card_avoid_when=kw.pop("avoid_when", ["anything else"]),
        card_example_inputs=kw.pop("examples", ["example one", "example two"]),
        card_output_format=kw.pop("output_format", "Plain text"), **kw,
    )
    session.add(adapter)
    session.flush()
    number = version_kw.pop("number", 1)
    modules = version_kw.pop("target_modules", ["q_proj", "v_proj"])
    version = AdapterVersion(
        adapter_id=adapter.id, version=number, status=version_kw.pop("status", VersionStatus.valid),
        ingest_source="register", hf_repo_id="seed/repo", hf_revision=uuid.uuid4().hex + "0" * 8,
        hf_subfolder=f"{name}/v{number}", peft_type="LORA", r=version_kw.pop("r", 16), lora_alpha=32,
        target_modules=modules, base_model_name_or_path=adapter.base_model,
        safetensors_sha256="a" * 64, size_bytes=version_kw.pop("size_bytes", 1000), tensor_count=4, dtype="BF16",
        config_json=version_kw.pop("config_json", {"target_modules": modules}), bias=version_kw.pop("bias", "none"),
        created_by=owner.id, **version_kw,
    )
    session.add(version)
    session.flush()
    if eval_kw:
        session.add(EvalResult(adapter_version_id=version.id, task=adapter.task, dataset="bench", metric="acc",
                               is_primary=True, **{"higher_is_better": True, **eval_kw}))
    if embed:
        embed_adapter(adapter)
    session.flush()
    return adapter, version
