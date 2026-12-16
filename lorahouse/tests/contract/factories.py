"""Row factories for pool, pull-job and runner tests (adapters are inserted directly; ingest is workstream A)."""

import hashlib
import uuid

from sqlalchemy.orm import Session

from lorahouse.models import Adapter, AdapterVersion, ServerProfile, User
from lorahouse.models.enums import AdapterStatus, Dtype, IngestSource, VersionStatus

QWEN = "Qwen/Qwen2.5-7B-Instruct"
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
AM_REPO = "pavan01729/adaptive-minds-loras"
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def sha40(seed: str) -> str:
    """Deterministic 40-hex revision."""
    return hashlib.sha1(seed.encode()).hexdigest()


def weights_bytes(subfolder: str | None, revision: str | None) -> bytes:
    """Fake safetensors content served by the stubbed ``hf_hub_download`` for one pinned source."""
    return f"{subfolder}@{revision}".encode()


def make_adapter(
    session: Session,
    owner: User,
    name: str,
    *,
    namespace: str = "curated",
    base_model: str = QWEN,
    rank: int = 32,
    status: AdapterStatus = AdapterStatus.listed,
    versions: int = 1,
    repo: str = AM_REPO,
) -> tuple[Adapter, list[AdapterVersion]]:
    """Insert a listed adapter with ``versions`` valid versions in ``repo``/``qwen2.5-7b/<name>``."""
    adapter = Adapter(
        namespace=namespace,
        name=name,
        owner_id=owner.id,
        status=status,
        description=f"{name} adapter for tests",
        base_model=base_model,
        task="text-generation",
        domains=["general"],
        tags=[name],
        license="MIT",
        card_capability_summary=f"Handles {name} tasks with a short\nanswer",
        card_use_when=[f"user asks about {name}"],
        card_avoid_when=["anything else"],
        card_example_inputs=["a", "b"],
        card_output_format="Plain text",
        card_system_prompt=f"You are the {name} expert.",
    )
    session.add(adapter)
    session.flush()
    rows = []
    for v in range(1, versions + 1):
        revision, subfolder = sha40(f"{namespace}/{name}@{v}"), f"qwen2.5-7b/{name.replace('-', '_')}"
        row = AdapterVersion(
            adapter_id=adapter.id,
            version=v,
            status=VersionStatus.valid,
            ingest_source=IngestSource.register,
            hf_repo_id=repo,
            hf_revision=revision,
            hf_subfolder=subfolder,
            peft_type="LORA",
            r=rank,
            lora_alpha=rank * 2,
            target_modules=MODULES,
            base_model_name_or_path=base_model,
            safetensors_sha256=hashlib.sha256(weights_bytes(subfolder, revision)).hexdigest(),
            size_bytes=1000,
            tensor_count=10,
            dtype=Dtype.BF16,
            config_json={"r": rank, "target_modules": MODULES},
            created_by=owner.id,
        )
        session.add(row)
        rows.append(row)
    session.flush()
    adapter.latest_version_id = rows[-1].id
    session.flush()
    return adapter, rows


def make_profile(
    session: Session,
    owner: User,
    *,
    base_model: str = QWEN,
    max_loras: int = 4,
    max_lora_rank: int = 64,
    controller_url: str = "http://controller.test",
    name: str | None = None,
) -> ServerProfile:
    """Insert a server profile owned by ``owner``."""
    profile = ServerProfile(
        owner_id=owner.id,
        name=name or f"gpu-{uuid.uuid4().hex[:6]}",
        base_model=base_model,
        max_lora_rank=max_lora_rank,
        max_loras=max_loras,
        supported_target_modules=MODULES,
        controller_url=controller_url,
        runner_adapters_dir="/data/lorahouse",
        vllm_adapters_dir="/data/lorahouse",
        adapters_yaml_path="/app/adapters.yaml",
    )
    session.add(profile)
    session.flush()
    return profile
