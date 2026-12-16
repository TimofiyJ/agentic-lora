"""Fixtures for contract tests: the REAL ``lora_controller`` app (repo ``src/``) with vLLM mocked by respx.

The controller runs in-process through ``TestClient`` with ``ADAPTERS_CONFIG`` pointed at a temp
copy of the repo's ``adapters.yaml``; ``hf_hub_download`` is replaced so nothing hits the network
(respx also refuses any unmocked httpx call).
"""

import json
import shutil
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTROLLER_SRC = REPO_ROOT / "src"
if str(CONTROLLER_SRC) not in sys.path:
    sys.path.insert(0, str(CONTROLLER_SRC))

from lora_controller import app as controller_module  # noqa: E402
from lora_controller import sources as sources_module  # noqa: E402

from tests.contract.factories import weights_bytes  # noqa: E402

REPO_ADAPTERS_YAML = REPO_ROOT / "adapters.yaml"
VLLM_URL = "http://vllm.test"
CONTROLLER_URL = "http://controller.test"


@dataclass
class FakeVLLM:
    """State behind the respx routes standing in for vLLM's LoRA endpoints."""

    healthy: bool = True
    fail_loads: set[str] = field(default_factory=set)
    resident: set[str] = field(default_factory=set)
    loads: list[tuple[str, str]] = field(default_factory=list)
    unloads: list[str] = field(default_factory=list)

    def load(self, request: httpx.Request) -> httpx.Response:
        body = _json(request)
        if body["lora_name"] in self.fail_loads:
            return httpx.Response(500, json={"error": "CUDA out of memory"})
        self.loads.append((body["lora_name"], body["lora_path"]))
        self.resident.add(body["lora_name"])
        return httpx.Response(200, text="Success")

    def unload(self, request: httpx.Request) -> httpx.Response:
        name = _json(request)["lora_name"]
        self.unloads.append(name)
        self.resident.discard(name)
        return httpx.Response(200, text="Success")

    def chat(self, request: httpx.Request) -> httpx.Response:
        model = _json(request)["model"]
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": f"from {model}"}}]})


def _json(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content)


@pytest.fixture
def vllm() -> Iterator[FakeVLLM]:
    """Mock vLLM at ``VLLM_URL``; any other outbound httpx request fails the test."""
    fake = FakeVLLM()
    with respx.mock(base_url=VLLM_URL, assert_all_called=False) as router:
        router.get("/health").mock(side_effect=lambda _: httpx.Response(200 if fake.healthy else 503))
        router.post("/v1/load_lora_adapter").mock(side_effect=fake.load)
        router.post("/v1/unload_lora_adapter").mock(side_effect=fake.unload)
        router.post("/v1/chat/completions").mock(side_effect=fake.chat)
        yield fake


@pytest.fixture
def downloads(monkeypatch) -> list[dict[str, Any]]:
    """Replace ``hf_hub_download`` in the controller; records calls and writes files matching the factory sha256."""
    calls: list[dict[str, Any]] = []

    def hf_hub_download(repo_id, filename, subfolder=None, revision=None, local_dir=None, **kwargs):  # type: ignore[no-untyped-def]
        calls.append({"repo_id": repo_id, "filename": filename, "subfolder": subfolder, "revision": revision})
        target = Path(local_dir) / (subfolder or "") / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(weights_bytes(subfolder, revision) if filename.endswith(".safetensors") else b"{}")
        return str(target)

    monkeypatch.setattr(sources_module, "hf_hub_download", hf_hub_download)
    return calls


@pytest.fixture
def adapters_yaml(tmp_path) -> Path:
    """Temp copy of the repo ``adapters.yaml`` (hand-written, non-LoRA House entries)."""
    path = tmp_path / "adapters.yaml"
    shutil.copy(REPO_ADAPTERS_YAML, path)
    return path


@pytest.fixture
def start_controller(tmp_path, monkeypatch, adapters_yaml, vllm, downloads) -> Iterator[Callable[..., TestClient]]:
    """Factory: ``start_controller(max_loras=4)`` boots the real controller app and returns its client."""
    stack = ExitStack()

    def _start(max_loras: int = 4, max_lora_rank: int = 64) -> TestClient:
        monkeypatch.setenv("ADAPTERS_CONFIG", str(adapters_yaml))
        monkeypatch.setenv("ADAPTERS_DIR", str(tmp_path / "cache"))
        monkeypatch.setenv("MAX_LORAS", str(max_loras))
        monkeypatch.setenv("MAX_LORA_RANK", str(max_lora_rank))
        monkeypatch.setenv("VLLM_URL", VLLM_URL)
        monkeypatch.setenv("VLLM_TIMEOUT", "5")
        client = TestClient(controller_module.app, base_url=CONTROLLER_URL, raise_server_exceptions=False)
        return stack.enter_context(client)

    yield _start
    stack.close()
