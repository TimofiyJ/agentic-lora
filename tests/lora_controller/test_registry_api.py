import asyncio
import shutil
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from lora_controller import app as app_module
from lora_controller import sources as sources_module

REPO_ADAPTERS_YAML = Path(__file__).resolve().parents[2] / "adapters.yaml"

HF_ENTRY = {
    "hf_repo": "pavan01729/adaptive-minds-loras",
    "revision": "3f9ce1",
    "subfolder": "qwen2.5-7b/qwen25_sql_v1",
    "description": "Translates questions into SQL.",
    "rank": 32,
    "base_model": "Qwen/Qwen2.5-7B-Instruct",
    "tags": ["sql", "lorahouse"],
}


class FakeVLLM:
    """Records vLLM load/unload calls and the peak number of resident LoRAs."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.resident: set[str] = set()
        self.peak = 0
        self.loads: list[tuple[str, str]] = []
        self.unloads: list[str] = []

    async def load_adapter(self, name, meta, load_inplace=False):
        await asyncio.sleep(self.delay)
        self.resident.add(name)
        self.peak = max(self.peak, len(self.resident))
        self.loads.append((name, meta.path))

    async def unload_adapter(self, name):
        await asyncio.sleep(self.delay)
        self.resident.discard(name)
        self.unloads.append(name)

    async def health(self):
        return True


@pytest.fixture
def env(tmp_path, monkeypatch):
    config = tmp_path / "adapters.yaml"
    shutil.copy(REPO_ADAPTERS_YAML, config)
    monkeypatch.setenv("ADAPTERS_CONFIG", str(config))
    monkeypatch.setenv("ADAPTERS_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MAX_LORA_RANK", "64")
    monkeypatch.setenv("MAX_LORAS", "2")
    return tmp_path


@pytest.fixture
def fake_vllm():
    return FakeVLLM()


@pytest.fixture
def client(env, fake_vllm, monkeypatch):
    with TestClient(app_module.app) as c:
        monkeypatch.setattr(app_module.vllm, "load_adapter", fake_vllm.load_adapter)
        monkeypatch.setattr(app_module.vllm, "unload_adapter", fake_vllm.unload_adapter)
        monkeypatch.setattr(app_module.vllm, "health", fake_vllm.health)
        yield c


@pytest.fixture
def fake_download(monkeypatch):
    calls = []

    def snapshot_download(repo_id, revision=None, allow_patterns=None, local_dir=None, **kwargs):
        calls.append({"repo_id": repo_id, "revision": revision, "allow_patterns": allow_patterns, "local_dir": local_dir})
        for pattern in allow_patterns or []:
            (Path(local_dir) / pattern.removesuffix("/*")).mkdir(parents=True, exist_ok=True)
        return local_dir

    monkeypatch.setattr(sources_module, "snapshot_download", snapshot_download)
    return calls


def test_health_reports_rank_dir_and_registry_count(client, env):
    body = client.get("/health").json()
    assert body["max_loras"] == 2
    assert body["max_lora_rank"] == 64
    assert body["adapters_dir"] == str((env / "cache").resolve())
    assert body["registered_adapters"] == 6


def test_put_get_delete_round_trip_preserves_file(client, env):
    config = env / "adapters.yaml"
    original = config.read_text()

    resp = client.put("/registry/adapters/sql", json=HF_ENTRY)
    assert resp.status_code == 200
    assert resp.json() == {"status": "created", "adapter": "sql", "unloaded": False}
    assert client.get("/registry/adapters/sql").json()["subfolder"] == HF_ENTRY["subfolder"]
    assert "sql" in {a["name"] for a in client.get("/adapters").json()}
    assert "# sql adapter disabled" in config.read_text()

    resp = client.put("/registry/adapters/sql", json={**HF_ENTRY, "description": "v2"})
    assert resp.json()["status"] == "updated"

    resp = client.delete("/registry/adapters/sql")
    assert resp.json() == {"status": "deleted", "adapter": "sql", "unloaded": False}
    assert config.read_text() == original
    assert client.get("/adapters/sql").status_code == 404
    assert client.delete("/registry/adapters/sql").status_code == 404


def test_put_preconditions_return_409(client):
    medical = client.get("/registry/adapters/medical").json()

    assert client.put("/registry/adapters/medical", json=medical, params={"expected_path": "/other"}).status_code == 409
    assert client.put("/registry/adapters/medical", json=medical, headers={"If-Match": '"/other"'}).status_code == 409
    assert client.put("/registry/adapters/medical", json=medical, headers={"If-None-Match": "*"}).status_code == 409
    assert client.delete("/registry/adapters/medical", params={"expected_path": "/other"}).status_code == 409
    assert client.put("/registry/adapters/medical", json=medical, headers={"If-Match": medical["path"]}).status_code == 200


def test_put_rejects_rank_above_max_lora_rank_with_422(client, env):
    original = (env / "adapters.yaml").read_text()
    resp = client.put("/registry/adapters/big", json={**HF_ENTRY, "rank": 128})
    assert resp.status_code == 422
    assert "max_lora_rank" in resp.json()["detail"]
    assert (env / "adapters.yaml").read_text() == original


def test_put_rejects_entry_without_source_and_bad_name(client):
    no_source = {k: v for k, v in HF_ENTRY.items() if k not in ("hf_repo", "revision", "subfolder")}
    assert client.put("/registry/adapters/x", json=no_source).status_code == 422
    assert client.put("/registry/adapters/bad name", json=HF_ENTRY).status_code == 422


def test_delete_loaded_adapter_unloads_from_vllm_first(client, fake_vllm):
    assert client.post("/adapters/medical/load").json()["status"] == "loaded"
    resp = client.delete("/registry/adapters/medical")
    assert resp.json()["unloaded"] is True
    assert fake_vllm.unloads == ["medical"]
    assert "medical" not in client.get("/adapters/loaded").json()


def test_put_with_new_source_unloads_stale_weights(client, fake_vllm):
    client.post("/adapters/medical/load")
    medical = client.get("/registry/adapters/medical").json()

    same_source = client.put("/registry/adapters/medical", json={**medical, "description": "d2"})
    assert same_source.json()["unloaded"] is False
    assert client.get("/adapters/loaded").json()["medical"]["description"] == "d2"

    new_source = client.put("/registry/adapters/medical", json={**medical, "path": "/new/weights"})
    assert new_source.json()["unloaded"] is True
    assert fake_vllm.unloads == ["medical"]


def test_reload_with_bad_yaml_returns_422_and_keeps_registry(client, env):
    before = client.get("/adapters").json()
    (env / "adapters.yaml").write_text("adapters:\n  broken: [unclosed\n")

    resp = client.post("/registry/reload")

    assert resp.status_code == 422
    assert "previous registry kept" in resp.json()["detail"]
    assert client.get("/adapters").json() == before


def test_reload_rejects_rank_above_max(client, env):
    (env / "adapters.yaml").write_text(
        "adapters:\n  big:\n    path: /x\n    description: d\n    rank: 256\n    base_model: m\n"
    )
    assert client.post("/registry/reload").status_code == 422
    assert client.get("/health").json()["registered_adapters"] == 6


def test_load_accepts_no_body_empty_body_and_legacy_body(client, fake_vllm):
    assert client.post("/adapters/medical/load").json()["status"] == "loaded"
    assert client.post("/adapters/medical/load", json={}).json()["status"] == "already_loaded"
    assert client.post("/adapters/legal/load", json={"load_inplace": True}).json()["status"] == "loaded"
    resp = client.post("/adapters/grammar/load", json={"lora_name": "grammar", "load_inplace": False})
    assert resp.json()["status"] == "loaded"
    assert len(client.get("/adapters/loaded").json()) == 2


def test_hf_source_resolves_to_pinned_local_path(client, env, fake_vllm, fake_download):
    client.put("/registry/adapters/sql", json=HF_ENTRY)

    assert client.post("/adapters/sql/load").json()["status"] == "loaded"

    local_dir = (env / "cache").resolve() / "pavan01729/adaptive-minds-loras" / "3f9ce1"
    assert fake_download == [{
        "repo_id": "pavan01729/adaptive-minds-loras",
        "revision": "3f9ce1",
        "allow_patterns": ["qwen2.5-7b/qwen25_sql_v1/*"],
        "local_dir": str(local_dir),
    }]
    assert fake_vllm.loads == [("sql", str(local_dir / "qwen2.5-7b/qwen25_sql_v1"))]

    client.post("/adapters/sql/unload")
    client.post("/adapters/sql/load")
    assert len(fake_download) == 1
    assert fake_vllm.loads[-1] == fake_vllm.loads[0]


def test_hf_source_missing_subfolder_returns_502(client, monkeypatch):
    monkeypatch.setattr(sources_module, "snapshot_download", lambda **kwargs: kwargs["local_dir"])
    client.put("/registry/adapters/sql", json=HF_ENTRY)
    resp = client.post("/adapters/sql/load")
    assert resp.status_code == 502
    assert "not found" in resp.json()["detail"]
    assert client.get("/adapters/loaded").json() == {}


def test_path_entries_are_sent_to_vllm_unchanged(client, fake_vllm, fake_download):
    client.post("/adapters/medical/load")
    assert fake_vllm.loads == [("medical", "zjudai/flowertune-medical-lora-llama-3.1-8b-instruct")]
    assert fake_download == []


def test_concurrent_loads_at_capacity_never_exceed_max_loras(env):
    fake = FakeVLLM(delay=0.01)
    names = ["medical", "legal", "grammar", "summarizer", "code", "summarizer_qwen"]

    async def scenario():
        async with app_module.lifespan(app_module.app):
            app_module.vllm.load_adapter = fake.load_adapter
            app_module.vllm.unload_adapter = fake.unload_adapter
            transport = httpx.ASGITransport(app=app_module.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                for _ in range(3):
                    results = await asyncio.gather(*(ac.post(f"/adapters/{n}/load") for n in names))
                    assert all(r.status_code == 200 for r in results)
                    assert len(app_module.scheduler.loaded_names()) <= 2
                again = await asyncio.gather(*(ac.post("/adapters/medical/load") for _ in range(5)))
                assert {r.json()["status"] for r in again} <= {"loaded", "already_loaded"}
                return len(app_module.scheduler.loaded_names())

    loaded_count = asyncio.run(scenario())

    assert fake.peak <= 2
    assert loaded_count <= 2
