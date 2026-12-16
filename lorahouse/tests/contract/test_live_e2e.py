"""Live end-to-end: real processes for the api (uvicorn), lora_controller, a fake vLLM and the runner.

Skipped unless ``LH_LIVE=1``. Creates a pool over REST, pulls it, and checks the controller's
``/adapters/loaded`` and ``/registry/adapters``; then unloads it again.
"""

import base64
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from sqlalchemy import delete, select, update

from lorahouse.auth.keys import create_api_key
from lorahouse.db import make_sessionmaker
from lorahouse.models import Adapter, AdapterVersion, Pool, PullJob, ServerProfile, User
from lorahouse.models.enums import Role
from tests.contract.conftest import CONTROLLER_SRC, REPO_ADAPTERS_YAML
from tests.contract.factories import make_adapter, make_profile, sha40
from tests.helpers import TEST_PEPPER, bearer

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("LH_LIVE") != "1", reason="live e2e runs only with LH_LIVE=1"),
]

HERE = Path(__file__).resolve().parent
MEMBERS = ["sql", "medicine", "law", "chem", "finance"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, proc: subprocess.Popen, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{proc.args} exited with {proc.returncode}")
        try:
            if httpx.get(url, timeout=1).status_code < 500:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise TimeoutError(url)


@pytest.fixture
def seeded(engine) -> Iterator[dict]:
    """Committed rows: five listed adapters, an owner, keys; removed afterwards (users stay for audit)."""
    sm = make_sessionmaker(engine)
    tag = uuid.uuid4().hex[:6]
    with sm() as s:
        curator = User(hf_user_id=f"test:live-cur-{tag}", hf_username=f"live-cur-{tag}", role=Role.curator)
        owner = User(hf_user_id=f"test:live-{tag}", hf_username=f"live-{tag}")
        s.add_all([curator, owner])
        s.flush()
        for name in MEMBERS:
            make_adapter(s, curator, name, namespace=f"lc-{tag}")
        _, owner_key = create_api_key(s, owner, name="owner", scopes=["read", "pull", "write"], pepper=TEST_PEPPER)
        s.commit()
        ids = {"curator": curator.id, "owner": owner.id}
    yield {"tag": tag, "sm": sm, "owner_key": owner_key, **ids}
    with sm() as s:
        pool_ids = s.scalars(select(Pool.id).where(Pool.owner_id == ids["owner"])).all()
        s.execute(delete(PullJob).where(PullJob.pool_id.in_(pool_ids)))
        s.execute(delete(Pool).where(Pool.id.in_(pool_ids)))
        s.execute(delete(ServerProfile).where(ServerProfile.owner_id == ids["owner"]))
        adapter_ids = s.scalars(select(Adapter.id).where(Adapter.owner_id == ids["curator"])).all()
        s.execute(update(Adapter).where(Adapter.id.in_(adapter_ids)).values(latest_version_id=None))
        s.execute(delete(AdapterVersion).where(AdapterVersion.adapter_id.in_(adapter_ids)))
        s.execute(delete(Adapter).where(Adapter.id.in_(adapter_ids)))
        s.commit()


@pytest.fixture
def procs(tmp_path) -> Iterator[list[subprocess.Popen]]:
    started: list[subprocess.Popen] = []
    yield started
    for proc in reversed(started):
        proc.terminate()
    for proc in started:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def spawn(procs: list, args: list[str], env: dict[str, str], cwd: Path, log: Path) -> subprocess.Popen:
    proc = subprocess.Popen(args, env={**os.environ, **env}, cwd=cwd, stdout=log.open("w"), stderr=subprocess.STDOUT)
    procs.append(proc)
    return proc


def test_pool_pull_through_real_processes(pg_url, seeded, procs, tmp_path) -> None:
    py = sys.executable
    vllm_port, ctl_port, api_port = free_port(), free_port(), free_port()
    ctl_url, api_url = f"http://127.0.0.1:{ctl_port}", f"http://127.0.0.1:{api_port}"
    config = tmp_path / "adapters.yaml"
    shutil.copy(REPO_ADAPTERS_YAML, config)

    vllm = spawn(procs, [py, str(HERE / "fake_vllm.py"), str(vllm_port)], {}, tmp_path, tmp_path / "vllm.log")
    wait_http(f"http://127.0.0.1:{vllm_port}/health", vllm)
    controller_env = {
        "PYTHONPATH": str(CONTROLLER_SRC),
        "ADAPTERS_CONFIG": str(config),
        "ADAPTERS_DIR": str(tmp_path / "cache"),
        "MAX_LORAS": "4",
        "MAX_LORA_RANK": "64",
        "VLLM_URL": f"http://127.0.0.1:{vllm_port}",
    }
    controller = spawn(procs, [py, str(HERE / "live_controller.py"), str(ctl_port)], controller_env, tmp_path, tmp_path / "ctl.log")
    wait_http(f"{ctl_url}/health", controller)
    api_env = {
        "DATABASE_URL": pg_url,
        "LH_SESSION_SECRET": "s" * 40,
        "LH_KEY_PEPPER": TEST_PEPPER,
        "LH_TOKEN_ENC_KEY": base64.b64encode(b"k" * 32).decode(),
        "LH_LOG_LEVEL": "WARNING",
    }
    api = spawn(
        procs, [py, "-m", "uvicorn", "lorahouse.api:app", "--port", str(api_port)], api_env, tmp_path, tmp_path / "api.log"
    )
    wait_http(f"{api_url}/healthz", api)

    with seeded["sm"]() as s:
        owner = s.get(User, seeded["owner"])
        profile = make_profile(s, owner, controller_url=ctl_url, max_loras=2)
        _, runner_key = create_api_key(s, owner, name="runner", scopes=["pull"], pepper=TEST_PEPPER, profile_ids=[profile.id])
        s.commit()
        profile_id = profile.id
    runner_env = {
        "LORAHOUSE_URL": api_url,
        "LORAHOUSE_API_KEY": runner_key,
        "RUNNER_PROFILE_ID": str(profile_id),
        "RUNNER_POLL_WAIT": "2",
        "LH_LOG_LEVEL": "INFO",
    }
    runner = spawn(procs, [py, "-m", "lorahouse.runner"], runner_env, tmp_path, tmp_path / "runner.log")

    tag, auth = seeded["tag"], bearer(seeded["owner_key"])
    with httpx.Client(base_url=api_url, timeout=90) as lh, httpx.Client(base_url=ctl_url, timeout=30) as ctl:
        members = [{"adapter": f"lc-{tag}/{name}", "alias": name} for name in MEMBERS]
        created = lh.post(
            "/v1/pools", json={"name": "live", "base_model": "Qwen/Qwen2.5-7B-Instruct", "members": members}, headers=auth
        )
        assert created.status_code == 201, created.text
        assert created.json()["visibility"] == "private"

        pulled = lh.post(
            f"/v1/pools/live-{tag}/live/pull", json={"profile_id": str(profile_id), "wait_seconds": 60}, headers=auth
        )
        assert runner.poll() is None, (tmp_path / "runner.log").read_text()
        assert pulled.status_code == 200, pulled.text
        job = pulled.json()
        assert job["status"] == "succeeded", job
        assert [m["state"] for m in job["members"]] == ["loaded"] * 4 + ["registered_lazy"]
        assert job["max_loras"] == 4

        loaded = ctl.get("/adapters/loaded").json()
        registry = ctl.get("/registry/adapters").json()
        assert set(loaded) == set(MEMBERS[:4])
        for name in MEMBERS:
            entry = registry[name]
            assert "lorahouse" in entry["tags"] and entry["path"] == ""
            assert entry["revision"] == sha40(f"lc-{tag}/{name}@1")
        assert "medical" in registry and "lorahouse" not in registry["medical"]["tags"]
        assert ctl.post("/infer/finance", json={"prompt": "hi"}).json()["choices"][0]["text"] == "from finance"

        status = lh.get(f"/v1/pull-jobs/{job['job_id']}", headers=auth).json()
        assert status["events"][0]["step"] == "preflight" and status["events"][-1]["step"] == "verify"

        unloaded = lh.post(
            f"/v1/pools/live-{tag}/live/pull",
            json={"profile_id": str(profile_id), "action": "unload", "wait_seconds": 60},
            headers=auth,
        ).json()
        assert unloaded["status"] == "succeeded", unloaded
        registry = ctl.get("/registry/adapters").json()
        assert not any("lorahouse" in e["tags"] for e in registry.values())
        assert config.read_text() == REPO_ADAPTERS_YAML.read_text()
