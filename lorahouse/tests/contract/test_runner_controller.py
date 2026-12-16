"""Contract: the runner drives the REAL lora_controller through its registry write API (spec §10.2).

LoRA House API (TestClient + Postgres) → runner (in-process ``run_once``) → controller app
(TestClient) → vLLM (respx). ``hf_hub_download`` is mocked.
"""

import pytest

from lorahouse.models.enums import Role
from lorahouse.runner.clients import ControllerClient, LoRAHouseAPI
from lorahouse.runner.loop import run_once
from tests.contract.factories import make_adapter, make_profile, sha40
from tests.helpers import bearer

MEMBERS = ["sql", "medicine", "law", "chem", "finance", "biology", "cyber"]


@pytest.fixture
def world(client, db_session, make_user, make_api_key):
    """Seven listed adapters, an owner with a profile, and keys for the owner and its runner."""
    curator = make_user("curator-k", Role.curator)
    for name in MEMBERS:
        make_adapter(db_session, curator, name)
    owner = make_user("gpu-owner")
    profile = make_profile(db_session, owner)
    _, owner_key = make_api_key(owner)
    _, runner_key = make_api_key(owner, scopes=["pull"], profile_ids=[profile.id], name="runner")
    return {"profile": profile, "owner": bearer(owner_key), "runner_key": runner_key}


def create_pool(client, world, name: str, aliases: list[str], adapters: list[str] | None = None) -> None:
    members = [
        {"adapter": f"curated/{adapter}", "alias": alias, "preload_priority": i + 1}
        for i, (alias, adapter) in enumerate(zip(aliases, adapters or aliases, strict=True))
    ]
    resp = client.post(
        "/v1/pools",
        json={"name": name, "base_model": "Qwen/Qwen2.5-7B-Instruct", "members": members},
        headers=world["owner"],
    )
    assert resp.status_code == 201, resp.text


def pull_and_run(client, world, controller, pool: str, **options) -> dict:
    """Queue a pull, let the runner process it once, and return the job as the API reports it."""
    resp = client.post(
        f"/v1/pools/gpu-owner/{pool}/pull",
        json={"profile_id": str(world["profile"].id), "wait_seconds": 0, **options},
        headers=world["owner"],
    )
    assert resp.status_code == 202, resp.text
    api = LoRAHouseAPI(client, world["runner_key"])
    report = run_once(api, lambda job: ControllerClient(controller), world["profile"].id, wait=0)
    assert report is not None
    job = client.get(f"/v1/pull-jobs/{resp.json()['job_id']}", headers=world["owner"]).json()
    assert job["status"] == report["status"]
    return job


def states(job: dict) -> dict[str, str]:
    return {m["alias"]: m["state"] for m in job["members"]}


def lorahouse_entries(controller) -> dict[str, dict]:
    return {n: e for n, e in controller.get("/registry/adapters").json().items() if "lorahouse" in e["tags"]}


def test_pool_of_three_fits_and_loads(client, world, start_controller, vllm, downloads, adapters_yaml) -> None:
    controller = start_controller(max_loras=4)
    create_pool(client, world, "core", MEMBERS[:3])

    job = pull_and_run(client, world, controller, "core")

    assert job["status"] == "succeeded", job
    assert states(job) == {"sql": "loaded", "medicine": "loaded", "law": "loaded"}
    assert all(m["load_ms"] is not None and m["name"] == m["alias"] for m in job["members"])
    entries = lorahouse_entries(controller)
    assert set(entries) == {"sql", "medicine", "law"}
    sql = entries["sql"]
    assert sql["path"] == "" and sql["hf_repo"] == "pavan01729/adaptive-minds-loras"
    assert sql["revision"] == sha40("curated/sql@1") and sql["subfolder"] == "qwen2.5-7b/sql"
    assert sql["description"].startswith("Handles sql tasks") and sql["system_prompt"] == "You are the sql expert."
    assert set(controller.get("/adapters/loaded").json()) == {"sql", "medicine", "law"}
    assert [(c["subfolder"], c["filename"]) for c in downloads] == [
        (f"qwen2.5-7b/{n}", f) for n in ("sql", "medicine", "law") for f in ("adapter_config.json", "adapter_model.safetensors")
    ]
    assert all(path.endswith(f"/{sha40('curated/' + n + '@1')}/qwen2.5-7b/{n}") for n, path in vllm.loads)
    text = adapters_yaml.read_text()
    assert "# sql adapter disabled" in text and "summarizer_qwen:" in text
    steps = [(e["step"], e.get("alias")) for e in job["events"]]
    assert steps[:2] == [("preflight", None), ("snapshot", None)]
    assert ("register", "sql") in steps and ("load", "law") in steps and steps[-1] == ("verify", None)
    assert all("ms" in e for e in job["events"])
    assert job["max_loras"] == 4


def test_seven_members_overflow_registers_rest_lazily(client, world, start_controller, vllm) -> None:
    controller = start_controller(max_loras=4)
    create_pool(client, world, "am-core", MEMBERS)

    job = pull_and_run(client, world, controller, "am-core")

    assert job["status"] == "succeeded", job
    assert [states(job)[a] for a in MEMBERS] == ["loaded"] * 4 + ["registered_lazy"] * 3
    assert set(controller.get("/adapters/loaded").json()) == set(MEMBERS[:4])
    assert set(lorahouse_entries(controller)) == set(MEMBERS)
    assert "exceeds_max_loras" in {w["code"] for w in job["warnings"]}
    lazy = controller.post("/infer/cyber", json={"prompt": "hi"})
    assert lazy.status_code == 200 and lazy.json()["choices"][0]["text"] == "from cyber"
    assert len(controller.get("/adapters/loaded").json()) == 4


def test_non_pool_adapters_are_kept_unless_evict_non_pool(client, world, start_controller, vllm) -> None:
    controller = start_controller(max_loras=4)
    assert controller.post("/adapters/medical/load").json()["status"] == "loaded"
    create_pool(client, world, "am-core", MEMBERS)

    kept = pull_and_run(client, world, controller, "am-core")
    assert [states(kept)[a] for a in MEMBERS] == ["loaded"] * 3 + ["registered_lazy"] * 4
    assert "medical" in controller.get("/adapters/loaded").json()
    assert "insufficient_free_slots" in {w["code"] for w in kept["warnings"]}

    evicted = pull_and_run(client, world, controller, "am-core", evict_non_pool=True)
    assert [states(evicted)[a] for a in MEMBERS] == ["already_loaded"] * 3 + ["loaded"] + ["registered_lazy"] * 3
    assert set(controller.get("/adapters/loaded").json()) == set(MEMBERS[:4])
    assert ("evict", "medical") in [(e["step"], e.get("alias")) for e in evicted["events"]]


def test_repull_is_idempotent(client, world, start_controller, vllm, adapters_yaml) -> None:
    controller = start_controller(max_loras=4)
    create_pool(client, world, "core", MEMBERS[:3])
    first = pull_and_run(client, world, controller, "core")
    assert first["status"] == "succeeded"
    text, loads = adapters_yaml.read_text(), list(vllm.loads)

    second = pull_and_run(client, world, controller, "core")

    assert second["status"] == "succeeded"
    assert set(states(second).values()) == {"already_loaded"}
    assert {e["status"] for e in second["events"] if e["step"] == "register"} == {"skipped"}
    assert adapters_yaml.read_text() == text
    assert vllm.loads == loads and vllm.unloads == []


def test_name_conflict_with_hand_written_entry_is_refused(client, world, start_controller, vllm, adapters_yaml) -> None:
    controller = start_controller(max_loras=4)
    before = controller.get("/registry/adapters/medical").json()
    create_pool(client, world, "clash", ["medical", "sql"], ["medicine", "sql"])

    job = pull_and_run(client, world, controller, "clash")

    assert job["status"] == "partial"
    medical = next(m for m in job["members"] if m["alias"] == "medical")
    assert medical["state"] == "failed" and medical["error_code"] == "alias_conflict"
    assert states(job)["sql"] == "loaded"
    assert controller.get("/registry/adapters/medical").json() == before
    assert "lorahouse" not in controller.get("/registry/adapters/medical").json()["tags"]

    prefixed = pull_and_run(client, world, controller, "clash", on_alias_conflict="prefix")
    medical = next(m for m in prefixed["members"] if m["alias"] == "medical")
    assert prefixed["status"] == "succeeded" and medical["name"] == "lh_medical" and medical["state"] == "loaded"
    assert controller.get("/registry/adapters/medical").json() == before
    assert controller.get("/registry/adapters/lh_medical").json()["hf_repo"] == "pavan01729/adaptive-minds-loras"


def test_vllm_load_errors_fail_the_job_with_events(client, world, start_controller, vllm) -> None:
    controller = start_controller(max_loras=4)
    vllm.fail_loads = {"sql", "medicine"}
    create_pool(client, world, "core", MEMBERS[:2])

    job = pull_and_run(client, world, controller, "core")

    assert job["status"] == "failed" and job["error_code"] == "controller_load_failed"
    assert {m["error_code"] for m in job["members"]} == {"controller_load_failed"}
    load_events = [e for e in job["events"] if e["step"] == "load"]
    assert [e["status"] for e in load_events] == ["error", "error"]
    assert controller.get("/adapters/loaded").json() == {}
    assert set(lorahouse_entries(controller)) == {"sql", "medicine"}


def test_unhealthy_controller_fails_at_preflight(client, world, start_controller, vllm) -> None:
    controller = start_controller(max_loras=4)
    vllm.healthy = False
    create_pool(client, world, "core", MEMBERS[:2])

    job = pull_and_run(client, world, controller, "core")

    assert job["status"] == "failed" and job["error_code"] == "controller_unhealthy"
    assert [(e["step"], e["status"]) for e in job["events"]] == [("preflight", "error")]
    assert lorahouse_entries(controller) == {}


def test_unload_removes_only_lorahouse_entries(client, world, start_controller, vllm, adapters_yaml) -> None:
    controller = start_controller(max_loras=4)
    original = adapters_yaml.read_text()
    create_pool(client, world, "core", MEMBERS[:3])
    pull_and_run(client, world, controller, "core")

    job = pull_and_run(client, world, controller, "core", action="unload")

    assert job["status"] == "succeeded"
    assert set(states(job).values()) == {"removed"}
    assert lorahouse_entries(controller) == {} and controller.get("/adapters/loaded").json() == {}
    assert sorted(vllm.unloads) == sorted(MEMBERS[:3])
    assert adapters_yaml.read_text() == original
    again = pull_and_run(client, world, controller, "core", action="unload")
    assert set(states(again).values()) == {"skipped"}
