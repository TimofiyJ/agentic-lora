"""Server profiles CRUD over HTTP: scopes, ownership, key profile_ids, validation, audit and delete rules."""

import uuid

import pytest
from sqlalchemy import select

from lorahouse.models import AuditLog, Pool, PullJob, ServerProfile
from lorahouse.models.enums import PullJobStatus
from tests.helpers import ATTN_MLP, QWEN, assert_envelope, bearer

BODY = {
    "name": "vast-5000ada", "engine": "vllm", "engine_version": "0.28.0", "base_model": QWEN, "max_lora_rank": 64,
    "max_loras": 4, "supported_target_modules": ATTN_MLP, "controller_url": "http://lora-controller:8001",
    "runner_adapters_dir": "/data/lorahouse", "vllm_adapters_dir": "/data/lorahouse",
    "adapters_yaml_path": "/app/adapters.yaml",
}


def audit_actions(db_session, target_id) -> list[str]:  # type: ignore[no-untyped-def]
    rows = db_session.scalars(
        select(AuditLog.action).where(AuditLog.target_id == str(target_id)).order_by(AuditLog.id)
    ).all()
    return list(rows)


def test_crud_with_session(client, db_session, login_as) -> None:
    csrf = login_as("prof-owner")
    created = client.post("/v1/server-profiles", json=BODY, headers=csrf)
    assert created.status_code == 201, created.text
    profile = created.json()
    assert {k: profile[k] for k in BODY} == BODY and profile["runner_last_seen_at"] is None
    pid = profile["id"]
    assert [p["id"] for p in client.get("/v1/server-profiles").json()] == [pid]
    assert client.get(f"/v1/server-profiles/{pid}").json()["name"] == "vast-5000ada"

    patched = client.patch(f"/v1/server-profiles/{pid}", json={"max_loras": 8, "base_revision": "main",
                                                                "supported_target_modules": None}, headers=csrf)
    assert patched.status_code == 200, patched.text
    assert patched.json()["max_loras"] == 8 and patched.json()["supported_target_modules"] == []
    assert patched.json()["base_revision"] == "main" and patched.json()["name"] == "vast-5000ada"

    assert client.delete(f"/v1/server-profiles/{pid}", headers=csrf).status_code == 204
    assert_envelope(client.get(f"/v1/server-profiles/{pid}"), 404, "not_found")
    assert audit_actions(db_session, pid) == [
        "server_profile.create", "server_profile.update", "server_profile.delete"
    ]


def test_crud_with_pull_key(client, make_user, make_api_key) -> None:
    user = make_user()
    _, key = make_api_key(user, scopes=["pull"])
    pid = client.post("/v1/server-profiles", json=BODY, headers=bearer(key)).json()["id"]
    assert client.get(f"/v1/server-profiles/{pid}", headers=bearer(key)).status_code == 200
    _, read_key = make_api_key(user, scopes=["read", "write", "delete"])
    assert_envelope(client.get("/v1/server-profiles", headers=bearer(read_key)), 403, "insufficient_scope")
    assert_envelope(client.post("/v1/server-profiles", json=BODY, headers=bearer(read_key)), 403, "insufficient_scope")


def test_profiles_are_private(client, make_user, make_api_key) -> None:
    from lorahouse.models.enums import Role

    _, owner_key = make_api_key(make_user(), scopes=["pull"])
    pid = client.post("/v1/server-profiles", json=BODY, headers=bearer(owner_key)).json()["id"]
    for role in (Role.user, Role.curator, Role.admin):
        _, other = make_api_key(make_user(role=role), scopes=["pull"])
        assert client.get("/v1/server-profiles", headers=bearer(other)).json() == []
        assert_envelope(client.get(f"/v1/server-profiles/{pid}", headers=bearer(other)), 404, "not_found")
        assert_envelope(client.patch(f"/v1/server-profiles/{pid}", json={"max_loras": 1}, headers=bearer(other)), 404)
        assert_envelope(client.delete(f"/v1/server-profiles/{pid}", headers=bearer(other)), 404)
    assert client.get(f"/v1/server-profiles/{pid}", headers=bearer(owner_key)).json()["max_loras"] == 4


def test_key_profile_ids_restrict_access(client, db_session, make_user, make_api_key) -> None:
    user = make_user()
    _, key = make_api_key(user, scopes=["pull"])
    a = client.post("/v1/server-profiles", json=BODY, headers=bearer(key)).json()["id"]
    b = client.post("/v1/server-profiles", json={**BODY, "name": "other"}, headers=bearer(key)).json()["id"]
    _, runner_key = make_api_key(user, scopes=["pull"], profile_ids=[uuid.UUID(a)])
    assert [p["id"] for p in client.get("/v1/server-profiles", headers=bearer(runner_key)).json()] == [a]
    assert_envelope(client.get(f"/v1/server-profiles/{b}", headers=bearer(runner_key)), 404)


@pytest.mark.parametrize(
    "change",
    [
        {"max_lora_rank": 48},
        {"runner_adapters_dir": "relative/dir"},
        {"adapters_yaml_path": "adapters.yaml"},
        {"max_loras": 0},
        {"engine": "tgi"},
        {"name": "x" * 65},
        {"unknown": 1},
    ],
)
def test_create_validation(client, make_user, make_api_key, change) -> None:
    _, key = make_api_key(make_user(), scopes=["pull"])
    assert_envelope(client.post("/v1/server-profiles", json={**BODY, **change}, headers=bearer(key)), 422)


def test_patch_validation(client, make_user, make_api_key) -> None:
    _, key = make_api_key(make_user(), scopes=["pull"])
    pid = client.post("/v1/server-profiles", json=BODY, headers=bearer(key)).json()["id"]
    for bad in ({"max_lora_rank": 100}, {"vllm_adapters_dir": "rel"}, {"base_model": None}, {"engine": "vllm"}):
        assert_envelope(client.patch(f"/v1/server-profiles/{pid}", json=bad, headers=bearer(key)), 422)


def test_delete_rules(client, db_session, make_user, make_api_key) -> None:
    user = make_user()
    _, key = make_api_key(user, scopes=["pull"])
    pid = uuid.UUID(client.post("/v1/server-profiles", json=BODY, headers=bearer(key)).json()["id"])
    pool = Pool(namespace=user.hf_username, name="core", owner_id=user.id, description="d", base_model=QWEN)
    db_session.add(pool)
    db_session.flush()
    job = PullJob(pool_id=pool.id, pool_revision=1, server_profile_id=pid, action="load", requested_by_user=user.id)
    done = PullJob(pool_id=pool.id, pool_revision=1, server_profile_id=pid, action="load", requested_by_user=user.id,
                   status=PullJobStatus.succeeded)
    db_session.add_all([job, done])
    db_session.commit()
    err = assert_envelope(client.delete(f"/v1/server-profiles/{pid}", headers=bearer(key)), 409, "profile_in_use")
    assert err["details"] == {"active_jobs": 1}
    job.status = PullJobStatus.failed
    db_session.commit()
    assert client.delete(f"/v1/server-profiles/{pid}", headers=bearer(key)).status_code == 204
    assert db_session.get(ServerProfile, pid) is None
    assert db_session.scalars(select(PullJob).where(PullJob.pool_id == pool.id)).all() == []
