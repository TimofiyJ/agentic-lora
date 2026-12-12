"""Pools over HTTP against real Postgres: CRUD, validation, visibility, manifest, fit warnings, pull (spec §7.5, §10)."""

import uuid

import pytest
import yaml
from sqlalchemy import select

from lorahouse.models import AuditLog, PullJob
from lorahouse.models.enums import AdapterStatus, Role
from tests.contract.factories import LLAMA, make_adapter, make_profile
from tests.helpers import assert_envelope, bearer


@pytest.fixture
def curator(make_user):
    return make_user("curator-c", Role.curator)


@pytest.fixture
def catalog(db_session, curator):
    """Three listed Qwen adapters (sql has two versions), one Llama adapter, one unlisted."""
    out = {name: make_adapter(db_session, curator, name)[0] for name in ("sql", "medical", "legal")}
    make_adapter(db_session, curator, "sql2", versions=2)
    out["llama-med"] = make_adapter(db_session, curator, "llama-med", base_model=LLAMA)[0]
    out["gone"] = make_adapter(db_session, curator, "gone", status=AdapterStatus.unlisted)[0]
    out["pending"] = make_adapter(db_session, curator, "pending", status=AdapterStatus.pending_review)[0]
    return out


@pytest.fixture
def alice(make_user, make_api_key):
    user = make_user("alice")
    _, key = make_api_key(user)
    return user, bearer(key)


def body(name="core", members=None, **kw):
    return {
        "name": name,
        "description": "Core Qwen pool",
        "base_model": "Qwen/Qwen2.5-7B-Instruct",
        "members": members
        if members is not None
        else [
            {"adapter": "curated/sql", "alias": "sql"},
            {"adapter": "curated/medical@1", "alias": "medical"},
            {"adapter": "curated/legal@latest", "alias": "legal", "notes": "general"},
        ],
        **kw,
    }


def test_create_via_key_defaults_private_and_pins_members(client, db_session, catalog, alice) -> None:
    _, auth = alice
    resp = client.post("/v1/pools", json=body(), headers=auth)
    assert resp.status_code == 201, resp.text
    pool = resp.json()
    assert pool["ref"] == "alice/core"
    assert pool["visibility"] == "private"
    assert pool["revision"] == 1
    assert [(m["alias"], m["ref"], m["preload_priority"]) for m in pool["members"]] == [
        ("sql", "curated/sql@1", 1),
        ("medical", "curated/medical@1", 2),
        ("legal", "curated/legal@1", 3),
    ]
    assert pool["members"][0]["card"]["trust"] == "untrusted_user_content"
    row = db_session.scalar(select(AuditLog).where(AuditLog.action == "pool.create").order_by(AuditLog.id.desc()))
    assert row is not None and row.target_id is not None


def test_create_via_session_defaults_public_and_latest_resolves(client, catalog, login_as) -> None:
    csrf = login_as("bob")
    resp = client.post("/v1/pools", json=body(members=[{"adapter": "curated/sql2", "alias": "sql"}]), headers=csrf)
    assert resp.status_code == 201, resp.text
    assert resp.json()["visibility"] == "public"
    assert resp.json()["members"][0]["ref"] == "curated/sql2@2"
    pinned = client.post(
        "/v1/pools", json=body("pinned", members=[{"adapter": "curated/sql2@1", "alias": "sql"}]), headers=csrf
    )
    assert pinned.json()["members"][0]["ref"] == "curated/sql2@1"


@pytest.mark.parametrize(
    "members,status,code",
    [
        ([{"adapter": "curated/llama-med", "alias": "med"}], 422, "base_model_mismatch"),
        ([{"adapter": "curated/gone", "alias": "gone"}], 422, "member_unlisted"),
        ([{"adapter": "curated/pending", "alias": "p"}], 422, "member_invalid"),
        ([{"adapter": "curated/nope", "alias": "n"}], 422, "member_invalid"),
        ([{"adapter": "curated/sql@9", "alias": "n"}], 422, "member_invalid"),
        ([{"adapter": "curated/sql", "alias": "a"}, {"adapter": "curated/legal", "alias": "a"}], 409, "alias_conflict"),
    ],
)
def test_create_rejects_bad_members(client, catalog, alice, members, status, code) -> None:
    assert_envelope(client.post("/v1/pools", json=body(members=members), headers=alice[1]), status, code)


def test_name_taken_and_namespace_rules(client, catalog, alice, curator, make_api_key) -> None:
    _, auth = alice
    assert client.post("/v1/pools", json=body(), headers=auth).status_code == 201
    assert_envelope(client.post("/v1/pools", json=body(), headers=auth), 409, "name_taken")
    assert_envelope(client.post("/v1/pools", json=body(namespace="curated"), headers=auth), 403, "namespace_forbidden")
    _, curator_key = make_api_key(curator)
    resp = client.post("/v1/pools", json=body(namespace="curated", visibility="public"), headers=bearer(curator_key))
    assert resp.status_code == 201 and resp.json()["ref"] == "curated/core"


def test_private_pool_visibility_and_listing(client, catalog, alice, make_user, make_api_key) -> None:
    _, auth = alice
    client.post("/v1/pools", json=body("secret"), headers=auth)
    client.post("/v1/pools", json=body("open", visibility="public"), headers=auth)
    _, other = make_api_key(make_user("mallory"))

    assert client.get("/v1/pools/alice/secret", headers=auth).status_code == 200
    assert_envelope(client.get("/v1/pools/alice/secret", headers=bearer(other)), 404, "not_found")
    assert_envelope(client.get("/v1/pools/alice/secret"), 404, "not_found")
    assert_envelope(client.get("/v1/pools/alice/secret/manifest"), 404, "not_found")

    mine = {p["ref"] for p in client.get("/v1/pools", params={"owner": "alice"}, headers=auth).json()["items"]}
    theirs = {p["ref"] for p in client.get("/v1/pools", params={"owner": "alice"}).json()["items"]}
    assert mine == {"alice/secret", "alice/open"}
    assert theirs == {"alice/open"}
    found = client.get("/v1/pools", params={"q": "ope", "base_model": "Qwen/Qwen2.5-7B-Instruct"}).json()["items"]
    assert [p["ref"] for p in found] == ["alice/open"] and found[0]["members"] == 3


def test_patch_bumps_revision_and_enforces_ownership(client, catalog, alice, make_user, make_api_key) -> None:
    _, auth = alice
    _, other = make_api_key(make_user("mallory"))
    client.post("/v1/pools", json=body(visibility="public"), headers=auth)
    resp = client.patch(
        "/v1/pools/alice/core",
        json={"remove": ["legal"], "add": [{"adapter": "curated/sql2@1", "alias": "sql_v2"}], "set_priority": {"medical": 0}},
        headers=auth,
    )
    assert resp.status_code == 200, resp.text
    pool = resp.json()
    assert pool["revision"] == 2
    assert [(m["alias"], m["preload_priority"]) for m in pool["members"]] == [("medical", 0), ("sql", 1), ("sql_v2", 3)]

    same = client.patch("/v1/pools/alice/core", json={"description": "renamed"}, headers=auth).json()
    assert same["revision"] == 2 and same["description"] == "renamed"
    assert_envelope(client.patch("/v1/pools/alice/core", json={"remove": ["nope"]}, headers=auth), 422, "member_not_found")
    assert_envelope(
        client.patch("/v1/pools/alice/core", json={"add": [{"adapter": "curated/gone", "alias": "g"}]}, headers=auth),
        422,
        "member_unlisted",
    )
    assert_envelope(
        client.patch("/v1/pools/alice/core", json={"add": [{"adapter": "curated/legal", "alias": "sql"}]}, headers=auth),
        409,
        "alias_conflict",
    )
    assert_envelope(client.patch("/v1/pools/alice/core", json={"description": "x"}, headers=bearer(other)), 403, "not_owner")
    assert_envelope(client.delete("/v1/pools/alice/core", headers=bearer(other)), 403, "not_owner")


def test_archive_and_restore(client, catalog, alice) -> None:
    _, auth = alice
    client.post("/v1/pools", json=body(visibility="public"), headers=auth)
    assert client.delete("/v1/pools/alice/core", headers=auth).json() == {"status": "archived"}
    assert client.get("/v1/pools/alice/core").json()["status"] == "archived"
    assert "alice/core" not in {p["ref"] for p in client.get("/v1/pools").json()["items"]}
    assert client.patch("/v1/pools/alice/core", json={"status": "active"}, headers=auth).json()["status"] == "active"


def test_unlisted_member_resolves_with_warning(client, db_session, catalog, alice) -> None:
    _, auth = alice
    client.post("/v1/pools", json=body(visibility="public"), headers=auth)
    catalog["medical"].status = AdapterStatus.unlisted
    db_session.flush()

    pool = client.get("/v1/pools/alice/core").json()
    assert pool["has_unlisted_members"] is True
    assert "member_unlisted" in {w["code"] for w in pool["warnings"]}
    manifest = yaml.safe_load(client.get("/v1/pools/alice/core/manifest").text)
    medical = next(m for m in manifest["spec"]["members"] if m["alias"] == "medical")
    assert medical["unlisted"] is True
    assert_envelope(client.post("/v1/pools", json=body("fresh"), headers=auth), 422, "member_unlisted")


def test_manifest_yaml_and_json(client, catalog, alice) -> None:
    _, auth = alice
    client.post("/v1/pools", json=body(visibility="public"), headers=auth)
    resp = client.get("/v1/pools/alice/core/manifest")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/yaml")
    doc = yaml.safe_load(resp.text)
    assert doc["apiVersion"] == "lorahouse/v1" and doc["kind"] == "Pool"
    assert doc["metadata"]["ref"] == "alice/core" and doc["metadata"]["revision"] == 1
    assert doc["spec"]["base_model"] == "Qwen/Qwen2.5-7B-Instruct" and doc["spec"]["max_rank"] == 32
    sql = doc["spec"]["members"][0]
    assert sql["alias"] == "sql" and sql["ref"] == "curated/sql@1"
    assert sql["hf"]["repo_id"] == "pavan01729/adaptive-minds-loras"
    assert len(sql["hf"]["revision"]) == 40 and sql["hf"]["subfolder"] == "qwen2.5-7b/sql"
    assert set(sql["sha256"]) == {"adapter_model.safetensors"}
    entry = sql["controller_entry"]
    assert entry["path"] == "" and entry["hf_repo"] == sql["hf"]["repo_id"] and entry["revision"] == sql["hf"]["revision"]
    assert entry["description"] == (
        "Handles sql tasks with a short answer. Use when: user asks about sql. Avoid when: anything else. Output: Plain text."
    )
    assert entry["tags"][-1] == "lorahouse" and entry["system_prompt"] == "You are the sql expert."

    as_json = client.get("/v1/pools/alice/core/manifest", params={"format": "json"})
    assert as_json.headers["content-type"].startswith("application/json")
    assert as_json.json()["spec"]["members"] == doc["spec"]["members"]
    accept = client.get("/v1/pools/alice/core/manifest", headers={"Accept": "application/json"})
    assert accept.json()["kind"] == "Pool"


def test_long_card_description_is_capped(client, db_session, catalog, alice) -> None:
    catalog["sql"].card_use_when = ["x" * 250, "y" * 250, "z" * 250]
    db_session.flush()
    client.post("/v1/pools", json=body(visibility="public"), headers=alice[1])
    doc = client.get("/v1/pools/alice/core/manifest", params={"format": "json"}).json()
    description = doc["spec"]["members"][0]["controller_entry"]["description"]
    assert len(description) == 600 and description.endswith("…") and "\n" not in description


def test_fit_warnings_and_member_compat(client, db_session, catalog, alice, curator) -> None:
    user, auth = alice
    make_adapter(db_session, curator, "big", rank=128)
    small = make_profile(db_session, user, max_loras=2, max_lora_rank=64)
    created = client.post(
        "/v1/pools", json=body(members=[*body()["members"], {"adapter": "curated/big", "alias": "big"}]), headers=auth
    ).json()
    assert {w["code"] for w in created["warnings"]} == {"exceeds_max_loras", "rank_exceeds_max"}

    pool = client.get("/v1/pools/alice/core", params={"profile_id": str(small.id)}, headers=auth).json()
    compat = {m["alias"]: m["compat"] for m in pool["members"]}
    assert compat["sql"]["result"] in ("pass", "warn")
    assert compat["big"]["result"] == "fail"
    assert "rank_exceeds_max" in {r["code"] for r in compat["big"]["reasons"]}


def test_controller_config_export(client, db_session, catalog, alice) -> None:
    user, auth = alice
    profile = make_profile(db_session, user)
    llama = make_profile(db_session, user, base_model=LLAMA)
    client.post("/v1/pools", json=body(), headers=auth)
    resp = client.get("/v1/pools/alice/core/controller-config", params={"profile_id": str(profile.id)}, headers=auth)
    assert resp.status_code == 200, resp.text
    adapters = yaml.safe_load(resp.text)["adapters"]
    assert list(adapters) == ["sql", "medical", "legal"]
    assert adapters["sql"]["path"] == "" and adapters["sql"]["subfolder"] == "qwen2.5-7b/sql"
    err = assert_envelope(
        client.get("/v1/pools/alice/core/controller-config", params={"profile_id": str(llama.id)}, headers=auth),
        422,
        "compat_failed",
    )
    assert err["details"]["members"][0]["reasons"][0]["code"] == "base_model_mismatch"


def test_pull_queues_job_with_frozen_manifest(client, db_session, catalog, alice, make_user, make_api_key) -> None:
    user, auth = alice
    profile = make_profile(db_session, user, max_loras=2)
    client.post("/v1/pools", json=body(), headers=auth)
    resp = client.post("/v1/pools/alice/core/pull", json={"profile_id": str(profile.id), "wait_seconds": 0}, headers=auth)
    assert resp.status_code == 202, resp.text
    job = resp.json()
    assert job["status"] == "queued" and job["pool_revision"] == 1 and job["max_loras"] == 2
    assert {w["code"] for w in job["warnings"]} == {"exceeds_max_loras", "runner_offline"}

    client.patch("/v1/pools/alice/core", json={"remove": ["legal"]}, headers=auth)
    row = db_session.get(PullJob, uuid.UUID(job["job_id"]))
    assert [m["alias"] for m in row.options["manifest"]["members"]] == ["sql", "medical", "legal"]

    status = client.get(f"/v1/pull-jobs/{job['job_id']}", headers=auth)
    assert status.status_code == 200 and status.json()["pool"] == "alice/core"
    _, other = make_api_key(make_user("mallory"))
    assert_envelope(client.get(f"/v1/pull-jobs/{job['job_id']}", headers=bearer(other)), 404, "not_found")


def test_pull_errors(client, db_session, catalog, alice, make_user, make_api_key) -> None:
    user, auth = alice
    profile = make_profile(db_session, user)
    llama = make_profile(db_session, user, base_model=LLAMA)
    other_user = make_user("mallory")
    foreign = make_profile(db_session, other_user)
    client.post("/v1/pools", json=body(visibility="public"), headers=auth)
    client.post("/v1/pools", json=body("empty", members=[]), headers=auth)
    url = "/v1/pools/alice/core/pull"

    assert_envelope(client.post(url, json={"profile_id": str(foreign.id), "wait_seconds": 0}, headers=auth), 404)
    err = assert_envelope(client.post(url, json={"profile_id": str(llama.id), "wait_seconds": 0}, headers=auth), 422, "compat_failed")
    assert err["details"]["members"][0]["reasons"][0]["code"] == "base_model_mismatch"
    assert_envelope(
        client.post(url, json={"profile_id": str(profile.id), "wait_seconds": 0, "require_runner": True}, headers=auth),
        409,
        "runner_offline",
    )
    assert_envelope(
        client.post(url, json={"profile_id": str(profile.id), "wait_seconds": 0, "preload": ["nope"]}, headers=auth),
        422,
        "member_not_found",
    )
    assert_envelope(
        client.post("/v1/pools/alice/empty/pull", json={"profile_id": str(profile.id), "wait_seconds": 0}, headers=auth),
        422,
        "pool_empty",
    )
    _, scoped = make_api_key(user, scopes=["pull"], profile_ids=[llama.id])
    assert_envelope(
        client.post(url, json={"profile_id": str(profile.id), "wait_seconds": 0}, headers=bearer(scoped)),
        403,
        "profile_not_allowed",
    )
    client.delete("/v1/pools/alice/core", headers=auth)
    assert_envelope(client.post(url, json={"profile_id": str(profile.id), "wait_seconds": 0}, headers=auth), 409, "pool_archived")
