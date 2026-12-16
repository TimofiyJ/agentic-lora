"""Runner protocol over HTTP (spec §7.6): claim, heartbeat, events, completion, expiry, no double claim."""

import threading
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update

from lorahouse.api import create_app
from lorahouse.auth.keys import create_api_key
from lorahouse.db import make_sessionmaker
from lorahouse.models import (
    Adapter,
    AdapterVersion,
    AuditLog,
    Pool,
    PullJob,
    ServerProfile,
    User,
)
from lorahouse.models.enums import ActorType, Role
from tests.contract.factories import make_adapter, make_profile
from tests.helpers import TEST_PEPPER, assert_envelope, bearer


@pytest.fixture
def setup(client, db_session, make_user, make_api_key):
    """A pool of two members, a profile, the owner's key and a runner key scoped to the profile."""
    curator = make_user("curator-r", Role.curator)
    for name in ("sql", "medical"):
        make_adapter(db_session, curator, name)
    owner = make_user("ops")
    profile = make_profile(db_session, owner, max_loras=4)
    _, owner_key = make_api_key(owner)
    _, runner_key = make_api_key(owner, scopes=["pull"], profile_ids=[profile.id], name="runner")
    resp = client.post(
        "/v1/pools",
        json={
            "name": "core",
            "base_model": "Qwen/Qwen2.5-7B-Instruct",
            "members": [{"adapter": "curated/sql", "alias": "sql"}, {"adapter": "curated/medical", "alias": "medical"}],
        },
        headers=bearer(owner_key),
    )
    assert resp.status_code == 201, resp.text
    return {"owner_user": owner, "profile": profile, "owner": bearer(owner_key), "runner": bearer(runner_key)}


def pull(client, setup, **kw) -> dict:
    resp = client.post(
        "/v1/pools/ops/core/pull", json={"profile_id": str(setup["profile"].id), "wait_seconds": 0, **kw}, headers=setup["owner"]
    )
    assert resp.status_code == 202, resp.text
    return resp.json()


def next_job(client, setup, headers=None):
    return client.get(
        "/v1/runner/jobs/next", params={"profile_id": str(setup["profile"].id), "wait": 0}, headers=headers or setup["runner"]
    )


def test_claim_returns_manifest_once_and_records_heartbeat(client, db_session, setup) -> None:
    assert next_job(client, setup).status_code == 204
    assert db_session.get(ServerProfile, setup["profile"].id).runner_last_seen_at is not None
    job = pull(client, setup, preload=["sql"], evict_non_pool=True, require_runner=True)
    assert job["warnings"] == []

    resp = next_job(client, setup)
    assert resp.status_code == 200, resp.text
    claimed = resp.json()
    assert claimed["job_id"] == job["job_id"] and claimed["action"] == "load"
    assert claimed["options"] == {
        "preload": ["sql"],
        "evict_non_pool": True,
        "on_alias_conflict": "fail",
        "controller_url": "http://controller.test",
    }
    members = claimed["manifest"]["members"]
    assert [m["alias"] for m in members] == ["sql", "medical"]
    assert members[0]["controller_entry"]["hf_repo"] == "pavan01729/adaptive-minds-loras"

    assert next_job(client, setup).status_code == 204
    status = client.get(f"/v1/pull-jobs/{job['job_id']}", headers=setup["owner"]).json()
    assert status["status"] == "claimed"
    row = db_session.scalar(select(AuditLog).where(AuditLog.action == "pull_job.claim"))
    assert row.actor_type == ActorType.runner


def test_events_complete_and_profile_refresh(client, db_session, setup, make_api_key) -> None:
    job_id = pull(client, setup)["job_id"]
    _, rival = make_api_key(setup["owner_user"], scopes=["pull"], profile_ids=[setup["profile"].id], name="rival")
    assert next_job(client, setup).status_code == 200

    events = f"/v1/runner/jobs/{job_id}/events"
    assert client.post(events, json={"step": "preflight", "ms": 12}, headers=setup["runner"]).status_code == 204
    assert client.post(events, json={"step": "load", "alias": "sql", "ms": 900}, headers=setup["runner"]).status_code == 204
    assert_envelope(client.post(events, json={"step": "x"}, headers=bearer(rival)), 409, "job_not_claimable")

    status = client.get(f"/v1/pull-jobs/{job_id}", headers=setup["owner"]).json()
    assert status["status"] == "running"
    assert [(e["step"], e.get("alias"), e["ms"]) for e in status["events"]] == [("preflight", None, 12), ("load", "sql", 900)]

    report = {
        "status": "partial",
        "members": [
            {"alias": "sql", "ref": "curated/sql@1", "state": "loaded", "name": "sql", "load_ms": 900},
            {"alias": "medical", "ref": "curated/medical@1", "state": "failed", "error_code": "controller_load_failed"},
        ],
        "controller_health": {"max_loras": 6, "loaded_adapters": 1, "max_lora_rank": 128},
        "warnings": [{"code": "x", "message": "y"}],
        "error_code": None,
    }
    assert client.post(f"/v1/runner/jobs/{job_id}/complete", json=report, headers=setup["runner"]).status_code == 204
    done = client.get(f"/v1/pull-jobs/{job_id}", headers=setup["owner"]).json()
    assert done["status"] == "partial" and done["max_loras"] == 6 and done["finished_at"]
    assert [m["state"] for m in done["members"]] == ["loaded", "failed"]
    assert {"code": "x", "message": "y"} in done["warnings"]
    profile = db_session.get(ServerProfile, setup["profile"].id)
    db_session.refresh(profile)
    assert (profile.max_loras, profile.max_lora_rank) == (6, 128)
    assert_envelope(client.post(events, json={"step": "late"}, headers=setup["runner"]), 409, "job_not_claimable")
    assert_envelope(
        client.post(f"/v1/runner/jobs/{job_id}/complete", json=report, headers=setup["runner"]), 409, "job_not_claimable"
    )


def test_runner_key_scoped_to_profile(client, db_session, setup, make_user, make_api_key) -> None:
    owner = setup["owner_user"]
    other_profile = make_profile(db_session, owner)
    _, elsewhere = make_api_key(owner, scopes=["pull"], profile_ids=[other_profile.id], name="elsewhere")
    _, stranger = make_api_key(make_user("stranger"), scopes=["pull"])
    job_id = pull(client, setup)["job_id"]

    assert_envelope(next_job(client, setup, bearer(elsewhere)), 403, "profile_not_allowed")
    assert_envelope(next_job(client, setup, bearer(stranger)), 404, "not_found")
    assert next_job(client, setup).status_code == 200
    assert_envelope(
        client.post(f"/v1/runner/jobs/{job_id}/events", json={"step": "x"}, headers=bearer(elsewhere)), 403, "profile_not_allowed"
    )
    assert_envelope(client.post(f"/v1/runner/jobs/{uuid.uuid4()}/events", json={"step": "x"}, headers=setup["runner"]), 404)


def test_queued_job_expires_after_ttl(client, db_session, setup, settings) -> None:
    job_id = pull(client, setup)["job_id"]
    old = datetime.now(UTC) - timedelta(seconds=settings.pull_job_ttl + 5)
    db_session.execute(update(PullJob).where(PullJob.id == uuid.UUID(job_id)).values(created_at=old))
    db_session.flush()

    assert next_job(client, setup).status_code == 204
    expired = client.get(f"/v1/pull-jobs/{job_id}", headers=setup["owner"]).json()
    assert expired["status"] == "expired" and expired["error_code"] == "expired"


def test_silent_claimed_job_expires(client, db_session, setup, settings) -> None:
    job_id = pull(client, setup)["job_id"]
    assert next_job(client, setup).status_code == 200
    old = datetime.now(UTC) - timedelta(seconds=settings.pull_job_ttl + 5)
    db_session.execute(update(PullJob).where(PullJob.id == uuid.UUID(job_id)).values(updated_at=old))
    db_session.flush()

    assert client.get(f"/v1/pull-jobs/{job_id}", headers=setup["owner"]).json()["status"] == "expired"
    assert_envelope(
        client.post(f"/v1/runner/jobs/{job_id}/events", json={"step": "x"}, headers=setup["runner"]), 409, "job_not_claimable"
    )


def test_runner_goes_offline_after_threshold(client, db_session, setup, settings) -> None:
    assert next_job(client, setup).status_code == 204
    pull(client, setup, require_runner=True)
    profile = db_session.get(ServerProfile, setup["profile"].id)
    profile.runner_last_seen_at = datetime.now(UTC) - timedelta(seconds=settings.runner_offline_after + 1)
    db_session.flush()
    assert_envelope(
        client.post(
            "/v1/pools/ops/core/pull",
            json={"profile_id": str(profile.id), "wait_seconds": 0, "require_runner": True},
            headers=setup["owner"],
        ),
        409,
        "runner_offline",
    )


def test_concurrent_runners_never_double_claim(settings, engine) -> None:
    """Two runners long-poll the same profile on real, committed transactions; exactly one gets the job."""
    sm = make_sessionmaker(engine)
    tag = uuid.uuid4().hex[:8]
    with sm() as s:
        owner = User(hf_user_id=f"test:race-{tag}", hf_username=f"race-{tag}")
        s.add(owner)
        s.flush()
        make_adapter(s, owner, f"race-{tag}", namespace=f"race-{tag}")
        profile = make_profile(s, owner)
        keys = [
            create_api_key(s, owner, name=f"r{i}", scopes=["pull"], pepper=TEST_PEPPER, profile_ids=[profile.id])[1]
            for i in range(2)
        ]
        _, owner_key = create_api_key(s, owner, name="owner", scopes=["read", "pull", "write"], pepper=TEST_PEPPER)
        s.commit()
        profile_id = profile.id
    app = create_app(settings, engine=engine)
    results: list[int] = []
    try:
        with TestClient(app) as c:
            resp = c.post(
                "/v1/pools",
                json={
                    "name": "race",
                    "base_model": "Qwen/Qwen2.5-7B-Instruct",
                    "members": [{"adapter": f"race-{tag}/race-{tag}", "alias": "a"}],
                },
                headers=bearer(owner_key),
            )
            assert resp.status_code == 201, resp.text
            barrier = threading.Barrier(2)

            def poll(key: str) -> None:
                barrier.wait()
                r = c.get("/v1/runner/jobs/next", params={"profile_id": str(profile_id), "wait": 3}, headers=bearer(key))
                results.append(r.status_code)

            threads = [threading.Thread(target=poll, args=(k,)) for k in keys]
            for t in threads:
                t.start()
            queued = c.post(
                f"/v1/pools/race-{tag}/race/pull", json={"profile_id": str(profile_id), "wait_seconds": 0}, headers=bearer(owner_key)
            )
            assert queued.status_code == 202, queued.text
            for t in threads:
                t.join()
        assert sorted(results) == [200, 204]
    finally:
        with sm() as s:
            pool_ids = s.scalars(select(Pool.id).where(Pool.owner_id == owner.id)).all()
            s.execute(delete(PullJob).where(PullJob.pool_id.in_(pool_ids)))
            s.execute(delete(Pool).where(Pool.id.in_(pool_ids)))
            s.execute(delete(ServerProfile).where(ServerProfile.id == profile_id))
            adapter_ids = s.scalars(select(Adapter.id).where(Adapter.owner_id == owner.id)).all()
            s.execute(update(Adapter).where(Adapter.id.in_(adapter_ids)).values(latest_version_id=None))
            s.execute(delete(AdapterVersion).where(AdapterVersion.adapter_id.in_(adapter_ids)))
            s.execute(delete(Adapter).where(Adapter.id.in_(adapter_ids)))
            s.commit()
