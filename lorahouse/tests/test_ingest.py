"""Register flow end to end: HTTP API → job queue → ``ingest_register`` handler → stored report (HF faked at HTTP)."""

import re

import pytest
from sqlalchemy import select

from lorahouse.models import Adapter, AuditLog, Job
from lorahouse.models.enums import Role
from tests.fixtures.adapters.support import *  # noqa: F403
from tests.fixtures.adapters.support import (
    LLAMA,
    fixture_files,
    listing,
    run_jobs,
    versions_of,
)
from tests.helpers import assert_envelope


def register(client, pub, hub, case="good", repo=None, subfolder="adapters/sql", card_data=None, **body):  # type: ignore[no-untyped-def]
    repo = repo or f"{pub.user.hf_username}/loras"
    if case is not None:
        hub.add_folder(repo, subfolder, fixture_files(case), card=card_data or {"license": "mit"})
    payload = {**listing(), "hf_repo_id": repo, "subfolder": subfolder, **body}
    return client.post("/v1/adapters", json=payload, headers=pub.headers)


def codes(report: list[dict], level: str = "error") -> set[str]:
    return {f["code"] for f in report if f["level"] == level}


def test_register_good_adapter_end_to_end(client, db_session, hub, publisher) -> None:
    pub = publisher()
    resp = register(client, pub, hub)
    assert resp.status_code == 202, resp.text
    body = resp.json()
    ref = f"{pub.user.hf_username}/qwen25-sql@1"
    assert body["ref"] == ref and body["version_status"] == "validating"

    pending = client.get(f"/v1/adapters/{pub.user.hf_username}/qwen25-sql/versions/1", headers=pub.headers).json()
    assert pending["status"] == "validating" and len(pending["hf_revision"]) == 40

    jobs = run_jobs(db_session)
    assert [j.kind for j in jobs] == ["ingest_register"] and str(jobs[0].id) == body["job_id"]
    detail = client.get(f"/v1/adapters/{pub.user.hf_username}/qwen25-sql/versions/1", headers=pub.headers).json()
    assert detail["status"] == "valid", detail["validation_report"]
    assert detail["r"] == 4 and detail["dtype"] == "F16" and detail["tensor_count"] == 8
    assert detail["target_modules"] == ["q_proj", "v_proj"] and detail["has_non_lora_tensors"] is False
    assert detail["lora_alpha"] == 8 and detail["config_json"]["peft_type"] == "LORA"
    weights = fixture_files("good")["adapter_model.safetensors"]
    assert detail["size_bytes"] == len(weights)
    assert detail["download"]["files"][1]["sha256"] == detail["safetensors_sha256"]
    assert detail["download"]["snippet"].endswith("--include 'adapters/sql/*'")

    weights_reads = [p for p in hub.paths() if p.startswith("GET") and "adapter_model.safetensors" in p]
    assert len(weights_reads) == 2 and weights_reads[0].endswith("[bytes=0-7]")

    adapter = db_session.scalar(select(Adapter).where(Adapter.name == "qwen25-sql"))
    assert adapter.status.value == "pending_review" and adapter.latest_version_id is not None
    embed = db_session.scalars(select(Job).where(Job.kind == "embed_card")).all()
    assert [j.payload["adapter_id"] for j in embed] == [str(adapter.id)]
    actions = set(db_session.scalars(select(AuditLog.action).where(AuditLog.target_id.in_([str(adapter.id), detail_id(db_session, ref)]))))
    assert {"adapter.register", "adapter_version.validated"} <= actions


def detail_id(session, ref: str) -> str:  # type: ignore[no-untyped-def]
    return str(versions_of(session, ref)[0].id)


def test_trusted_publisher_is_listed_directly(client, db_session, hub, publisher) -> None:
    pub = publisher(trusted_publisher=True)
    assert register(client, pub, hub).status_code == 202
    run_jobs(db_session)
    assert db_session.scalar(select(Adapter.status).where(Adapter.owner_id == pub.user.id)).value == "listed"


@pytest.mark.parametrize(
    "case,base,expected",
    [
        ("dora", None, {"dora_unsupported", "non_lora_tensors"}),
        ("modules_to_save", None, {"modules_to_save_unsupported", "non_lora_tensors"}),
        ("bundled_lm_head", LLAMA, {"non_lora_tensors", "too_large"}),
        ("rank_mismatch", None, {"rank_shape_mismatch"}),
        ("truncated", None, {"safetensors_invalid"}),
        ("pickle", None, {"pickle_file_present", "missing_file"}),
        ("vocab_change", None, {"vocab_change_unsupported"}),
        ("good", LLAMA, {"base_model_mismatch"}),
    ],
)
def test_invalid_artifacts_are_reported(client, db_session, hub, publisher, case, base, expected) -> None:
    pub = publisher(trusted_publisher=True)
    resp = register(client, pub, hub, case=case, **({"base_model": base} if base else {}))
    assert resp.status_code == 202, resp.text
    run_jobs(db_session)
    detail = client.get(f"/v1/adapters/{pub.user.hf_username}/qwen25-sql/versions/1", headers=pub.headers).json()
    assert detail["status"] == "invalid"
    assert codes(detail["validation_report"]) == expected
    assert detail["download"] is None
    adapter = db_session.scalar(select(Adapter).where(Adapter.owner_id == pub.user.id))
    assert adapter.status.value == "pending_review" and adapter.latest_version_id is None
    assert not db_session.scalars(select(Job).where(Job.kind == "embed_card")).all()


def test_bundled_lm_head_reads_only_the_header(client, db_session, hub, publisher) -> None:
    pub = publisher()
    register(client, pub, hub, case="bundled_lm_head", base_model=LLAMA)
    run_jobs(db_session)
    detail = client.get(f"/v1/adapters/{pub.user.hf_username}/qwen25-sql/versions/1", headers=pub.headers).json()
    finding = next(f for f in detail["validation_report"] if f["code"] == "non_lora_tensors")
    assert "base_model.model.lm_head.weight" in finding["details"]["tensors"]
    assert finding["details"]["non_lora_bytes"] == 2 * 128256 * 4096 * 2
    assert 300 * 1024**2 < finding["details"]["lora_bytes"] < finding["details"]["non_lora_bytes"]
    assert detail["has_non_lora_tensors"] is True and detail["r"] == 256 and detail["size_bytes"] > 2 * 1024**3
    ranges = [re.search(r"safetensors \[bytes=(\d+)-(\d+)\]$", p) for p in hub.paths()]
    served = sum(int(m[2]) - int(m[1]) + 1 for m in ranges if m)
    assert served < 64 * 1024


def test_unsloth_alias_and_hf_license_mismatch(client, db_session, hub, publisher) -> None:
    pub = publisher()
    register(client, pub, hub, case="unsloth_llama", base_model=LLAMA, license="apache-2.0")
    run_jobs(db_session)
    detail = client.get(f"/v1/adapters/{pub.user.hf_username}/qwen25-sql/versions/latest", headers=pub.headers).json()
    assert detail["status"] == "valid"
    assert codes(detail["validation_report"], "warn") == {"license_mismatch_hf"}
    assert db_session.scalar(select(Adapter.license).where(Adapter.owner_id == pub.user.id)) == "Apache-2.0"


def test_transient_hf_error_is_retried(client, db_session, hub, publisher) -> None:
    pub = publisher()
    register(client, pub, hub)
    hub.fail[r"adapter_model\.safetensors"] = [503]
    (job,) = run_jobs(db_session)
    db_session.refresh(job)
    assert job.status.value == "queued" and job.attempts == 1 and "503" in job.last_error
    assert versions_of(db_session, f"{pub.user.hf_username}/qwen25-sql")[0].status.value == "validating"
    job.run_after = job.created_at
    db_session.flush()
    run_jobs(db_session)
    assert versions_of(db_session, f"{pub.user.hf_username}/qwen25-sql")[0].status.value == "valid"


def test_sync_register_errors(client, db_session, hub, publisher, make_user) -> None:
    pub = publisher()
    foreign = register(client, pub, hub, repo="someone-else/loras")
    assert_envelope(foreign, 403, "namespace_forbidden")
    assert_envelope(register(client, pub, hub, namespace="curated", upstream_author="x"), 403, "namespace_forbidden")
    assert_envelope(register(client, pub, hub, case=None, repo=f"{pub.user.hf_username}/missing"), 424, "hf_upstream_error")
    hub.add_folder(f"{pub.user.hf_username}/gated", None, fixture_files("good"), gated="manual")
    assert_envelope(register(client, pub, hub, case=None, repo=f"{pub.user.hf_username}/gated", subfolder=None), 424, "hf_upstream_error")
    assert_envelope(register(client, pub, hub, subfolder="../etc"), 422, "validation_failed")
    bad_card = register(client, pub, hub, license="unknown", card=listing()["card"] | {"capability_summary": "<b>short</b> text here!!"})
    err = assert_envelope(bad_card, 422, "validation_failed")
    assert {f["code"] for f in err["details"]["report"]} == {"license_not_spdx", "length"}

    org_user = publisher(hf_orgs=["acme"])
    assert register(client, org_user, hub, repo="acme/loras").status_code == 202


def test_new_versions_and_duplicates(client, db_session, hub, publisher) -> None:
    pub = publisher()
    repo = f"{pub.user.hf_username}/loras"
    assert register(client, pub, hub, repo=repo).status_code == 202
    dup = client.post("/v1/adapters", json={**listing(name="other-name"), "hf_repo_id": repo, "subfolder": "adapters/sql"}, headers=pub.headers)
    assert assert_envelope(dup, 409, "already_registered")["details"]["ref"] == f"{pub.user.hf_username}/qwen25-sql@1"
    run_jobs(db_session)
    hub.add_folder(repo, "adapters/sql", fixture_files("good"))
    second = client.post("/v1/adapters", json={**listing(), "hf_repo_id": repo, "subfolder": "adapters/sql"}, headers=pub.headers)
    assert second.status_code == 202 and second.json()["ref"].endswith("@2")
    immutable = client.post("/v1/adapters", json={**listing(base_model=LLAMA), "hf_repo_id": repo, "subfolder": "x"}, headers=pub.headers)
    assert_envelope(immutable, 422, "immutable_field")
    run_jobs(db_session)
    versions = versions_of(db_session, f"{pub.user.hf_username}/qwen25-sql")
    assert [v.status.value for v in versions] == ["valid", "valid"]
    adapter = db_session.get(Adapter, versions[0].adapter_id)
    assert adapter.latest_version_id == versions[1].id

    other = publisher()
    steal = client.post(
        "/v1/adapters",
        json={**listing(namespace=pub.user.hf_username), "hf_repo_id": f"{other.user.hf_username}/x"},
        headers=other.headers,
    )
    assert_envelope(steal, 403, "namespace_forbidden")


def test_curator_registers_curated(client, db_session, hub, publisher) -> None:
    curator = publisher(role=Role.curator)
    resp = register(client, curator, hub, repo="pavan01729/adaptive-minds-loras", namespace="curated", upstream_author="pavan01729")
    assert resp.status_code == 202 and resp.json()["ref"] == "curated/qwen25-sql@1"
    missing_author = register(client, curator, hub, repo="pavan01729/other", namespace="curated", name="x2")
    assert "upstream_author_required" in {f["code"] for f in assert_envelope(missing_author, 422)["details"]["report"]}


def test_pending_versions_are_hidden_from_strangers(client, db_session, hub, publisher) -> None:
    pub = publisher()
    register(client, pub, hub)
    path = f"/v1/adapters/{pub.user.hf_username}/qwen25-sql/versions/1"
    assert_envelope(client.get(path), 404, "not_found")
    assert_envelope(client.get(path, headers=publisher().headers), 404, "not_found")
    assert client.get(path, headers=pub.headers).status_code == 200
    assert_envelope(client.get(f"/v1/adapters/{pub.user.hf_username}/qwen25-sql/versions/abc", headers=pub.headers), 400)
