"""Upload flow through the API: session → file PUTs → complete → ``ingest_upload`` push to the (fake) Hub."""

import hashlib
import uuid
from pathlib import Path

from sqlalchemy import select

from lorahouse.auth.crypto import TokenCipher
from lorahouse.models import Adapter, AuditLog, UploadSession
from lorahouse.models.enums import UploadStatus
from tests.fixtures.adapters.support import *  # noqa: F403
from tests.fixtures.adapters.support import (
    fixture_files,
    listing,
    run_jobs,
    versions_of,
)
from tests.helpers import assert_envelope


def writer(publisher, settings, **fields):  # type: ignore[no-untyped-def]
    """A publisher who granted HF write access (token stored encrypted, as after OAuth)."""
    token = TokenCipher.from_settings(settings).encrypt("hf_" + "w" * 34)
    return publisher(hf_token_enc=token, hf_token_scopes=["openid", "write-repos"], enc_key_id=settings.token_enc_key_id, **fields)


def start(client, pub, repo=None, **body):  # type: ignore[no-untyped-def]
    payload = {"hf_repo_id": repo or f"{pub.user.hf_username}/new-lora", **body}
    return client.post("/v1/uploads", json=payload, headers=pub.headers)


def put(client, pub, upload_id, name, data):  # type: ignore[no-untyped-def]
    return client.put(f"/v1/uploads/{upload_id}/files/{name}", content=data, headers=pub.headers)


def test_upload_pushes_to_hf_and_validates(client, db_session, hub, publisher, settings) -> None:
    pub = writer(publisher, settings)
    created = start(client, pub, subfolder="sql", private=True)
    assert created.status_code == 201, created.text
    upload_id = created.json()["upload_id"]
    assert created.json()["max_bytes"] == settings.max_adapter_bytes

    files = fixture_files("good")
    for name, data in files.items():
        resp = put(client, pub, upload_id, name, data)
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"filename": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert_envelope(put(client, pub, upload_id, "adapter_model.bin", b"pickle"), 400, "file_not_allowed")
    assert (Path(settings.upload_dir) / upload_id / "adapter_model.safetensors").read_bytes() == files["adapter_model.safetensors"]

    done = client.post(f"/v1/uploads/{upload_id}/complete", json=listing(name="new-lora"), headers=pub.headers)
    assert done.status_code == 202, done.text
    ref = f"{pub.user.hf_username}/new-lora"
    assert done.json()["ref"] == f"{ref}@1" and done.json()["version_status"] == "validating"
    assert_envelope(put(client, pub, upload_id, "adapter_config.json", b"{}"), 409, "upload_closed")

    jobs = run_jobs(db_session)
    assert "ingest_upload" in [j.kind for j in jobs]
    (commit,) = hub.commits
    assert commit["repo"] == f"{pub.user.hf_username}/new-lora"
    assert set(commit["files"]) == {"sql/adapter_config.json", "sql/adapter_model.safetensors", "sql/README.md"}
    assert commit["files"]["sql/adapter_model.safetensors"] == files["adapter_model.safetensors"]
    readme = commit["files"]["sql/README.md"].decode()
    assert readme.startswith("---\n") and "library_name: peft" in readme and f"# {ref}" in readme
    assert hub.created and hub.created[0]["visibility"] == "private"

    (version,) = versions_of(db_session, ref)
    assert version.status.value == "valid" and version.hf_revision == commit["oid"] and version.hf_subfolder == "sql"
    detail = client.get(f"/v1/adapters/{ref}/versions/1", headers=pub.headers).json()
    assert detail["status"] == "valid" and detail["ingest_source"] == "upload"
    upload = db_session.get(UploadSession, uuid.UUID(upload_id))
    assert upload.status == UploadStatus.completed and not (Path(settings.upload_dir) / upload_id).exists()
    actions = set(db_session.scalars(select(AuditLog.action)))
    assert {"upload.create", "upload.file", "upload.complete", "adapter.hf_push"} <= actions


def test_upload_guards_and_invalid_files(client, db_session, hub, publisher, settings) -> None:
    no_consent = publisher()
    assert_envelope(start(client, no_consent), 403, "hf_write_not_granted")
    pub = writer(publisher, settings, hf_orgs=["acme"])
    assert_envelope(start(client, pub, repo="someone-else/x"), 403, "namespace_forbidden")
    assert start(client, pub, repo="acme/x").status_code == 201

    upload_id = start(client, pub).json()["upload_id"]
    stranger = writer(publisher, settings)
    assert_envelope(put(client, stranger, upload_id, "adapter_config.json", b"{}"), 404, "not_found")
    for name, data in fixture_files("rank_mismatch").items():
        assert put(client, pub, upload_id, name, data).status_code == 200
    bad = client.post(f"/v1/uploads/{upload_id}/complete", json=listing(name="bad-lora"), headers=pub.headers)
    err = assert_envelope(bad, 422, "validation_failed")
    assert "rank_shape_mismatch" in {f["code"] for f in err["details"]["report"]}
    assert hub.commits == [] and db_session.scalar(select(Adapter).where(Adapter.name == "bad-lora")) is None

    assert client.delete(f"/v1/uploads/{upload_id}", headers=pub.headers).status_code == 204
    assert not (Path(settings.upload_dir) / upload_id).exists()
    assert_envelope(put(client, pub, upload_id, "adapter_config.json", b"{}"), 409, "upload_closed")


def test_upload_size_and_daily_quota(app, client, db_session, hub, publisher, settings) -> None:
    app.state.settings = settings.model_copy(update={"upload_daily_bytes": 1000, "max_adapter_bytes": 600})
    pub = writer(publisher, settings)
    upload_id = start(client, pub).json()["upload_id"]
    assert_envelope(put(client, pub, upload_id, "adapter_model.safetensors", b"x" * 601), 413, "too_large")
    assert put(client, pub, upload_id, "adapter_model.safetensors", b"x" * 600).status_code == 200
    over = put(client, pub, upload_id, "adapter_model.safetensors", b"x" * 500)
    assert_envelope(over, 429, "upload_quota_exceeded")
    assert "retry-after" in over.headers
