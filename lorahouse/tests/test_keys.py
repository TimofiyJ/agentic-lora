"""API key creation, verification, and the /v1/api-keys + /v1/me endpoints."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from lorahouse.auth.keys import (
    KEY_PATTERN,
    authenticate_key,
    create_api_key,
    hash_secret,
)
from lorahouse.models import ApiKey, AuditLog
from lorahouse.models.enums import Role
from tests.helpers import TEST_PEPPER, assert_envelope, bearer


def test_created_key_format_and_peppered_hash(client, login_as, db_session) -> None:
    csrf = login_as("fmt")
    body = client.post("/v1/api-keys", json={"name": "k", "scopes": ["read"]}, headers=csrf).json()
    full = body["key"]
    assert KEY_PATTERN.match(full)
    _, prefix, secret = full.split("_", 2)
    assert prefix == body["prefix"] and len(prefix) == 8 and len(secret) == 43
    row = db_session.get(ApiKey, uuid.UUID(body["id"]))
    assert len(row.key_hash) == 32 and secret.encode() not in row.key_hash
    assert row.key_hash != hash_secret(secret, "q" * 40)
    assert_envelope(client.get("/v1/me", headers=bearer(f"lh_{prefix}_{'x' * 43}")), 401, "unauthenticated")
    assert_envelope(client.get("/v1/me", headers=bearer("lh_short_x")), 401, "unauthenticated")


def test_create_and_verify(db_session, make_user) -> None:
    user = make_user()
    row, full = create_api_key(db_session, user, name="orchestrator", scopes=["pull", "read"], pepper=TEST_PEPPER)
    assert row.scopes == ["read", "pull"]
    assert full.split("_")[2] not in row.key_hash.hex()
    assert row.expires_at - datetime.now(UTC) > timedelta(days=89)
    assert authenticate_key(db_session, full, TEST_PEPPER).id == row.id
    assert authenticate_key(db_session, full[:-1] + ("A" if full[-1] != "A" else "B"), TEST_PEPPER) is None
    assert authenticate_key(db_session, full, "z" * 40) is None


def test_revoked_expired_disabled(db_session, make_user, make_api_key) -> None:
    user = make_user()
    row, full = make_api_key(user)
    row.revoked_at = datetime.now(UTC)
    assert authenticate_key(db_session, full, TEST_PEPPER) is None
    row2, full2 = make_api_key(user)
    row2.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    assert authenticate_key(db_session, full2, TEST_PEPPER) is None
    _, full3 = make_api_key(user)
    user.disabled_at = datetime.now(UTC)
    assert authenticate_key(db_session, full3, TEST_PEPPER) is None


def test_last_used_throttled(db_session, make_user, make_api_key) -> None:
    row, full = make_api_key(make_user())
    t0 = datetime.now(UTC)
    authenticate_key(db_session, full, TEST_PEPPER, now=t0)
    authenticate_key(db_session, full, TEST_PEPPER, now=t0 + timedelta(seconds=30))
    assert row.last_used_at == t0
    authenticate_key(db_session, full, TEST_PEPPER, now=t0 + timedelta(seconds=61))
    assert row.last_used_at == t0 + timedelta(seconds=61)


@pytest.mark.parametrize("scopes,days", [([], 90), (["admin"], 90), (["read"], 0), (["read"], 366)])
def test_create_rejects_bad_input(client, login_as, scopes, days) -> None:
    csrf = login_as()
    resp = client.post("/v1/api-keys", json={"name": "k", "scopes": scopes, "expires_in_days": days}, headers=csrf)
    assert resp.status_code in (400, 422), resp.text
    assert_envelope(resp, resp.status_code)
    assert client.get("/v1/api-keys").json() == []


def test_key_crud_via_session(client, login_as, db_session) -> None:
    csrf = login_as("tim")
    resp = client.post("/v1/api-keys", json={"name": "orchestrator", "scopes": ["read", "pull"]}, headers=csrf)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    key, key_id = body["key"], body["id"]
    assert body["scopes"] == ["read", "pull"] and body["prefix"] == key[3:11]

    listed = client.get("/v1/api-keys").json()
    assert [k["id"] for k in listed] == [key_id] and "key" not in listed[0]

    me = client.get("/v1/me", headers=bearer(key)).json()
    assert me["hf_username"] == "tim" and me["scopes"] == ["read", "pull"] and me["via"] == "api_key"

    assert client.delete(f"/v1/api-keys/{key_id}", headers=csrf).status_code == 204
    assert_envelope(client.get("/v1/me", headers=bearer(key)), 401, "unauthenticated")
    assert client.get("/v1/api-keys").json() == []
    actions = db_session.scalars(select(AuditLog.action).order_by(AuditLog.id)).all()
    assert "api_key.create" in actions and "api_key.revoke" in actions


def test_session_me_has_all_scopes_and_csrf(client, login_as) -> None:
    csrf = login_as("ana", Role.curator)
    me = client.get("/v1/me").json()
    assert me["scopes"] == ["read", "pull", "write", "delete"]
    assert me["role"] == "curator" and me["csrf_token"] == csrf["X-CSRF-Token"]


def test_invalid_scope_is_400(client, login_as) -> None:
    csrf = login_as()
    err = assert_envelope(client.post("/v1/api-keys", json={"name": "k", "scopes": ["admin"]}, headers=csrf), 400)
    assert err["code"] == "invalid_scope"


def test_csrf_required_for_session_mutations(client, login_as) -> None:
    login_as()
    assert_envelope(client.post("/v1/api-keys", json={"name": "k", "scopes": ["read"]}), 403, "csrf_failed")


def test_keys_cannot_manage_keys(client, make_user, make_api_key) -> None:
    _, key = make_api_key(make_user())
    assert_envelope(client.get("/v1/api-keys", headers=bearer(key)), 403, "session_required")
    resp = client.post("/v1/api-keys", json={"name": "k", "scopes": ["read"]}, headers=bearer(key))
    assert_envelope(resp, 403, "session_required")


def test_cannot_revoke_foreign_key(client, login_as, make_user, make_api_key, db_session) -> None:
    other_key, _ = make_api_key(make_user())
    csrf = login_as()
    assert_envelope(client.delete(f"/v1/api-keys/{other_key.id}", headers=csrf), 404, "not_found")
    assert db_session.get(ApiKey, other_key.id).revoked_at is None


def test_foreign_profile_ids_rejected(client, login_as) -> None:
    csrf = login_as()
    resp = client.post(
        "/v1/api-keys", json={"name": "runner", "scopes": ["pull"], "profile_ids": [str(uuid.uuid4())]}, headers=csrf
    )
    assert_envelope(resp, 404, "profile_not_found")
