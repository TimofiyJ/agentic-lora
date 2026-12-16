"""audit.record and denied-decision auditing."""

from sqlalchemy import select

from lorahouse import audit
from lorahouse.auth.principal import Principal
from lorahouse.models import AuditLog
from lorahouse.models.enums import ActorType, AuditOutcome
from tests.helpers import bearer


def test_record_from_principal_redacts(db_session, make_user, make_api_key) -> None:
    user = make_user()
    key, full = make_api_key(user)
    row = audit.record(
        db_session,
        "adapter.unlist",
        principal=Principal.from_key(key),
        target_type="adapter",
        target_id="curated/qwen25-sql",
        details={"reason": "superseded", "hf_token": "hf_abc", "note": f"used {full}", "nested": {"api_secret": "x"}},
    )
    assert row.id is not None
    assert row.actor_type == ActorType.agent and row.actor_user_id == user.id and row.actor_api_key_id == key.id
    assert row.outcome == AuditOutcome.ok
    assert row.details["reason"] == "superseded"
    assert row.details["hf_token"] == "[REDACTED]"
    assert full not in row.details["note"]
    assert row.details["nested"]["api_secret"] == "[REDACTED]"


def test_system_default(db_session) -> None:
    row = audit.record(db_session, "seed.import", details={"count": 71})
    assert row.actor_type == ActorType.system and row.actor_user_id is None


def test_denied_decision_is_audited(client, db_session, make_user, make_api_key) -> None:
    _, key = make_api_key(make_user(), scopes=["read"])
    resp = client.post("/v1/pools", json={}, headers=bearer(key))
    assert resp.status_code == 403
    row = db_session.scalars(select(AuditLog).where(AuditLog.action == "authz.denied")).one()
    assert row.outcome == AuditOutcome.denied
    assert row.target_id == "POST /v1/pools"
    assert row.details == {"code": "insufficient_scope", "required": "write"}
    assert row.request_id == resp.headers["x-request-id"]


def test_login_is_audited(client, db_session) -> None:
    client.get("/auth/dev-login", params={"username": "auditme"})
    row = db_session.scalars(select(AuditLog).where(AuditLog.action == "auth.login")).one()
    assert row.actor_type == ActorType.human and row.details["method"] == "dev_login"
