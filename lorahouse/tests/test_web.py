"""Web UI (Jinja + HTMX) rendered through the real app: every page for anonymous and signed-in users, plus key forms."""

import pytest
from sqlalchemy import select

from lorahouse.models import Adapter, ApiKey, User
from lorahouse.models.enums import AdapterStatus, Role
from tests.contract.factories import make_adapter, make_profile

PUBLIC = ["/", "/adapters", "/adapters?q=sql", "/a/curated/sql", "/a/curated/sql/v/1", "/login", "/pools", "/p/{owner}/core"]
SIGNED_IN = ["/me/adapters", "/publish", "/settings/keys", "/settings/profiles", "/pools/new", "/pull-jobs/{job}"]
CURATOR = ["/admin/review"]
ADMIN = ["/admin/audit"]


@pytest.fixture
def site(client, db_session, make_user, login_as):  # type: ignore[no-untyped-def]
    """Listed + pending adapters, a public pool and a queued pull job owned by an admin's session."""
    curator = make_user("web-curator", Role.curator)
    for name in ("sql", "law"):
        make_adapter(db_session, curator, name)
    make_adapter(db_session, curator, "pending-one", status=AdapterStatus.pending_review)
    csrf = login_as("web-admin", Role.admin)
    admin = db_session.scalar(select(User).where(User.hf_username == "web-admin"))
    profile = make_profile(db_session, admin)
    members = [{"adapter": "curated/sql", "alias": "sql"}, {"adapter": "curated/law", "alias": "law"}]
    pool = client.post("/v1/pools", json={"name": "core", "base_model": "Qwen/Qwen2.5-7B-Instruct", "members": members}, headers=csrf)
    assert pool.status_code == 201, pool.text
    pulled = client.post("/v1/pools/web-admin/core/pull", json={"profile_id": str(profile.id), "wait_seconds": 0}, headers=csrf)
    assert pulled.status_code == 202, pulled.text
    return {"csrf": csrf, "owner": "web-admin", "job": pulled.json()["job_id"]}


def paths(site, group: list[str]) -> list[str]:  # type: ignore[no-untyped-def]
    return [p.format(owner=site["owner"], job=site["job"]) for p in group]


def assert_html(resp, path: str) -> str:  # type: ignore[no-untyped-def]
    assert resp.status_code == 200, f"{path}: {resp.status_code} {resp.text[:500]}"
    assert resp.headers["content-type"].startswith("text/html"), path
    return resp.text


def test_admin_sees_every_page(client, site) -> None:
    for path in paths(site, PUBLIC + SIGNED_IN + CURATOR + ADMIN):
        assert_html(client.get(path), path)
    assert "pending-one" in client.get("/admin/review").text
    catalog = client.get("/adapters").text
    assert "/a/curated/sql" in catalog and "/a/curated/law" in catalog and "pending-one" not in catalog


def test_anonymous_sees_public_pages_and_is_sent_to_login(client, site) -> None:
    client.post("/logout", data={"csrf_token": site["csrf"]["X-CSRF-Token"]})
    client.cookies.clear()
    for path in paths(site, PUBLIC):
        assert_html(client.get(path), path)
    for path in paths(site, SIGNED_IN + CURATOR + ADMIN):
        resp = client.get(path, follow_redirects=False)
        assert resp.status_code == 303 and resp.headers["location"].startswith("/login?next="), path
    assert client.get("/a/curated/pending-one").status_code == 404


def test_plain_user_cannot_open_admin_pages(client, login_as) -> None:
    login_as("web-plain")
    for path in CURATOR + ADMIN:
        assert client.get(path).status_code == 403, path


def test_key_form_and_review_actions(client, db_session, site) -> None:
    token = site["csrf"]["X-CSRF-Token"]
    created = client.post("/settings/keys", data={"name": "from-web", "scopes": ["read", "pull"], "csrf_token": token})
    page = assert_html(created, "/settings/keys")
    key = db_session.scalar(select(ApiKey).where(ApiKey.name == "from-web"))
    assert key is not None and key.scopes == ["read", "pull"] and f"lh_{key.prefix}_" in page
    assert client.post("/settings/keys", data={"name": "no-csrf", "scopes": ["read"]}).status_code == 403
    assert db_session.scalar(select(ApiKey).where(ApiKey.name == "no-csrf")) is None

    approved = client.post("/admin/review/curated/pending-one/approve", data={"csrf_token": token}, follow_redirects=False)
    assert approved.status_code == 303 and approved.headers["location"] == "/admin/review"
    db_session.expire_all()
    assert db_session.scalar(select(Adapter.status).where(Adapter.name == "pending-one")) == AdapterStatus.listed
    assert_html(client.get("/a/curated/pending-one"), "/a/curated/pending-one")
