"""HF OAuth login/callback with respx-mocked HF endpoints."""

from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select

from lorahouse.api import create_app
from lorahouse.auth.crypto import TokenCipher
from lorahouse.db import get_session
from lorahouse.models import User
from tests.helpers import assert_envelope

HF = "https://hf.test"


@pytest.fixture
def oauth_client(settings, engine, db_session):
    cfg = settings.model_copy(
        update={"hf_oauth_client_id": "cid", "hf_oauth_client_secret": SecretStr("csecret"), "hf_endpoint": HF, "dev_login": False}
    )
    app = create_app(cfg, engine=engine)

    def _session():
        yield db_session
        db_session.commit()

    app.dependency_overrides[get_session] = _session
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c, cfg


def _start(client: TestClient, write: int) -> str:
    resp = client.get("/auth/login", params={"write": write}, follow_redirects=False)
    assert resp.status_code == 302
    url = urlparse(resp.headers["location"])
    assert f"{url.scheme}://{url.netloc}{url.path}" == f"{HF}/oauth/authorize"
    query = parse_qs(url.query)
    assert query["redirect_uri"] == ["http://testserver/auth/callback"]
    assert ("write-repos" in query["scope"][0]) == bool(write)
    return query["state"][0]


@respx.mock
def test_callback_creates_user_and_encrypts_write_token(oauth_client, db_session) -> None:
    client, cfg = oauth_client
    state = _start(client, write=1)
    respx.post(f"{HF}/oauth/token").mock(
        return_value=httpx.Response(
            200, json={"access_token": "hf_" + "a" * 34, "expires_in": 3600, "scope": "openid profile write-repos manage-repos"}
        )
    )
    respx.get(f"{HF}/oauth/userinfo").mock(
        return_value=httpx.Response(
            200, json={"sub": "u123", "preferred_username": "tim", "name": "Tim", "orgs": [{"preferred_username": "lab"}]}
        )
    )
    resp = client.get("/auth/callback", params={"code": "c", "state": state}, follow_redirects=False)
    assert resp.status_code == 303, resp.text
    user = db_session.scalar(select(User).where(User.hf_user_id == "u123"))
    assert user.hf_username == "tim" and user.hf_orgs == ["lab"] and user.hf_write_access
    assert TokenCipher.from_settings(cfg).decrypt(user.hf_token_enc) == "hf_" + "a" * 34
    me = client.get("/v1/me").json()
    assert me["hf_username"] == "tim" and me["hf_write_access"] is True


@respx.mock
def test_callback_without_write_stores_no_token(oauth_client, db_session) -> None:
    client, _ = oauth_client
    state = _start(client, write=0)
    respx.post(f"{HF}/oauth/token").mock(
        return_value=httpx.Response(200, json={"access_token": "t", "scope": "openid profile"})
    )
    respx.get(f"{HF}/oauth/userinfo").mock(return_value=httpx.Response(200, json={"sub": "u9", "preferred_username": "ro"}))
    client.get("/auth/callback", params={"code": "c", "state": state}, follow_redirects=False)
    user = db_session.scalar(select(User).where(User.hf_user_id == "u9"))
    assert user.hf_token_enc is None and not user.hf_write_access


def test_state_mismatch(oauth_client) -> None:
    client, _ = oauth_client
    _start(client, write=0)
    assert_envelope(client.get("/auth/callback", params={"code": "c", "state": "forged"}), 400, "invalid_state")


@respx.mock
def test_hf_failure_is_424(oauth_client) -> None:
    client, _ = oauth_client
    state = _start(client, write=0)
    respx.post(f"{HF}/oauth/token").mock(return_value=httpx.Response(400, json={"error": "invalid_grant"}))
    assert_envelope(client.get("/auth/callback", params={"code": "c", "state": state}), 424, "hf_upstream_error")


def test_dev_login_absent_when_disabled(oauth_client) -> None:
    client, _ = oauth_client
    assert client.get("/auth/dev-login").status_code == 404


def test_login_unconfigured_is_503(client) -> None:
    assert_envelope(client.get("/auth/login", follow_redirects=False), 503, "unavailable")


def test_logout_clears_session(client, login_as) -> None:
    login_as()
    assert client.get("/v1/me").status_code == 200
    assert client.post("/auth/logout").status_code == 204
    assert client.get("/v1/me").status_code == 401
