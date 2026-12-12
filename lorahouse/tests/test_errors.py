"""Error envelope for every error path."""

from fastapi import APIRouter

from lorahouse.errors import APIError
from lorahouse.logging import new_request_id
from tests.helpers import assert_envelope


def test_unknown_route_404(client) -> None:
    assert_envelope(client.get("/v1/nope"), 404, "not_found")


def test_stub_is_501(client) -> None:
    err = assert_envelope(client.get("/v1/adapters"), 501, "not_implemented")
    assert "not implemented" in err["message"]


def test_validation_422(client, login_as) -> None:
    csrf = login_as()
    err = assert_envelope(client.post("/v1/api-keys", json={"scopes": ["read"]}, headers=csrf), 422, "validation_failed")
    assert any(e["loc"][-1] == "name" for e in err["details"]["errors"])


def test_api_error_and_unhandled(app, client) -> None:
    router = APIRouter()

    @router.get("/_test/conflict")
    def conflict() -> None:
        raise APIError(429, "rate_limited", "slow down", {"bucket": "read"}, headers={"Retry-After": "7"})

    @router.get("/_test/boom")
    def boom() -> None:
        raise RuntimeError("secret detail")

    app.include_router(router)
    resp = client.get("/_test/conflict")
    err = assert_envelope(resp, 429, "rate_limited")
    assert err["details"] == {"bucket": "read"} and resp.headers["retry-after"] == "7"
    resp = client.get("/_test/boom")
    err = assert_envelope(resp, 500, "internal_error")
    assert "secret" not in err["message"]


def test_request_id_propagation(client) -> None:
    rid = "req_client_supplied_123"
    resp = client.get("/v1/nope", headers={"X-Request-ID": rid})
    assert resp.headers["x-request-id"] == rid and resp.json()["error"]["request_id"] == rid


def test_request_id_format() -> None:
    rid = new_request_id()
    assert rid.startswith("req_") and len(rid) == 30
