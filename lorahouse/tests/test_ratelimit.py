"""Rate limits (spec §12.5) through the real app: 429 ``rate_limited`` envelopes with ``Retry-After``."""

import pytest

from lorahouse.api.ratelimit import install_rate_limiter
from tests.helpers import assert_envelope, bearer

LIMITS = {"anonymous": "2/minute", "read": "3/minute", "write": "2/minute", "auth": "1/minute"}


@pytest.fixture
def limited(app, settings):  # type: ignore[no-untyped-def]
    """The test app with tight ``LH_RATE_LIMITS``."""
    install_rate_limiter(app, settings.model_copy(update={"rate_limits": LIMITS}))
    return app


def assert_limited(resp, bucket: str) -> None:  # type: ignore[no-untyped-def]
    err = assert_envelope(resp, 429, "rate_limited")
    assert err["details"]["bucket"] == bucket
    assert int(resp.headers["retry-after"]) >= 1 and err["details"]["retry_after"] == int(resp.headers["retry-after"])


def test_anonymous_per_ip_and_invalid_keys_count(limited, client) -> None:
    assert client.get("/v1/adapters").status_code == 200
    assert_envelope(client.get("/v1/adapters", headers=bearer("lh_bogus000_" + "x" * 43)), 401, "unauthenticated")
    assert_limited(client.get("/v1/adapters"), "anonymous")
    assert_limited(client.get("/v1/adapters", headers=bearer("lh_bogus000_" + "x" * 43)), "anonymous")


def test_key_buckets_are_separate(limited, client, make_user, make_api_key) -> None:
    user = make_user()
    _, key_a = make_api_key(user)
    _, key_b = make_api_key(user)
    for _ in range(3):
        assert client.get("/v1/adapters", headers=bearer(key_a)).status_code == 200
    assert_limited(client.get("/v1/adapters", headers=bearer(key_a)), "read")
    assert client.get("/v1/adapters", headers=bearer(key_b)).status_code == 200
    assert client.delete(f"/v1/adapters/curated/{'x' * 3}", headers=bearer(key_a)).status_code == 404
    assert client.get("/healthz").status_code == 200


def test_session_and_auth_buckets(limited, client, login_as) -> None:
    csrf = login_as("rl-user")
    for _ in range(2):
        assert client.post("/v1/api-keys", json={"name": "k", "scopes": ["read"]}, headers=csrf).status_code == 201
    assert_limited(client.post("/v1/api-keys", json={"name": "k", "scopes": ["read"]}, headers=csrf), "write")
    assert client.get("/auth/login", follow_redirects=False).status_code != 429
    assert_limited(client.get("/auth/login", follow_redirects=False), "auth")
