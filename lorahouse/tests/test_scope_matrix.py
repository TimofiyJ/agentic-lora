"""Every /v1 route has exactly one AuthGuard and denies callers without the right credentials."""

import pytest

from lorahouse.api.routes import iter_v1_routes
from lorahouse.auth.deps import AuthGuard
from lorahouse.models.enums import Role
from tests.helpers import ALL_SCOPES, assert_envelope, bearer, fill_path

ROUTES = list(iter_v1_routes())
IDS = [f"{m} {p}" for m, p, _ in ROUTES]


def guards_of(route) -> list[AuthGuard]:  # type: ignore[no-untyped-def]
    found: list[AuthGuard] = []
    stack = list(route.dependant.dependencies)
    while stack:
        dep = stack.pop()
        if isinstance(dep.call, AuthGuard):
            found.append(dep.call)
        stack.extend(dep.dependencies)
    return found


def call(client, method: str, path: str, headers: dict[str, str] | None = None):  # type: ignore[no-untyped-def]
    kwargs = {"json": {}} if method in {"POST", "PUT", "PATCH"} else {}
    return client.request(method, fill_path(path), headers=headers or {}, **kwargs)


def test_route_inventory_matches_spec() -> None:
    assert len(ROUTES) == 41
    assert ("POST", "/v1/pools/{ns}/{name}/pull") in {(m, p) for m, p, _ in ROUTES}


@pytest.mark.parametrize("method,path,route", ROUTES, ids=IDS)
def test_exactly_one_guard(method, path, route) -> None:
    assert len(guards_of(route)) == 1, f"{method} {path} must declare exactly one AuthGuard"


@pytest.mark.parametrize("method,path,route", ROUTES, ids=IDS)
def test_anonymous(client, method, path, route) -> None:
    guard = guards_of(route)[0]
    resp = call(client, method, path)
    if guard.mode == "public":
        assert resp.status_code not in (401, 403), resp.text
    else:
        assert_envelope(resp, 401, "unauthenticated")


@pytest.mark.parametrize("method,path,route", ROUTES, ids=IDS)
def test_invalid_key_is_401(client, method, path, route) -> None:
    assert_envelope(call(client, method, path, bearer("lh_aaaaaaaa_" + "x" * 43)), 401, "unauthenticated")


@pytest.mark.parametrize("method,path,route", ROUTES, ids=IDS)
def test_key_missing_scope(client, make_user, make_api_key, method, path, route) -> None:
    guard = guards_of(route)[0]
    if not guard.scopes:
        pytest.skip("route requires no scope")
    lacking = [s for s in ALL_SCOPES if s not in guard.scopes]
    _, key = make_api_key(make_user(), scopes=lacking)
    err = assert_envelope(call(client, method, path, bearer(key)), 403, "insufficient_scope")
    assert err["details"]["required"] in guard.scopes


@pytest.mark.parametrize("method,path,route", ROUTES, ids=IDS)
def test_full_key(client, make_user, make_api_key, method, path, route) -> None:
    guard = guards_of(route)[0]
    _, key = make_api_key(make_user(role=Role.admin), scopes=ALL_SCOPES)
    resp = call(client, method, path, bearer(key))
    if guard.mode in ("session", "role"):
        assert_envelope(resp, 403, "session_required")
    else:
        assert resp.status_code not in (401, 403), resp.text


@pytest.mark.parametrize("method,path,route", ROUTES, ids=IDS)
def test_session(client, login_as, method, path, route) -> None:
    guard = guards_of(route)[0]
    csrf = login_as("plain-user", Role.user)
    resp = call(client, method, path, csrf)
    if guard.mode == "role":
        assert_envelope(resp, 403, "insufficient_role")
    else:
        assert resp.status_code not in (401, 403), resp.text
    if guard.mode == "role":
        admin_csrf = login_as("root", Role.admin)
        assert call(client, method, path, admin_csrf).status_code not in (401, 403)


@pytest.mark.parametrize(
    "method,path,route", [r for r in ROUTES if r[0] != "GET"], ids=[i for i in IDS if not i.startswith("GET")]
)
def test_session_without_csrf(client, login_as, method, path, route) -> None:
    login_as("root", Role.admin)
    assert_envelope(call(client, method, path), 403, "csrf_failed")
