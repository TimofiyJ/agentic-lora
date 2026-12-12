"""``/v1`` routers, one module per API area (spec §7)."""

from collections.abc import Iterator

from fastapi import APIRouter
from fastapi.routing import APIRoute

from lorahouse.api.routes import adapters, admin, auth, compat, pools, runner, uploads

AREA_ROUTERS: tuple[APIRouter, ...] = (
    auth.router,
    adapters.router,
    uploads.router,
    compat.router,
    pools.router,
    runner.router,
    admin.router,
)


def build_v1_router() -> APIRouter:
    """Return the ``/v1`` router with every area mounted.

    Returns:
        The combined router.
    """
    v1 = APIRouter(prefix="/v1")
    for area in AREA_ROUTERS:
        v1.include_router(area)
    return v1


def iter_v1_routes() -> Iterator[tuple[str, str, APIRoute]]:
    """Yield ``(method, full_path, route)`` for every ``/v1`` endpoint.

    Walks the area routers directly instead of FastAPI's private flattened routes.

    Yields:
        One tuple per method of each route.
    """
    for area in AREA_ROUTERS:
        for route in area.routes:
            if isinstance(route, APIRoute):
                for method in sorted(route.methods or ()):
                    yield method, f"/v1{route.path}", route
