"""Server-rendered HTMX web UI (spec §9, Option B "Agent Console"). Owner: workstream E."""

from fastapi import APIRouter

from lorahouse.web import (
    account,
    adapter_pages,
    admin_pages,
    catalog,
    pool_pages,
    publish,
    settings_pages,
)
from lorahouse.web.render import STATIC_DIR, WEB_DIR, templates

router = APIRouter(include_in_schema=False)
for _area in (catalog, adapter_pages, pool_pages, publish, settings_pages, admin_pages, account):
    router.include_router(_area.router)

__all__ = ["STATIC_DIR", "WEB_DIR", "router", "templates"]
