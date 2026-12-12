"""Jinja environment and template filters for the web UI (autoescape stays on)."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.templating import Jinja2Templates

from lorahouse.web.agent_view import highlight_json

WEB_DIR = Path(__file__).parent
STATIC_DIR = WEB_DIR / "static"
HTMX_URL = "https://unpkg.com/htmx.org@2.0.4/dist/htmx.min.js"

templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))


def short_sha(value: str | None, n: int = 7) -> str:
    """First ``n`` characters of a commit SHA, or an em dash."""
    return value[:n] if value else "—"


def human_bytes(value: int | None) -> str:
    """Format a byte count as KiB/MiB/GiB."""
    if value is None:
        return "—"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit in ("B", "KiB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"


def ago(value: datetime | str | None) -> str:
    """Relative time such as ``4 min ago``."""
    if value is None:
        return "never"
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    seconds = int((datetime.now(UTC) - value).total_seconds())
    if seconds < 0:
        return "in " + ago_span(-seconds)
    return ago_span(seconds) + " ago"


def ago_span(seconds: int) -> str:
    """Coarse duration: ``12 s``, ``4 min``, ``3 h``, ``2 d``."""
    for limit, div, unit in ((60, 1, "s"), (3600, 60, "min"), (86400, 3600, "h")):
        if seconds < limit:
            return f"{seconds // div} {unit}"
    return f"{seconds // 86400} d"


def fmt_dt(value: datetime | str | None, fmt: str = "%Y-%m-%d %H:%M") -> str:
    """Format a datetime in UTC."""
    if value is None:
        return "—"
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return value
    if value.tzinfo is not None:
        value = value.astimezone(UTC)
    return value.strftime(fmt)


def clock(value: datetime | str | None) -> str:
    """``HH:MM:SS.mmm`` for event logs."""
    if value is None:
        return "--:--:--.---"
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return value
    return value.astimezone(UTC).strftime("%H:%M:%S.") + f"{value.microsecond // 1000:03d}"


def num(value: float | None, digits: int = 2) -> str:
    """Compact number formatting for scores and eval values."""
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def signed(value: float | None, digits: int = 2) -> str:
    """Signed delta such as ``+0.12``."""
    if value is None:
        return "—"
    return f"{value:+.{digits}f}"


def short_model(value: str | None) -> str:
    """Drop the org prefix of an HF model id."""
    return value.rsplit("/", 1)[-1] if value else "—"


def jsonhl(value: Any) -> Any:
    """Jinja wrapper around :func:`highlight_json`."""
    return highlight_json(value)


templates.env.filters.update(
    short_sha=short_sha,
    human_bytes=human_bytes,
    ago=ago,
    dt=fmt_dt,
    clock=clock,
    num=num,
    signed=signed,
    short_model=short_model,
    json_hl=jsonhl,
)
templates.env.globals["htmx_url"] = HTMX_URL
