"""structlog JSON logging with secret redaction and request-id middleware."""

import json
import logging
import os
import re
import secrets
import sys
import time
from contextvars import ContextVar
from typing import Any

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_request_id: ContextVar[str | None] = ContextVar("lh_request_id", default=None)

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_SECRET_PATTERNS = (re.compile(r"hf_[A-Za-z0-9]{30,}"), re.compile(r"lh_[a-z0-9]{8}_\w+"))
_SECRET_KEY = re.compile(r"(token|secret|password|authorization|cookie|pepper)", re.IGNORECASE)
REDACTED = "[REDACTED]"


def new_request_id() -> str:
    """Return a ULID-style id prefixed with ``req_``."""
    value = (int(time.time() * 1000) << 80) | secrets.randbits(80)
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 31])
        value >>= 5
    return "req_" + "".join(reversed(chars))


def get_request_id() -> str | None:
    """Return the request id bound to the current context, if any."""
    return _request_id.get()


def redact(value: Any, key: str | None = None) -> Any:
    """Recursively redact secrets from a value.

    Args:
        value: Any JSON-like value.
        key: The dict key this value sits under, if any.

    Returns:
        A copy with secret-looking keys and token patterns replaced.
    """
    if key is not None and _SECRET_KEY.search(key):
        return REDACTED
    if isinstance(value, dict):
        return {k: redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]
    if isinstance(value, str):
        for pattern in _SECRET_PATTERNS:
            value = pattern.sub(REDACTED, value)
    return value


def _redact_processor(_: Any, __: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: redact(v, k) if k != "event" else redact(v) for k, v in event_dict.items()}


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog and stdlib logging to emit JSON lines.

    Args:
        level: Log level name.
    """
    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _redact_processor,
    ]
    structlog.configure(
        processors=[*shared, structlog.processors.format_exc_info, structlog.processors.JSONRenderer()],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared, processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, structlog.processors.JSONRenderer()]
        )
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    if os.environ.get("LH_QUIET_ACCESS_LOG", "1") == "1":
        logging.getLogger("uvicorn.access").disabled = True


class RequestIdMiddleware:
    """Pure ASGI middleware: binds a request id, sets ``X-Request-ID`` and logs one access line.

    Args:
        app: The wrapped ASGI app.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.log = structlog.get_logger("lorahouse.access")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if re.fullmatch(r"[A-Za-z0-9_\-]{8,64}", incoming or "") else new_request_id()
        token = _request_id.set(request_id)
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", request_id.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            self.log.exception("unhandled_error")
            if response_started:
                raise
            await _send_internal_error(send_wrapper, request_id)
        finally:
            state = scope.get("state") or {}
            principal = state.get("principal")
            route = scope.get("route")
            self.log.info(
                "request",
                method=scope.get("method"),
                path=scope.get("path"),
                route=getattr(route, "path", None),
                status=status,
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                actor_type=getattr(principal, "actor_type", None),
                key_prefix=getattr(principal, "key_prefix", None),
            )
            structlog.contextvars.unbind_contextvars("request_id")
            _request_id.reset(token)


async def _send_internal_error(send: Send, request_id: str) -> None:
    body = json.dumps(
        {"error": {"code": "internal_error", "message": "Internal server error", "request_id": request_id}}
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 500,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": body})
