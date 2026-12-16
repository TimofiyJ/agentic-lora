"""REST error envelope (spec §7) and the exception handlers that emit it."""

from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from lorahouse.logging import get_request_id

log = structlog.get_logger(__name__)

DEFAULT_CODES: dict[int, str] = {
    400: "invalid_request",
    401: "unauthenticated",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    408: "wait_timeout",
    409: "conflict",
    413: "too_large",
    422: "validation_failed",
    424: "hf_upstream_error",
    429: "rate_limited",
    500: "internal_error",
    501: "not_implemented",
    503: "unavailable",
}


class APIError(Exception):
    """An error rendered as the spec §7 envelope.

    Args:
        status_code: HTTP status.
        code: Machine-readable error code, e.g. ``insufficient_scope``.
        message: Human-readable message.
        details: Optional structured details.
        headers: Optional extra response headers (e.g. ``Retry-After``).
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers


def unauthenticated(message: str = "Authentication required") -> APIError:
    """Return a 401 ``unauthenticated`` error."""
    return APIError(401, "unauthenticated", message, headers={"WWW-Authenticate": "Bearer"})


def forbidden(code: str, message: str, details: dict[str, Any] | None = None) -> APIError:
    """Return a 403 error with the given code."""
    return APIError(403, code, message, details)


def not_found(what: str = "Resource") -> APIError:
    """Return a 404 ``not_found`` error."""
    return APIError(404, "not_found", f"{what} not found")


def not_implemented(feature: str | None = None) -> APIError:
    """Return the 501 used by stub endpoints until their phase lands."""
    return APIError(501, "not_implemented", f"{feature or 'This endpoint'} is not implemented yet")


def error_body(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the envelope dict.

    Args:
        code: Error code.
        message: Error message.
        details: Optional details.

    Returns:
        ``{"error": {...}}`` with the current request id.
    """
    body: dict[str, Any] = {"code": code, "message": message, "request_id": get_request_id()}
    if details is not None:
        body["details"] = details
    return {"error": body}


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Render an envelope as a JSON response."""
    return JSONResponse(error_body(code, message, details), status_code=status_code, headers=headers)


async def _api_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, APIError)
    return error_response(exc.status_code, exc.code, exc.message, exc.details, exc.headers)


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = DEFAULT_CODES.get(exc.status_code, "error")
    message = exc.detail if isinstance(exc.detail, str) else code
    return error_response(exc.status_code, code, message, headers=getattr(exc, "headers", None))


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = [
        {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")} for e in exc.errors()
    ]
    return error_response(422, "validation_failed", "Request validation failed", {"errors": errors})


async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled_error", exc_type=type(exc).__name__)
    return error_response(500, "internal_error", "Internal server error")


def install_error_handlers(app: FastAPI) -> None:
    """Register every handler so all 4xx/5xx responses use the envelope.

    Args:
        app: The FastAPI application.
    """
    app.add_exception_handler(APIError, _api_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(Exception, _unhandled)
