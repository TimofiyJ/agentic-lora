"""Request rate limits (spec §12.5), overridable with ``LH_RATE_LIMITS`` (§13.3).

Counters live in process memory (GCRA, one timestamp per bucket key). The spec
runs a single ``api`` replica and only ``api`` serves HTTP (the worker and the
runner do not), so per-process state is exact; move it to Postgres or Redis
before running several api replicas.

Buckets are keyed by API key prefix for key callers, by user id for browser
sessions and by client IP for anonymous callers. The limits are applied by
router-level dependencies, not by the routes' auth guards: they identify the
caller (reusing the guard's cached principal) but never authorise anything.
"""

import ipaddress
import math
import re
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass

from fastapi import Depends, FastAPI, Request
from fastapi.routing import APIRoute
from prometheus_client import Counter
from sqlalchemy.orm import Session

from lorahouse.auth.deps import SAFE_METHODS, AuthGuard, resolve_principal
from lorahouse.config import Settings
from lorahouse.db import get_session
from lorahouse.errors import APIError

RATE_LIMITED = Counter("rate_limited_total", "Requests rejected by a rate limit", ["bucket"])

DEFAULT_LIMITS: dict[str, str] = {
    "anonymous": "60/minute",
    "read": "120/minute",
    "write": "30/minute",
    "pull": "10/minute",
    "delete": "10/minute",
    "upload": "30/minute",
    "runner": "300/minute",
    "auth": "10/minute",
}
AUTH_LIMITED_PATHS = frozenset({"/auth/login", "/auth/callback"})
PULL_PATH = "/v1/pools/{ns}/{name}/pull"
UNLIMITED = frozenset({"unlimited", "none", "off"})
_PERIODS = {
    "s": 1, "sec": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
}  # fmt: skip
_RATE = re.compile(r"^\s*(\d+)\s*(?:/\s*(\d*)\s*([a-z]+))?\s*$")
_PRUNE_EVERY = 60.0


@dataclass(frozen=True)
class Rate:
    """``limit`` requests per ``period`` seconds, with bursts of up to ``limit``."""

    limit: int
    period: float


def parse_rate(value: str) -> Rate | None:
    """Parse ``"120/minute"``, ``"10/5m"``, ``"30"`` (per minute) or ``"unlimited"``.

    Args:
        value: Rate expression.

    Returns:
        The rate, or None when unlimited.

    Raises:
        ValueError: If the expression is malformed or the count is zero.
    """
    if value.strip().lower() in UNLIMITED:
        return None
    match = _RATE.match(value.lower())
    if not match or (match.group(3) and match.group(3) not in _PERIODS):
        raise ValueError(f"invalid rate {value!r}; expected e.g. '120/minute' or 'unlimited'")
    count = int(match.group(1))
    if count <= 0:
        raise ValueError(f"invalid rate {value!r}; use 'unlimited' to disable a bucket")
    multiplier = int(match.group(2) or 1)
    period = _PERIODS[match.group(3)] * multiplier if match.group(3) else 60
    return Rate(count, float(period))


def resolve_limits(overrides: dict[str, str] | None) -> dict[str, Rate | None]:
    """Merge ``LH_RATE_LIMITS`` over the spec defaults.

    Args:
        overrides: Bucket name to rate expression.

    Returns:
        Every bucket's rate (None = unlimited).

    Raises:
        ValueError: On an unknown bucket name or a malformed rate.
    """
    unknown = set(overrides or {}) - set(DEFAULT_LIMITS)
    if unknown:
        raise ValueError(f"LH_RATE_LIMITS: unknown buckets {sorted(unknown)}; known: {sorted(DEFAULT_LIMITS)}")
    merged = {**DEFAULT_LIMITS, **(overrides or {})}
    return {bucket: parse_rate(expr) for bucket, expr in merged.items()}


class RateLimiter:
    """In-process GCRA limiter; thread-safe (sync dependencies run in the threadpool).

    Args:
        limits: Rate per bucket (None = unlimited).
        trusted_proxies: Networks whose ``X-Forwarded-For`` is honoured.
    """

    def __init__(self, limits: dict[str, Rate | None], trusted_proxies: Iterable[str] = ()) -> None:
        self.limits = limits
        self.trusted_proxies = tuple(ipaddress.ip_network(cidr, strict=False) for cidr in trusted_proxies)
        self._tat: dict[str, float] = {}
        self._lock = threading.Lock()
        self._last_prune = time.monotonic()

    def hit(self, bucket: str, identity: str) -> float:
        """Count one request.

        Args:
            bucket: Bucket name.
            identity: ``key:<prefix>``, ``user:<id>`` or ``ip:<addr>``.

        Returns:
            0 when allowed, otherwise seconds until the next request is allowed.
        """
        rate = self.limits.get(bucket)
        if rate is None:
            return 0.0
        interval = rate.period / rate.limit
        key = f"{bucket}|{identity}"
        with self._lock:
            now = time.monotonic()
            tat = max(self._tat.get(key, now), now)
            wait = tat + interval - rate.period - now
            if wait > 1e-9:
                return wait
            self._tat[key] = tat + interval
            if now - self._last_prune > _PRUNE_EVERY:
                self._tat = {k: v for k, v in self._tat.items() if v > now}
                self._last_prune = now
        return 0.0

    def check(self, bucket: str, identity: str) -> None:
        """Count one request and raise when over the limit.

        Raises:
            APIError: 429 ``rate_limited`` with ``Retry-After``.
        """
        wait = self.hit(bucket, identity)
        if wait <= 0:
            return
        RATE_LIMITED.labels(bucket=bucket).inc()
        retry_after = max(1, math.ceil(wait))
        rate = self.limits[bucket]
        assert rate is not None
        raise APIError(
            429,
            "rate_limited",
            f"Rate limit exceeded for '{bucket}' ({rate.limit} per {int(rate.period)}s)",
            {"bucket": bucket, "limit": rate.limit, "period_seconds": int(rate.period), "retry_after": retry_after},
            headers={"Retry-After": str(retry_after)},
        )

    def client_ip(self, request: Request) -> str:
        """Client address; ``X-Forwarded-For`` is used only when the peer is a trusted proxy.

        The rightmost hop that is not itself a trusted proxy wins, so clients cannot spoof it.
        """
        peer = request.client.host if request.client else "unknown"
        if not self.trusted_proxies or not self._trusted(peer):
            return peer
        hops = [h.strip() for h in ",".join(request.headers.getlist("x-forwarded-for")).split(",") if h.strip()]
        for hop in reversed(hops):
            if not self._trusted(hop):
                return _normalise(hop) or peer
        return (_normalise(hops[0]) or peer) if hops else peer

    def _trusted(self, address: str) -> bool:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            return False
        return any(ip in net for net in self.trusted_proxies)


def _normalise(address: str) -> str | None:
    try:
        return str(ipaddress.ip_address(address))
    except ValueError:
        return None


def install_rate_limiter(app: FastAPI, settings: Settings) -> RateLimiter:
    """Attach a limiter built from settings to ``app.state.rate_limiter``.

    Raises:
        ValueError: If ``LH_RATE_LIMITS`` is invalid (fail at startup).
    """
    limiter = RateLimiter(resolve_limits(settings.rate_limits), settings.trusted_proxies)
    app.state.rate_limiter = limiter
    return limiter


def _route_guard(route: object) -> AuthGuard | None:
    if not isinstance(route, APIRoute):
        return None
    for dep in route.dependant.dependencies:
        if isinstance(dep.call, AuthGuard):
            return dep.call
    return None


def classify(method: str, path: str, guard: AuthGuard | None) -> str:
    """Bucket of an authenticated ``/v1`` request.

    Args:
        method: HTTP method.
        path: Route path template, e.g. ``/v1/pools/{ns}/{name}/pull``.
        guard: The route's auth guard, if found.

    Returns:
        One of ``read``, ``write``, ``pull``, ``delete``, ``upload``, ``runner``.
    """
    if path.startswith("/v1/runner/"):
        return "runner"
    if path.startswith("/v1/uploads"):
        return "upload"
    if method == "POST" and path == PULL_PATH:
        return "pull"
    if guard is not None and "delete" in guard.scopes:
        return "delete"
    if method in SAFE_METHODS or (guard is not None and guard.mode == "public"):
        return "read"
    return "write"


def enforce_api_rate_limit(request: Request, session: Session = Depends(get_session)) -> None:
    """Router-level dependency for ``/v1``: per key, per session user, or per IP when anonymous.

    Raises:
        APIError: 429 ``rate_limited``; 401 from an invalid bearer key (counted per IP first).
    """
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    try:
        principal = resolve_principal(request, session)
    except APIError:
        limiter.check("anonymous", f"ip:{limiter.client_ip(request)}")
        raise
    if principal is None:
        limiter.check("anonymous", f"ip:{limiter.client_ip(request)}")
        return
    route = request.scope.get("route")
    path = getattr(route, "path_format", request.url.path)
    # scope["route"] can be the area route, whose path lacks the /v1 mount prefix
    if not path.startswith("/v1/"):
        path = "/v1" + path
    bucket = classify(request.method, path, _route_guard(route))
    identity = f"key:{principal.key_prefix}" if principal.api_key is not None else f"user:{principal.user.id}"
    limiter.check(bucket, identity)


def enforce_auth_rate_limit(request: Request) -> None:
    """Router-level dependency for ``/auth``: OAuth login and callback, per client IP.

    Raises:
        APIError: 429 ``rate_limited``.
    """
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None or request.url.path not in AUTH_LIMITED_PATHS:
        return
    limiter.check("auth", f"ip:{limiter.client_ip(request)}")
