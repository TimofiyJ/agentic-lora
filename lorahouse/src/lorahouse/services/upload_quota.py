"""Per-user daily upload byte cap (spec §12.5: 20 GiB/day, ``LH_UPLOAD_DAILY_BYTES``).

Usage is the sum of ``upload_sessions.files`` sizes (plus bytes of files they
replaced) recorded in the last 24 h. Bytes still streaming are tracked in
process memory so parallel PUTs of one user share the budget; this is exact for
the single ``api`` replica of the MVP and best-effort beyond it.
"""

import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy import text
from sqlalchemy.orm import Session

from lorahouse.config import Settings
from lorahouse.errors import APIError

QUOTA_WINDOW = timedelta(hours=24)
SESSION_LOOKBACK = timedelta(hours=48)

_USAGE_SQL = text(
    """
    SELECT bytes, at FROM (
        SELECT coalesce((f->>'size')::bigint, 0) + coalesce((f->>'replaced_bytes')::bigint, 0) AS bytes,
               coalesce((f->>'uploaded_at')::timestamptz, s.created_at) AS at
        FROM upload_sessions s CROSS JOIN LATERAL jsonb_array_elements(s.files) AS f
        WHERE s.user_id = :user_id AND s.created_at > :lookback
    ) entries
    WHERE at > :since
    ORDER BY at
    """
)

_inflight: dict[uuid.UUID, int] = {}
_inflight_lock = threading.Lock()


def _add_inflight(user_id: uuid.UUID, delta: int) -> int:
    with _inflight_lock:
        total = _inflight.get(user_id, 0) + delta
        if total > 0:
            _inflight[user_id] = total
        else:
            _inflight.pop(user_id, None)
        return max(total, 0)


@dataclass
class UploadBudget:
    """A user's remaining daily upload bytes for one PUT.

    Attributes:
        user_id: Uploading user.
        limit: Cap in bytes (0 = unlimited).
        used: Bytes recorded in the window when the PUT started.
        entries: ``(bytes, recorded_at)`` in the window, oldest first.
        streamed: Bytes of this PUT counted so far.
    """

    user_id: uuid.UUID
    limit: int
    used: int
    entries: list[tuple[int, datetime]] = field(default_factory=list)
    streamed: int = 0

    def precheck(self, content_length: int | None) -> None:
        """Reject before reading the body when ``Content-Length`` alone would exceed the cap.

        Raises:
            APIError: 429 ``upload_quota_exceeded``.
        """
        if self.limit and content_length is not None:
            with _inflight_lock:
                others = _inflight.get(self.user_id, 0)
            if self.used + others + content_length > self.limit:
                raise self._exceeded(self.used + others, content_length)

    def consume(self, nbytes: int) -> None:
        """Count streamed bytes, shared with the user's other in-flight PUTs.

        Raises:
            APIError: 429 ``upload_quota_exceeded``.
        """
        self.streamed += nbytes
        inflight = _add_inflight(self.user_id, nbytes)
        if self.limit and self.used + inflight > self.limit:
            raise self._exceeded(self.used + inflight - self.streamed, self.streamed)

    def release(self) -> None:
        """Drop this PUT's in-flight bytes (call in ``finally``; recorded files count via the DB)."""
        _add_inflight(self.user_id, -self.streamed)
        self.streamed = 0

    def _exceeded(self, used: int, requested: int) -> APIError:
        reset = self._reset_at(used, requested)
        retry_after = max(1, int((reset - datetime.now(UTC)).total_seconds())) if reset else int(QUOTA_WINDOW.total_seconds())
        return APIError(
            429,
            "upload_quota_exceeded",
            f"Daily upload limit of {self.limit} bytes reached",
            {
                "used": used,
                "limit": self.limit,
                "requested": requested,
                "reset": reset.isoformat().replace("+00:00", "Z") if reset else None,
            },
            headers={"Retry-After": str(retry_after)},
        )

    def _reset_at(self, used: int, requested: int) -> datetime | None:
        """Earliest time enough recorded bytes leave the window for ``requested`` to fit."""
        if requested > self.limit:
            return None
        excess = used + requested - self.limit
        for nbytes, at in self.entries:
            excess -= nbytes
            if excess <= 0:
                return at + QUOTA_WINDOW
        return None


def budget(session: Session, user_id: uuid.UUID, settings: Settings, now: datetime | None = None) -> UploadBudget:
    """Load a user's upload usage for the rolling 24 h window.

    Args:
        session: DB session.
        user_id: Uploading user.
        settings: Settings (``upload_daily_bytes``).
        now: Clock override.

    Returns:
        The budget to check and consume while streaming.
    """
    limit = settings.upload_daily_bytes
    if not limit:
        return UploadBudget(user_id=user_id, limit=0, used=0)
    now = now or datetime.now(UTC)
    rows = session.execute(
        _USAGE_SQL, {"user_id": user_id, "lookback": now - SESSION_LOOKBACK, "since": now - QUOTA_WINDOW}
    ).all()
    entries = [(int(r.bytes), r.at) for r in rows]
    return UploadBudget(user_id=user_id, limit=limit, used=sum(b for b, _ in entries), entries=entries)
