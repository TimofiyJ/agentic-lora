"""Helper for writing append-only audit_log rows (spec §12.3)."""

import ipaddress
import uuid
from typing import TYPE_CHECKING, Any

from fastapi import Request
from sqlalchemy.orm import Session

from lorahouse.logging import get_request_id, redact
from lorahouse.models import AuditLog
from lorahouse.models.enums import ActorType, AuditOutcome

if TYPE_CHECKING:
    from lorahouse.auth.principal import Principal


def record(
    session: Session,
    action: str,
    *,
    principal: "Principal | None" = None,
    actor_type: ActorType | None = None,
    actor_user_id: uuid.UUID | None = None,
    target_type: str | None = None,
    target_id: str | uuid.UUID | None = None,
    outcome: AuditOutcome = AuditOutcome.ok,
    request: Request | None = None,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    """Add one audit row to the session and flush it.

    The row commits with the caller's transaction. Secrets in ``details`` are
    redacted with the same rules as the log processor.

    Args:
        session: Open session.
        action: Dotted action name, e.g. ``api_key.create``.
        principal: Acting principal; fills actor type, user and key.
        actor_type: Overrides the actor type (``system`` when nothing is given).
        actor_user_id: Acting user when there is no principal (e.g. login).
        target_type: Kind of target, e.g. ``adapter``.
        target_id: Target identifier.
        outcome: ``ok``, ``denied`` or ``error``.
        request: Current request, for ip, user agent and request id.
        details: Extra JSON details.

    Returns:
        The flushed AuditLog row.
    """
    row = AuditLog(
        actor_type=actor_type or (principal.actor_type if principal else ActorType.system),
        actor_user_id=principal.user.id if principal else actor_user_id,
        actor_api_key_id=principal.api_key.id if principal and principal.api_key else None,
        action=action,
        target_type=target_type,
        target_id=str(target_id) if target_id is not None else None,
        outcome=outcome,
        request_id=get_request_id(),
        ip=_client_ip(request),
        user_agent=request.headers.get("user-agent") if request else None,
        details=redact(details or {}),
    )
    session.add(row)
    session.flush()
    return row


def _client_ip(request: Request | None) -> str | None:
    if request is None or request.client is None:
        return None
    try:
        return str(ipaddress.ip_address(request.client.host))
    except ValueError:
        return None
