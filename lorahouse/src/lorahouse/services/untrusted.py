"""Untrusted-data marking for user-authored card text (spec §8.3, §12.4).

REST responses carry ``"trust": "untrusted_user_content"`` on cards (see the
schemas). MCP (workstream D) adds the structured envelope and the nonce-fenced
text rendering built here.
"""

import secrets
from collections.abc import Iterable, Mapping
from typing import Any

UNTRUSTED_POLICY: dict[str, Any] = {"untrusted_fields": ["untrusted.*"], "policy": "data_only"}
_FORGEABLE = ("<adapter_card", "</adapter_card", "nonce=")


def new_nonce(nbytes: int = 6) -> str:
    """Return a random per-response nonce (URL-safe)."""
    return secrets.token_urlsafe(nbytes)


def escape_untrusted(text: str) -> str:
    """Neutralise delimiter look-alikes so card text cannot close or forge a fence.

    Args:
        text: Raw user-authored text.

    Returns:
        Text with ``<adapter_card``, ``</adapter_card`` and ``nonce=`` defused.
    """
    out = text
    for token in _FORGEABLE:
        out = out.replace(token, token.replace("<", "&lt;").replace("=", "&#61;"))
    return out


def wrap_untrusted(ref: str, fields: Mapping[str, str | Iterable[str] | None], nonce: str | None = None) -> str:
    """Render one adapter's card text inside nonce-fenced delimiters (spec §8.3 rule 2).

    Args:
        ref: Adapter reference, e.g. ``curated/qwen25-sql@1`` (system field, not escaped).
        fields: Label to text (lists are joined with ``"; "``); None values are skipped.
        nonce: Per-response nonce; a fresh one when omitted.

    Returns:
        The fenced block.
    """
    nonce = nonce or new_nonce()
    lines = [f'<adapter_card ref="{ref}" nonce="{nonce}" trust="untrusted">']
    for label, value in fields.items():
        if value is None:
            continue
        text = value if isinstance(value, str) else "; ".join(value)
        lines.append(f"{label}: {escape_untrusted(' '.join(text.splitlines()))}")
    lines.append(f'</adapter_card nonce="{nonce}">')
    return "\n".join(lines)


def envelope(system: Mapping[str, Any], untrusted: Mapping[str, Any]) -> dict[str, Any]:
    """Build the structured form: user-authored fields under ``untrusted`` (spec §8.3 rule 1).

    Args:
        system: System fields (ref, rank, base_model, compat, eval values, license).
        untrusted: User-authored fields.

    Returns:
        ``{**system, "untrusted": {...}, "trust": UNTRUSTED_POLICY}``.
    """
    return {**system, "untrusted": dict(untrusted), "trust": dict(UNTRUSTED_POLICY)}
