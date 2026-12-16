"""Form parsing helpers: listing metadata, capability card, eval rows and pool member rows."""

import re
from typing import Any

from pydantic import ValidationError
from starlette.datastructures import FormData, UploadFile

from lorahouse.errors import APIError
from lorahouse.schemas.adapters import EvalIn
from lorahouse.web.page import pydantic_errors

EVAL_ROWS = 3
MEMBER_ROWS = 6
_ALIAS_BAD = re.compile(r"[^a-z0-9_]")


def text(form: FormData, key: str) -> str:
    """A stripped text field ('' when missing or a file)."""
    value = form.get(key)
    return value.strip() if isinstance(value, str) else ""


def opt(form: FormData, key: str) -> str | None:
    """A stripped text field, None when blank."""
    return text(form, key) or None


def lines(form: FormData, key: str) -> list[str]:
    """Non-blank lines of a textarea."""
    return [ln.strip() for ln in text(form, key).splitlines() if ln.strip()]


def csv(form: FormData, key: str) -> list[str]:
    """Comma-separated values of a text field."""
    return [t.strip() for t in text(form, key).split(",") if t.strip()]


def checked(form: FormData, key: str) -> bool:
    """Whether a checkbox is ticked."""
    return text(form, key) in ("1", "on", "true", "yes")


def values(form: FormData, key: str) -> list[str]:
    """All non-blank string values of a repeated field (checkboxes, multi-selects)."""
    return [v.strip() for v in form.getlist(key) if isinstance(v, str) and v.strip()]


def file_field(form: FormData, key: str) -> UploadFile | None:
    """An uploaded file, None when the input was left empty."""
    value = form.get(key)
    return value if isinstance(value, UploadFile) and value.filename else None


def metadata(form: FormData) -> dict[str, Any]:
    """Listing metadata plus card shared by register and upload (``AdapterMetadata``).

    Args:
        form: Submitted form.

    Returns:
        A dict ready for ``AdapterRegister``/``UploadComplete`` validation.
    """
    return {
        "namespace": opt(form, "namespace"),
        "name": text(form, "name"),
        "base_model": text(form, "base_model"),
        "task": text(form, "task"),
        "domains": values(form, "domains"),
        "tags": csv(form, "tags"),
        "languages": csv(form, "languages") or ["en"],
        "license": text(form, "license"),
        "upstream_author": opt(form, "upstream_author"),
        "paper_url": opt(form, "paper_url"),
        "training_datasets": csv(form, "training_datasets"),
        "training_method": opt(form, "training_method"),
        "description": text(form, "description"),
        "release_notes": opt(form, "release_notes"),
        "card": {
            "capability_summary": text(form, "capability_summary"),
            "use_when": lines(form, "use_when"),
            "avoid_when": lines(form, "avoid_when"),
            "example_inputs": lines(form, "example_inputs"),
            "output_format": text(form, "output_format"),
            "invocation_mode": text(form, "invocation_mode") or "chat",
            "prompt_template": opt(form, "prompt_template"),
            "system_prompt": opt(form, "system_prompt"),
        },
    }


def eval_rows(form: FormData, task: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse the optional self-reported eval rows (``e_dataset_0`` …).

    Args:
        form: Submitted form.
        task: Adapter task, copied into each eval.

    Returns:
        ``(evals, errors)``; evals are ``EvalIn`` dicts, the first one is primary.
    """
    out: list[dict[str, Any]] = []
    errors: list[str] = []
    for i in range(EVAL_ROWS):
        dataset, metric, value = text(form, f"e_dataset_{i}"), text(form, f"e_metric_{i}"), text(form, f"e_value_{i}")
        if not (dataset or metric or value):
            continue
        row = {
            "task": task or "other", "dataset": dataset, "dataset_split": opt(form, f"e_split_{i}"), "metric": metric,
            "value": value, "base_value": opt(form, f"e_base_{i}"),
            "higher_is_better": text(form, f"e_hib_{i}") != "lower", "is_primary": not out,
        }  # fmt: skip
        try:
            out.append(EvalIn.model_validate(row).model_dump(mode="json"))
        except ValidationError as exc:
            errors += [f"eval row {i + 1}: {e}" for e in pydantic_errors(exc)]
    return out, errors


def default_alias(ref: str) -> str:
    """Derive a controller alias (``^[a-z][a-z0-9_]{0,47}$``) from an adapter ref."""
    name = ref.split("/", 1)[-1].split("@", 1)[0].lower().replace("-", "_")
    alias = _ALIAS_BAD.sub("", name)[:48] or "adapter"
    return alias if alias[0].isalpha() else ("a_" + alias)[:48]


def member_rows(form: FormData) -> list[dict[str, Any]]:
    """Pool member rows (``m_ref_0``, ``m_alias_0``, ``m_prio_0`` …) as ``PoolMemberIn`` dicts."""
    out = []
    for i in range(MEMBER_ROWS):
        ref = text(form, f"m_ref_{i}")
        if not ref:
            continue
        prio = text(form, f"m_prio_{i}")
        out.append({"adapter": ref, "alias": text(form, f"m_alias_{i}") or default_alias(ref),
                    "preload_priority": int(prio) if prio.lstrip("-").isdigit() else None})  # fmt: skip
    return out


def form_error(exc: Exception) -> dict[str, Any]:
    """Describe a failed form submission for the error box.

    Args:
        exc: An ``APIError`` or a pydantic ``ValidationError``.

    Returns:
        ``code``, ``message``, ``items`` (one line per detail) and ``report``
        (validator findings from a 422 ``validation_failed``, shown as CI output).
    """
    if isinstance(exc, ValidationError):
        return {"code": "validation_failed", "message": "Some fields are invalid", "items": pydantic_errors(exc), "report": []}
    assert isinstance(exc, APIError)
    details = dict(exc.details or {})
    report = details.pop("report", None) or []
    items = details.pop("errors", None) or [f"{k}: {v}" for k, v in details.items()]
    return {"code": exc.code, "message": exc.message, "items": items, "report": report}
