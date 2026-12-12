import re
from datetime import datetime

from pydantic import BaseModel, Field, field_validator, model_validator

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class AdapterMeta(BaseModel):
    """Adapter metadata stored in the registry.

    An adapter's weights come from ``path`` (local directory or HF repo ID,
    passed verbatim to vLLM) or, when ``path`` is empty, from a pinned
    Hugging Face source (``hf_repo`` + ``revision`` + ``subfolder``) that the
    controller downloads into ``ADAPTERS_DIR`` on first load. For such a
    source, an optional ``sha256`` pins the expected digest of
    ``adapter_model.safetensors``; it is ignored for local ``path`` entries.
    """

    path: str = ""
    hf_repo: str | None = None
    revision: str | None = None
    subfolder: str | None = None
    sha256: str | None = None
    description: str
    rank: int = Field(ge=0)
    base_model: str
    tags: list[str] = []
    passthrough: bool = False
    system_prompt: str = ""
    prompt_template: str = ""

    @field_validator("hf_repo")
    @classmethod
    def _check_hf_repo(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if ".." in value or not _HF_REPO_RE.match(value):
            raise ValueError(f"invalid hf_repo '{value}', expected 'owner/name'")
        return value

    @field_validator("revision")
    @classmethod
    def _check_revision(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if ".." in value or value.startswith("/") or "\\" in value:
            raise ValueError(f"invalid revision '{value}'")
        return value

    @field_validator("subfolder")
    @classmethod
    def _check_subfolder(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip("/")
        if not value:
            return None
        if "\\" in value or any(part in ("", ".", "..") for part in value.split("/")):
            raise ValueError(f"invalid subfolder '{value}', must be a relative path without '..'")
        return value

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        value = value.strip().lower()
        if not _SHA256_RE.match(value):
            raise ValueError("sha256 must be 64 hex characters")
        return value

    @field_validator("prompt_template")
    @classmethod
    def _check_prompt_template(cls, value: str) -> str:
        if value and "{prompt}" not in value:
            raise ValueError("prompt_template must contain the '{prompt}' placeholder")
        return value

    @model_validator(mode="after")
    def _check_source(self) -> "AdapterMeta":
        if not self.path and not self.hf_repo and not self.passthrough:
            raise ValueError("adapter needs a non-empty 'path' or an 'hf_repo' source")
        return self


class LoadedAdapter(BaseModel):
    """Runtime state of a loaded adapter."""

    name: str
    meta: AdapterMeta
    loaded_at: datetime
    last_used: datetime
    use_count: int = 0


class LoadAdapterRequest(BaseModel):
    """Optional body for ``POST /adapters/{name}/load``.

    ``lora_name`` is accepted for backward compatibility and ignored; the URL
    path names the adapter.
    """

    lora_name: str | None = None
    load_inplace: bool = False


class UnloadAdapterRequest(BaseModel):
    lora_name: str


class InferRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    stop: list[str] = []
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.0)
    raw_completion: bool = Field(
        default=False,
        description=(
            "If True, send `prompt` verbatim to vLLM's /v1/completions with no "
            "chat template — for raw text-continuation tasks (e.g. code fill-in) "
            "where the adapter expects to continue the prompt, not reply to it. "
            "If False (default), wrap `prompt` as a user message through "
            "/v1/chat/completions — required for every adapter here, since the "
            "base model is Instruct-tuned and free-runs into unrelated, often "
            "repetitive text when a raw instruction is fed through the raw "
            "completion endpoint."
        ),
    )
    raw: bool = Field(
        default=False,
        description=(
            "If True, ignore the adapter's `prompt_template` and serve the "
            "request exactly as when no template is set."
        ),
    )


class AdapterStatus(BaseModel):
    """Public-facing adapter info returned by list/get endpoints."""

    name: str
    description: str
    rank: int
    base_model: str
    tags: list[str]
    loaded: bool
    last_used: datetime | None = None
    use_count: int = 0
