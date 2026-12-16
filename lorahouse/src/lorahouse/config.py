"""Application settings loaded from environment variables (spec §13.3)."""

import base64
import binascii
import ipaddress
import json
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

API_KEY_DEFAULT_TTL_DAYS = 90
API_KEY_MAX_TTL_DAYS = 365
SESSION_MAX_AGE_SECONDS = 7 * 24 * 3600
EVAL_WEIGHT_CAP = 0.3


def _split_csv(value: Any) -> Any:
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


class Settings(BaseSettings):
    """All LoRA House settings.

    Field names are Pythonic; each one reads the env var named in spec §13.3.
    """

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", populate_by_name=True, case_sensitive=False
    )

    database_url: str = Field(
        "postgresql+psycopg://lh:lh@localhost:5432/lorahouse",
        validation_alias=AliasChoices("DATABASE_URL", "database_url"),
    )
    base_url: str = Field("http://localhost:8080", validation_alias=AliasChoices("LH_BASE_URL", "base_url"))
    hf_oauth_client_id: str | None = Field(None, validation_alias=AliasChoices("HF_OAUTH_CLIENT_ID", "hf_oauth_client_id"))
    hf_oauth_client_secret: SecretStr | None = Field(
        None, validation_alias=AliasChoices("HF_OAUTH_CLIENT_SECRET", "hf_oauth_client_secret")
    )
    hf_endpoint: str = Field("https://huggingface.co", validation_alias=AliasChoices("LH_HF_ENDPOINT", "hf_endpoint"))

    session_secret: SecretStr = Field(validation_alias=AliasChoices("LH_SESSION_SECRET", "session_secret"))
    key_pepper: SecretStr = Field(validation_alias=AliasChoices("LH_KEY_PEPPER", "key_pepper"))
    token_enc_key: SecretStr = Field(validation_alias=AliasChoices("LH_TOKEN_ENC_KEY", "token_enc_key"))
    token_enc_key_id: int = Field(1, ge=1, le=32767, validation_alias=AliasChoices("LH_TOKEN_ENC_KEY_ID", "token_enc_key_id"))
    token_enc_previous_keys: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        validation_alias=AliasChoices("LH_TOKEN_ENC_PREVIOUS_KEYS", "token_enc_previous_keys"),
        description="Retired keys for decryption only, as 'id:base64key' comma-separated.",
    )

    base_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"],
        validation_alias=AliasChoices("LH_BASE_MODELS", "base_models"),
    )
    base_model_aliases: str | None = Field(
        None, validation_alias=AliasChoices("LH_BASE_MODEL_ALIASES", "base_model_aliases")
    )
    max_rank: int = Field(256, validation_alias=AliasChoices("LH_MAX_RANK", "max_rank"))
    max_adapter_bytes: int = Field(2 * 1024**3, validation_alias=AliasChoices("LH_MAX_ADAPTER_BYTES", "max_adapter_bytes"))
    upload_dir: str = Field("/data/uploads", validation_alias=AliasChoices("LH_UPLOAD_DIR", "upload_dir"))

    embed_model: str = Field("BAAI/bge-small-en-v1.5", validation_alias=AliasChoices("LH_EMBED_MODEL", "embed_model"))
    embed_device: str = Field("cpu", validation_alias=AliasChoices("LH_EMBED_DEVICE", "embed_device"))
    embed_backend: Literal["fastembed", "fake"] = Field(
        "fastembed",
        validation_alias=AliasChoices("LH_EMBED_BACKEND", "embed_backend"),
        description="'fastembed' (ONNX bge-small, extra 'embed') or 'fake' (deterministic hashing, tests).",
    )
    rank_w_sim: float = Field(0.65, validation_alias=AliasChoices("LH_RANK_W_SIM", "rank_w_sim"))
    rank_w_lex: float = Field(0.15, validation_alias=AliasChoices("LH_RANK_W_LEX", "rank_w_lex"))
    rank_w_eval: float = Field(0.20, validation_alias=AliasChoices("LH_RANK_W_EVAL", "rank_w_eval"))
    eval_default: float = Field(0.3, validation_alias=AliasChoices("LH_EVAL_DEFAULT", "eval_default"))
    min_similarity: float = Field(0.45, validation_alias=AliasChoices("LH_MIN_SIMILARITY", "min_similarity"))

    pull_job_ttl: int = Field(600, validation_alias=AliasChoices("LH_PULL_JOB_TTL", "pull_job_ttl"))
    max_concurrent_pulls: int = Field(2, ge=1, validation_alias=AliasChoices("LH_MAX_CONCURRENT_PULLS", "max_concurrent_pulls"))
    runner_offline_after: int = Field(60, validation_alias=AliasChoices("LH_RUNNER_OFFLINE_AFTER", "runner_offline_after"))
    rate_limits: Annotated[dict[str, str] | None, NoDecode] = Field(
        None,
        validation_alias=AliasChoices("LH_RATE_LIMITS", "rate_limits"),
        description='JSON override of spec §12.5 buckets, e.g. {"read": "240/minute", "pull": "unlimited"}.',
    )
    trusted_proxies: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        validation_alias=AliasChoices("LH_TRUSTED_PROXIES", "trusted_proxies"),
        description="Comma-separated CIDRs whose X-Forwarded-For is honoured for the client IP.",
    )
    upload_daily_bytes: int = Field(
        20 * 1024**3,
        ge=0,
        validation_alias=AliasChoices("LH_UPLOAD_DAILY_BYTES", "upload_daily_bytes"),
        description="Per-user upload bytes in a rolling 24 h; 0 disables the cap.",
    )

    db_pool_size: int = Field(
        40,
        ge=1,
        validation_alias=AliasChoices("LH_DB_POOL_SIZE", "db_pool_size"),
        description="API connection pool size; keep it at least the 40-thread request threadpool.",
    )

    log_level: str = Field("INFO", validation_alias=AliasChoices("LH_LOG_LEVEL", "log_level"))
    otel_endpoint: str | None = Field(None, validation_alias=AliasChoices("LH_OTEL_ENDPOINT", "otel_endpoint"))

    lorahouse_url: str | None = Field(None, validation_alias=AliasChoices("LORAHOUSE_URL", "lorahouse_url"))
    lorahouse_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("LORAHOUSE_API_KEY", "lorahouse_api_key")
    )
    runner_profile_id: str | None = Field(None, validation_alias=AliasChoices("RUNNER_PROFILE_ID", "runner_profile_id"))

    dev_login: bool = Field(False, validation_alias=AliasChoices("LH_DEV_LOGIN", "dev_login"))

    @field_validator("base_models", "token_enc_previous_keys", mode="before")
    @classmethod
    def _csv(cls, value: Any) -> Any:
        return _split_csv(value)

    @field_validator("trusted_proxies", mode="before")
    @classmethod
    def _proxies(cls, value: Any) -> Any:
        return _split_csv(value)

    @field_validator("trusted_proxies")
    @classmethod
    def _cidrs(cls, value: list[str]) -> list[str]:
        return [str(ipaddress.ip_network(item, strict=False)) for item in value]

    @field_validator("rate_limits", mode="before")
    @classmethod
    def _rate_limits_json(cls, value: Any) -> Any:
        if isinstance(value, str):
            if not value.strip():
                return None
            value = json.loads(value)
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items()}
        return value

    @field_validator("session_secret", "key_pepper")
    @classmethod
    def _min_secret_length(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value().encode()) < 32:
            raise ValueError("must be at least 32 bytes")
        return value

    @field_validator("token_enc_key")
    @classmethod
    def _aes_key(cls, value: SecretStr) -> SecretStr:
        _decode_aes_key(value.get_secret_value())
        return value

    @model_validator(mode="after")
    def _cap_eval_weight(self) -> "Settings":
        self.rank_w_eval = min(self.rank_w_eval, EVAL_WEIGHT_CAP)
        return self

    @property
    def session_cookie_secure(self) -> bool:
        """Whether the session cookie gets the Secure flag (true behind https)."""
        return self.base_url.startswith("https://")

    @property
    def hf_oauth_enabled(self) -> bool:
        """Whether HF OAuth credentials are configured."""
        return bool(self.hf_oauth_client_id and self.hf_oauth_client_secret)

    def token_keyring(self) -> dict[int, bytes]:
        """Return every AES key by key id, the current one included.

        Returns:
            Mapping of key id to 32-byte key.

        Raises:
            ValueError: If a previous key entry is malformed.
        """
        ring = {self.token_enc_key_id: _decode_aes_key(self.token_enc_key.get_secret_value())}
        for entry in self.token_enc_previous_keys:
            key_id, _, b64 = entry.partition(":")
            if not b64:
                raise ValueError("LH_TOKEN_ENC_PREVIOUS_KEYS entries must be 'id:base64key'")
            ring.setdefault(int(key_id), _decode_aes_key(b64))
        return ring


def _decode_aes_key(b64: str) -> bytes:
    try:
        key = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("token encryption key must be base64") from exc
    if len(key) != 32:
        raise ValueError("token encryption key must decode to 32 bytes")
    return key


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, read once from the environment.

    Returns:
        The cached Settings instance.
    """
    return Settings()  # type: ignore[call-arg]
