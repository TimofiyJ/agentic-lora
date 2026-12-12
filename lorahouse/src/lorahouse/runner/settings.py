"""Runner configuration from the environment (spec §13.3)."""

import uuid

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class RunnerSettings(BaseSettings):
    """Settings of ``python -m lorahouse.runner``.

    ``CONTROLLER_URL`` overrides the profile's ``controller_url`` sent with each job.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True, case_sensitive=False)

    lorahouse_url: str = Field(validation_alias=AliasChoices("LORAHOUSE_URL", "lorahouse_url"))
    lorahouse_api_key: SecretStr = Field(validation_alias=AliasChoices("LORAHOUSE_API_KEY", "lorahouse_api_key"))
    profile_id: uuid.UUID = Field(validation_alias=AliasChoices("RUNNER_PROFILE_ID", "profile_id"))
    controller_url: str | None = Field(None, validation_alias=AliasChoices("CONTROLLER_URL", "controller_url"))
    poll_wait: int = Field(30, ge=0, le=60, validation_alias=AliasChoices("RUNNER_POLL_WAIT", "poll_wait"))
    controller_timeout: float = Field(
        600.0, validation_alias=AliasChoices("RUNNER_CONTROLLER_TIMEOUT", "controller_timeout")
    )
    log_level: str = Field("INFO", validation_alias=AliasChoices("LH_LOG_LEVEL", "log_level"))
