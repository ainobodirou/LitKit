import sys
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, StringConstraints, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

DEFAULT_LAYA_MIN_CONFIDENCE = 0.80


class InferenceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    litellm_base_url: NonEmptyString
    litellm_api_key: SecretStr = Field(min_length=1)
    litellm_orchestrator_model: NonEmptyString = "litkit_orcehstrator"
    litellm_specialist_model: NonEmptyString = "litkit_specialist"
    litellm_distiller_model: NonEmptyString = "litkit_distiller"
    litellm_reviewer_model: NonEmptyString = "litkit_reviewer_model"
    litellm_timeout: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    litellm_max_retries: int = Field(default=0, ge=0)


class HarnessCalendarSettings(BaseSettings):
    """Hosted Calendar credentials, independent of the full runtime's local MCP server."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    harness_google_client_file: Path | None = None
    harness_google_token_file: Path | None = None
    calendar_timezone: str = "Europe/Amsterdam"

    @field_validator("harness_google_client_file", "harness_google_token_file", mode="before")
    @classmethod
    def empty_path_is_unset(cls, value):
        return (value.strip() or None) if isinstance(value, str) else value

    @model_validator(mode="after")
    def check_calendar(self):
        if (self.harness_google_client_file is None) != (self.harness_google_token_file is None):
            raise ValueError("Set both HARNESS_GOOGLE_CLIENT_FILE and HARNESS_GOOGLE_TOKEN_FILE.")
        if self.harness_google_client_file is not None:
            if self.harness_google_client_file.resolve() == self.harness_google_token_file.resolve():
                raise ValueError("Use separate Google client and token files.")
            try:
                ZoneInfo(self.calendar_timezone)
            except (ZoneInfoNotFoundError, ValueError):
                raise ValueError("Set CALENDAR_TIMEZONE to an IANA time zone.") from None
        return self


class AssistantSettings(InferenceSettings):
    laya_timeout: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    laya_min_confidence: float = Field(default=DEFAULT_LAYA_MIN_CONFIDENCE, ge=0.0, le=1.0)

    assistant_temp: float = 1.0
    specialist_temp: float = 0.3
    workflow_max_attempts: int = Field(default=2, ge=1)
    context_soft_token_budget: int = Field(default=5_000, ge=1)

    telegram_bot_token: SecretStr = Field(min_length=1)
    telegram_owner_user_id: int | None = None
    telegram_drop_pending_updates: bool = True


class RoutingSettings(AssistantSettings, HarnessCalendarSettings):
    """Ephemeral harness, optionally using Google's remote Calendar server."""


class Settings(AssistantSettings):
    context_max_memories: int = Field(default=3, ge=0)
    embedding_model: str = "intfloat/multilingual-e5-small"
    db_path: str = ""

    google_oauth_credentials: Path
    google_calendar_mcp_token_path: Path
    calendar_mcp_executable: NonEmptyString = "npx.cmd" if sys.platform == "win32" else "npx"
    calendar_mcp_package_version: NonEmptyString = "2.6.3"

    @property
    def calendar_mcp_package(self) -> str:
        return f"@cocal/google-calendar-mcp@{self.calendar_mcp_package_version}"


def get_settings() -> Settings:
    return Settings()
