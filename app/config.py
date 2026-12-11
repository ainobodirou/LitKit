import sys
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ModelAliases = Annotated[tuple[NonEmptyString, ...], Field(min_length=1)]

DEFAULT_LAYA_MIN_CONFIDENCE = 0.80


class InferenceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    litellm_base_url: NonEmptyString
    litellm_api_key: SecretStr = Field(min_length=1)
    litellm_orchestrator_models: ModelAliases = ("litkit_orcehstrator", "litkit_orcehstrator_fb")
    litellm_specialist_models: ModelAliases = ("litkit_specialist", "litkit_specialsit_fb")
    litellm_distiller_models: ModelAliases = ("litkit_distiller", "litkit_distiller_fb")
    litellm_timeout: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    litellm_max_retries: int = Field(default=0, ge=0)


class Settings(InferenceSettings):
    laya_base_url: str = "http://127.0.0.1:8000"
    laya_timeout: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    laya_min_confidence: float = Field(default=DEFAULT_LAYA_MIN_CONFIDENCE, ge=0.0, le=1.0)

    assistant_temp: float = 1.0
    specialist_temp: float = 0.3
    workflow_max_attempts: int = Field(default=2, ge=1)
    context_soft_token_budget: int = Field(default=5_000, ge=1)
    context_max_memories: int = Field(default=3, ge=0)
    embedding_model: str = "intfloat/multilingual-e5-small"
    db_path: str = ""

    telegram_bot_token: SecretStr
    telegram_owner_user_id: int | None = None
    telegram_drop_pending_updates: bool = True

    google_oauth_credentials: Path
    google_calendar_mcp_token_path: Path
    calendar_mcp_executable: NonEmptyString = "npx.cmd" if sys.platform == "win32" else "npx"
    calendar_mcp_package_version: NonEmptyString = "2.6.3"

    @property
    def calendar_mcp_package(self) -> str:
        return f"@cocal/google-calendar-mcp@{self.calendar_mcp_package_version}"


def get_settings() -> Settings:
    return Settings()
