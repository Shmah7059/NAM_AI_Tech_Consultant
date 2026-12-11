from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_repo_root() -> Path:
    """Resolve repository root locally or /app inside Docker."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pricing.json").exists() or (candidate / "contracts").exists():
        return candidate
    return Path.cwd()


class Settings(BaseSettings):
    """Startup-validated configuration for Task 3 (Meeting-to-Scope)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    service_name: str = "task3-scope-of-work"
    service_version: str = "0.1.0"
    task3_port: int = Field(default=8003, ge=1, le=65535)

    anthropic_api_key: str = ""
    model_fast: str = "claude-haiku-5-5"
    model_balanced: str = "claude-sonnet-5-5"
    model_strong: str = "claude-opus-5-5"

    task1_base_url: str = "http://localhost:8001"
    task1_api_key: str = "dev-task1-api-key"
    task1_timeout_s: float = Field(default=15.0, gt=0.0)
    task1_max_attempts: int = Field(default=3, ge=1, le=5)

    use_fixture_llm: bool = False
    anthropic_timeout_s: float = Field(default=45.0, gt=0.0)
    anthropic_max_attempts: int = Field(default=3, ge=1, le=5)

    default_hourly_rate_usd: float = Field(default=150.0, gt=0.0)
    ai_assisted_factor: float = Field(default=0.65, gt=0.1, le=1.0)
    default_risk_buffer_pct: float = Field(default=0.15, ge=0.0, le=0.5)
    chunk_target_words: int = Field(default=900, ge=100, le=5000)
    chunk_overlap_turns: int = Field(default=2, ge=0, le=10)
    max_revision_loops: int = Field(default=2, ge=0, le=3)

    usd_inr: float = Field(default=85.0, gt=0.0)
    max_spend_inr: float = Field(default=500.0, gt=0.0)

    data_dir: Path = Field(default_factory=lambda: _default_repo_root() / "data")
    pricing_path: Path = Field(default_factory=lambda: _default_repo_root() / "pricing.json")
    prompts_dir: Path = Field(default_factory=lambda: _default_repo_root() / "prompts")
    schemas_dir: Path = Field(
        default_factory=lambda: _default_repo_root() / "contracts" / "schemas"
    )

    @field_validator("task1_api_key")
    @classmethod
    def validate_task1_api_key(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("TASK1_API_KEY must not be empty")
        return cleaned

    @field_validator("task1_base_url")
    @classmethod
    def validate_task1_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("TASK1_BASE_URL must start with http:// or https://")
        return cleaned

    @property
    def llm_log_db_path(self) -> Path:
        return self.data_dir / "llm_calls.sqlite"

    @property
    def scope_db_path(self) -> Path:
        return self.data_dir / "task3_scope.sqlite"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached startup-validated settings."""
    env_file = os.environ.get("ENV_FILE")
    if env_file:

        class _EnvSettings(Settings):
            model_config = SettingsConfigDict(
                env_file=env_file,
                env_file_encoding="utf-8",
                extra="ignore",
            )

        return _EnvSettings()
    return Settings()
