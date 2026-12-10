from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_repo_root() -> Path:
    """Resolve repository root locally or /app inside Docker."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pricing.json").exists() or (candidate / "contracts").exists():
        return candidate
    return Path.cwd()


class Settings(BaseSettings):
    """Startup-validated configuration for Task 1 (Knowledge Brain)."""

    model_config = SettingsConfigDict(
        env_file=(str(_default_repo_root() / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    service_name: str = "task1-knowledge-brain"
    service_version: str = "0.1.0"
    task1_port: int = Field(default=8001, ge=1, le=65535)

    anthropic_api_key: str = ""
    model_fast: str = "claude-haiku-5-5"
    model_balanced: str = "claude-sonnet-5-5"
    model_strong: str = "claude-opus-5-5"

    task1_base_url: str = "http://localhost:8001"
    task1_api_key: str = "dev-task1-api-key"

    usd_inr: float = Field(default=85.0, gt=0.0)
    max_spend_inr: float = Field(default=500.0, gt=0.0)
    crawl_contact_email: str = "you@example.com"
    crawl_sitemap_url: str = "https://support.brilliantdirectories.com/support/sitemap.xml"
    crawl_min_delay_s: float = Field(default=1.5, ge=0.0)
    crawl_max_delay_s: float = Field(default=3.0, ge=0.0)
    crawl_concurrency: int = Field(default=2, ge=1, le=2)
    crawl_batch_size: int = Field(default=40, ge=1)
    crawl_batch_pause_s: float = Field(default=5.0, ge=0.0)
    crawl_max_attempts: int = Field(default=4, ge=1)
    crawl_timeout_s: float = Field(default=20.0, gt=0.0)
    crawl_kill_switch_file: str = "crawl.stop"

    enable_daily_sync: bool = False
    daily_sync_interval_s: float = Field(default=86400.0, gt=0.0)
    sync_shrink_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    sync_revalidate_threshold: int = Field(default=100, ge=0)
    sync_min_baseline_articles: int = Field(default=21, ge=1)

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_default_mode: Literal["hybrid", "dense", "keyword"] = "hybrid"
    enable_rerank: bool = False
    vision_concurrency: int = Field(default=4, ge=1, le=4)
    vision_max_attempts: int = Field(default=4, ge=1)
    vision_timeout_s: float = Field(default=30.0, gt=0.0)
    fastembed_cache_dir: Path | None = None

    answer_mode: Literal["routed", "fast", "balanced"] = "routed"
    use_fixture_llm: bool = False
    answer_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    answer_partial_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    answer_top_k: int = Field(default=6, ge=1, le=20)
    answer_timeout_s: float = Field(default=30.0, gt=0.0)
    answer_max_attempts: int = Field(default=3, ge=1)
    api_rate_limit_per_min: int = Field(default=60, ge=1, le=100000)

    data_dir: Path = Field(default_factory=lambda: _default_repo_root() / "data")
    pricing_path: Path = Field(default_factory=lambda: _default_repo_root() / "pricing.json")
    prompts_dir: Path = Field(default_factory=lambda: _default_repo_root() / "prompts")
    schemas_dir: Path = Field(
        default_factory=lambda: _default_repo_root() / "contracts" / "schemas"
    )
    openapi_path: Path = Field(
        default_factory=lambda: _default_repo_root() / "contracts" / "task1.openapi.yaml"
    )

    @field_validator("task1_api_key")
    @classmethod
    def validate_api_key_non_empty(cls, value: str) -> str:
        # Reject blank API keys at startup so protected routes never run wide open.
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("TASK1_API_KEY must not be empty")
        return cleaned

    @field_validator("crawl_contact_email")
    @classmethod
    def validate_contact_email(cls, value: str) -> str:
        cleaned = value.strip()
        if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
            raise ValueError("CRAWL_CONTACT_EMAIL must be a valid email address")
        return cleaned

    @property
    def llm_log_db_path(self) -> Path:
        return self.data_dir / "llm_calls.sqlite"

    @property
    def kb_db_path(self) -> Path:
        return self.data_dir / "kb.sqlite"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def kill_switch_path(self) -> Path:
        return self.data_dir / self.crawl_kill_switch_file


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
