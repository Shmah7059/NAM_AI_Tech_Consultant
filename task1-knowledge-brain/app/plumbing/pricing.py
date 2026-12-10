from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class PricingConfigError(ValueError):
    """Raised when pricing.json is missing, malformed, or lacks provenance."""


class UnknownModelPricingError(KeyError):
    """Raised when cost calculation is requested for an unlisted model."""


class ModelPricing(BaseModel):
    """Per-million-token USD rates for one Claude model."""

    display_name: str
    input_usd_per_mtok: float = Field(ge=0.0)
    output_usd_per_mtok: float = Field(ge=0.0)
    cache_write_5m_usd_per_mtok: float = Field(default=0.0, ge=0.0)
    cache_write_1h_usd_per_mtok: float = Field(default=0.0, ge=0.0)
    cache_read_usd_per_mtok: float = Field(default=0.0, ge=0.0)
    long_context_threshold_tokens: int | None = Field(default=None, gt=0)
    long_context_input_usd_per_mtok: float | None = Field(default=None, ge=0.0)
    long_context_output_usd_per_mtok: float | None = Field(default=None, ge=0.0)


class PricingTable(BaseModel):
    """Official Anthropic pricing table with source URL and retrieval date."""

    schema_version: str
    source_url: str
    models_overview_url: str | None = None
    retrieved_at: str
    currency: str
    unit: str
    models: dict[str, ModelPricing]

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("source_url must be an HTTPS official pricing URL")
        return value

    @field_validator("retrieved_at")
    @classmethod
    def validate_retrieved_at(cls, value: str) -> str:
        date.fromisoformat(value)
        return value

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str) -> str:
        if value.upper() != "USD":
            raise ValueError("pricing.json currency must be USD")
        return value.upper()


def load_pricing(path: Path) -> PricingTable:
    """Load and strictly validate pricing.json from disk."""
    if not path.exists():
        raise PricingConfigError(f"Pricing file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return PricingTable.model_validate(raw)
    except Exception as exc:
        raise PricingConfigError(f"Invalid pricing.json at {path}: {exc}") from exc


def calculate_cost_inr(
    pricing: PricingTable,
    model: str,
    tokens_in: int,
    tokens_out: int,
    usd_inr: float,
    *,
    cache_read_tokens: int = 0,
    cache_write_5m_tokens: int = 0,
) -> float:
    """Compute exact INR cost from token counts using official per-MTok USD rates."""
    if tokens_in < 0 or tokens_out < 0 or cache_read_tokens < 0 or cache_write_5m_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if usd_inr <= 0:
        raise ValueError("USD_INR exchange rate must be positive")
    if model not in pricing.models:
        raise UnknownModelPricingError(f"Model '{model}' not found in pricing.json")

    rates = pricing.models[model]
    in_rate = rates.input_usd_per_mtok
    out_rate = rates.output_usd_per_mtok

    # Switch to long-context tier when prompt tokens exceed the official threshold.
    if (
        rates.long_context_threshold_tokens is not None
        and tokens_in > rates.long_context_threshold_tokens
        and rates.long_context_input_usd_per_mtok is not None
        and rates.long_context_output_usd_per_mtok is not None
    ):
        in_rate = rates.long_context_input_usd_per_mtok
        out_rate = rates.long_context_output_usd_per_mtok

    usd_cost = (
        (tokens_in / 1_000_000.0) * in_rate
        + (tokens_out / 1_000_000.0) * out_rate
        + (cache_read_tokens / 1_000_000.0) * rates.cache_read_usd_per_mtok
        + (cache_write_5m_tokens / 1_000_000.0) * rates.cache_write_5m_usd_per_mtok
    )
    return round(usd_cost * usd_inr, 6)
