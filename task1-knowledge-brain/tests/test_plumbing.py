from __future__ import annotations

from pathlib import Path

import pytest

from app.plumbing.eval_runner import EvalCase, EvalResult, run_eval_suite
from app.plumbing.llm_logger import LLMCallLogger, LLMCallRecord, redact_pii
from app.plumbing.pricing import (
    PricingConfigError,
    UnknownModelPricingError,
    calculate_cost_inr,
    load_pricing,
)
from app.plumbing.prompt_registry import PromptRegistry, PromptRegistryError
from app.plumbing.spend_guard import SpendGuard, SpendLimitExceededError

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pricing_loader_and_inr_calculation() -> None:
    pricing = load_pricing(REPO_ROOT / "pricing.json")
    assert pricing.source_url.startswith("https://")
    # Haiku 5.5 standard rate: $0.10 / MTok input, $0.50 / MTok output
    haiku_cost = calculate_cost_inr(
        pricing,
        "claude-haiku-5-5",
        tokens_in=10_000,
        tokens_out=2_000,
        usd_inr=85.0,
    )
    expected = ((10_000 / 1_000_000) * 0.1 + (2_000 / 1_000_000) * 0.5) * 85.0
    assert haiku_cost == pytest.approx(expected, rel=1e-6)

    # Haiku 5.5 long-context tier (>100k input tokens): $0.50 input, $2.50 output
    haiku_long = calculate_cost_inr(
        pricing,
        "claude-haiku-5-5",
        tokens_in=150_000,
        tokens_out=1_000,
        usd_inr=85.0,
    )
    expected_long = ((150_000 / 1_000_000) * 0.5 + (1_000 / 1_000_000) * 2.5) * 85.0
    assert haiku_long == pytest.approx(expected_long, rel=1e-6)


def test_pricing_failure_paths(tmp_path: Path) -> None:
    with pytest.raises(PricingConfigError):
        load_pricing(tmp_path / "missing.json")

    pricing = load_pricing(REPO_ROOT / "pricing.json")
    with pytest.raises(UnknownModelPricingError):
        calculate_cost_inr(pricing, "nonexistent-model", 10, 10, 85.0)
    with pytest.raises(ValueError):
        calculate_cost_inr(pricing, "claude-haiku-5-5", -1, 10, 85.0)


async def test_llm_logger_pii_redaction_and_spend_guard(tmp_path: Path) -> None:
    db_path = tmp_path / "calls.sqlite"
    logger = LLMCallLogger(db_path)
    await logger.init_schema()

    cleaned = redact_pii(
        "Contact user@example.com or +1-555-234-5678 using sk-ant-secret123456789"
    )
    assert "user@example.com" not in cleaned
    assert "sk-ant-secret123456789" not in cleaned
    assert "555-234-5678" not in cleaned

    await logger.log_call(
        LLMCallRecord(
            run_id="run-1",
            task="task1",
            model="claude-haiku-5-5",
            prompt_version="foundation_smoke@v1",
            tokens_in=1000,
            tokens_out=500,
            latency_ms=120.0,
            cost_inr=3.5,
            notes="user@example.com",
        )
    )
    total = await logger.get_total_spend_inr(run_id="run-1")
    assert total == pytest.approx(3.5)

    guard = SpendGuard(logger=logger, max_spend_inr=5.0)
    remaining_before = await guard.assert_within_budget(projected_cost_inr=1.0, run_id="run-1")
    assert remaining_before == pytest.approx(3.5)
    with pytest.raises(SpendLimitExceededError):
        await guard.assert_within_budget(projected_cost_inr=2.0, run_id="run-1")


def test_prompt_registry_loads_and_rejects_missing() -> None:
    registry = PromptRegistry(REPO_ROOT / "prompts")
    prompt = registry.load_prompt("foundation_smoke", "v1")
    assert prompt.version == "v1"
    rendered = prompt.render({"input_text": "hello"})
    assert "hello" in rendered

    with pytest.raises(PromptRegistryError):
        registry.load_prompt("missing_prompt")
    with pytest.raises(PromptRegistryError):
        registry.load_prompt("foundation_smoke", "v99")


async def test_eval_runner_validates_schema_and_aborts_on_budget(tmp_path: Path) -> None:
    cases_path = Path(__file__).parent / "fixtures" / "eval_smoke.jsonl"
    out_path = tmp_path / "results.jsonl"
    schema_path = REPO_ROOT / "contracts" / "schemas" / "eval_result.schema.json"
    db_path = tmp_path / "eval_calls.sqlite"
    logger = LLMCallLogger(db_path)
    guard = SpendGuard(logger=logger, max_spend_inr=1.0)

    async def fixture_eval(case: EvalCase) -> EvalResult:
        return EvalResult(
            case_id=case.case_id,
            task="task1",
            model="claude-haiku-5-5",
            prompt_version="foundation_smoke@v1",
            passed=True,
            score=1.0,
            cost_inr=0.25,
            latency_ms=15.0,
            notes="fixture ok",
        )

    summary = await run_eval_suite(
        cases_path=cases_path,
        output_path=out_path,
        schema_path=schema_path,
        evaluator=fixture_eval,
        spend_guard=guard,
        run_id="eval-ok",
    )
    assert summary.total == 2
    assert summary.passed == 2
    assert out_path.exists()

    # Verify spend guard aborts run when cost exceeds MAX_SPEND_INR
    tight_guard = SpendGuard(logger=logger, max_spend_inr=0.30)
    with pytest.raises(SpendLimitExceededError):
        await run_eval_suite(
            cases_path=cases_path,
            output_path=tmp_path / "over_budget.jsonl",
            schema_path=schema_path,
            evaluator=fixture_eval,
            spend_guard=tight_guard,
            run_id="eval-over",
        )
