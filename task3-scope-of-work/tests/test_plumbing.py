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


def test_pricing_loader_and_opus_calculation() -> None:
    pricing = load_pricing(REPO_ROOT / "pricing.json")
    assert pricing.source_url.startswith("https://")
    opus_cost = calculate_cost_inr(
        pricing,
        "claude-opus-5-5",
        tokens_in=2_000,
        tokens_out=500,
        usd_inr=85.0,
    )
    expected = ((2_000 / 1_000_000) * 4.0 + (500 / 1_000_000) * 20.0) * 85.0
    assert opus_cost == pytest.approx(expected, rel=1e-6)


def test_pricing_rejects_missing_or_unknown(tmp_path: Path) -> None:
    with pytest.raises(PricingConfigError):
        load_pricing(tmp_path / "missing.json")
    pricing = load_pricing(REPO_ROOT / "pricing.json")
    with pytest.raises(UnknownModelPricingError):
        calculate_cost_inr(pricing, "unknown-model", 10, 10, 85.0)


async def test_llm_logger_and_spend_guard(tmp_path: Path) -> None:
    db_path = tmp_path / "t3_calls.sqlite"
    logger = LLMCallLogger(db_path)
    await logger.init_schema()

    assert "secret" not in redact_pii("key sk-ant-secret123456 email bob@example.com")

    await logger.log_call(
        LLMCallRecord(
            run_id="t3-run-1",
            task="task3",
            model="claude-opus-5-5",
            prompt_version="foundation_smoke@v1",
            tokens_in=500,
            tokens_out=250,
            latency_ms=88.0,
            cost_inr=2.5,
            notes="client bob@example.com",
        )
    )
    assert await logger.get_total_spend_inr(run_id="t3-run-1") == pytest.approx(2.5)

    guard = SpendGuard(logger=logger, max_spend_inr=3.0)
    with pytest.raises(SpendLimitExceededError):
        await guard.assert_within_budget(projected_cost_inr=1.0, run_id="t3-run-1")


def test_prompt_registry_loads_and_fails_cleanly() -> None:
    registry = PromptRegistry(REPO_ROOT / "prompts")
    prompt = registry.load_prompt("foundation_smoke", "v1")
    assert prompt.output_schema == "FoundationSmokeResult"
    with pytest.raises(PromptRegistryError):
        registry.load_prompt("does_not_exist")


async def test_eval_runner_validates_schema_and_enforces_budget(tmp_path: Path) -> None:
    cases_path = Path(__file__).parent / "fixtures" / "eval_smoke.jsonl"
    out_path = tmp_path / "t3_results.jsonl"
    schema_path = REPO_ROOT / "contracts" / "schemas" / "eval_result.schema.json"
    logger = LLMCallLogger(tmp_path / "t3_eval.sqlite")
    guard = SpendGuard(logger=logger, max_spend_inr=1.0)

    async def fixture_eval(case: EvalCase) -> EvalResult:
        return EvalResult(
            case_id=case.case_id,
            task="task3",
            model="claude-opus-5-5",
            prompt_version="foundation_smoke@v1",
            passed=True,
            score=1.0,
            cost_inr=0.25,
            latency_ms=20.0,
            notes="fixture ok",
        )

    summary = await run_eval_suite(
        cases_path=cases_path,
        output_path=out_path,
        schema_path=schema_path,
        evaluator=fixture_eval,
        spend_guard=guard,
        run_id="t3-eval-1",
    )
    assert summary.total == 2
    assert summary.passed == 2
