from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import jsonschema
from pydantic import BaseModel, Field

from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.spend_guard import SpendGuard


class EvalCase(BaseModel):
    """Single JSONL evaluation input case."""

    case_id: str = Field(min_length=1)
    input: dict[str, Any]
    expected: dict[str, Any] = Field(default_factory=dict)


class EvalResult(BaseModel):
    """Canonical evaluation record matching contracts/schemas/eval_result.schema.json."""

    case_id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    cost_inr: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)
    notes: str = ""


class EvalSummary(BaseModel):
    """Aggregate summary returned after running an evaluation suite."""

    total: int
    passed: int
    avg_score: float
    total_cost_inr: float
    output_path: str


def load_eval_cases(cases_path: Path) -> list[EvalCase]:
    """Read and validate JSONL evaluation cases from disk."""
    if not cases_path.exists():
        raise FileNotFoundError(f"Eval cases file not found: {cases_path}")
    cases: list[EvalCase] = []
    for line_no, raw_line in enumerate(
        cases_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            cases.append(EvalCase.model_validate(payload))
        except Exception as exc:
            raise ValueError(f"Invalid eval case on line {line_no} of {cases_path}: {exc}") from exc
    return cases


def load_eval_result_validator(schema_path: Path) -> jsonschema.Draft202012Validator:
    """Load the frozen EvalResult JSON Schema validator."""
    if not schema_path.exists():
        raise FileNotFoundError(f"EvalResult JSON schema not found: {schema_path}")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


async def run_eval_suite(
    *,
    cases_path: Path,
    output_path: Path,
    schema_path: Path,
    evaluator: Callable[[EvalCase], Awaitable[EvalResult]],
    spend_guard: SpendGuard | None = None,
    run_id: str | None = None,
) -> EvalSummary:
    """Execute an eval suite, enforce spend limits, and validate outputs against EvalResult."""
    cases = load_eval_cases(cases_path)
    validator = load_eval_result_validator(schema_path)
    results: list[EvalResult] = []
    cumulative_cost = 0.0

    for case in cases:
        if spend_guard is not None:
            await spend_guard.assert_within_budget(projected_cost_inr=0.0, run_id=run_id)
        result = await evaluator(case)
        validator.validate(result.model_dump())
        cumulative_cost += result.cost_inr
        if spend_guard is not None:
            await spend_guard.assert_within_budget(
                projected_cost_inr=cumulative_cost, run_id=run_id
            )
        results.append(result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r.model_dump()) for r in results]
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    passed_count = sum(1 for r in results if r.passed)
    avg_score = round(sum(r.score for r in results) / len(results), 4) if results else 0.0
    return EvalSummary(
        total=len(results),
        passed=passed_count,
        avg_score=avg_score,
        total_cost_inr=round(cumulative_cost, 6),
        output_path=str(output_path),
    )


async def build_default_spend_guard(db_path: Path, max_spend_inr: float) -> SpendGuard:
    """Helper constructing a SpendGuard backed by LLMCallLogger."""
    logger = LLMCallLogger(db_path)
    await logger.init_schema()
    return SpendGuard(logger=logger, max_spend_inr=max_spend_inr)
