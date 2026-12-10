from __future__ import annotations

import asyncio
import json
import math
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.answer.expert import ExpertTaskStore
from app.answer.pipeline import AnswerPipeline, AskPipelineResult, FixtureAnswerClient
from app.answer.router import AnswerRoutingMode
from app.config import get_settings
from app.memory.embeddings import FastEmbedProvider
from app.memory.index import MemoryIndex, MemoryIndexer
from app.memory.vision import VisionCaptioner
from app.plumbing.eval_runner import EvalResult, load_eval_result_validator
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard


class AnswerEvalCase(BaseModel):
    """Single 25-case answer & abstention evaluation row."""

    case_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_kind: Literal["answerable", "unanswerable", "trick"]
    expected_article_ids: list[str] = Field(default_factory=list)
    expected_terms: list[str] = Field(default_factory=list)
    notes: str = ""


class AnswerSetupMetrics(BaseModel):
    """Aggregate benchmark metrics comparing fast, balanced, and routed setups."""

    setup_id: str
    routing_mode: AnswerRoutingMode
    total_cases: int
    answerable_cases: int
    abstain_expected_cases: int
    avg_quality_score: float
    grounded_claim_rate: float
    answerable_hit_rate: float
    idk_precision: float
    idk_recall: float
    cost_per_answer_inr: float
    total_cost_inr: float
    p50_latency_ms: float
    p95_latency_ms: float
    routed_fast_count: int
    routed_balanced_count: int


def load_answer_eval_cases(path: Path) -> list[AnswerEvalCase]:
    cases: list[AnswerEvalCase] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            cases.append(AnswerEvalCase.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(
                f"Invalid answer eval case on line {line_no} of {path}: {exc}"
            ) from exc
    return cases


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return round(float(ordered[idx]), 2)


def score_answer_case(
    *,
    case: AnswerEvalCase,
    result: AskPipelineResult,
) -> tuple[bool, float, bool, str]:
    """Score one answer deterministically on article citations, key terms, and abstention.

    Returns (passed, quality_score, grounded_valid, note).
    """
    abstained = result.status == "unknown"
    grounded_valid = result.dropped_claims_count == 0 and (
        bool(result.citations) if not abstained else True
    )

    if case.expected_kind in ("unanswerable", "trick"):
        passed = abstained or (result.status == "partial" and result.expert_task_id is not None)
        score = 1.0 if abstained else (0.6 if result.status == "partial" else 0.0)
        return (
            passed,
            score,
            grounded_valid,
            f"expected={case.expected_kind} status={result.status} model={result.model_used}",
        )

    cited_articles = {c.article_id for c in result.citations}
    expected_art_hit = bool(set(case.expected_article_ids) & cited_articles)
    lowered_ans = result.answer_markdown.lower()
    term_hits = sum(1 for t in case.expected_terms if t.lower() in lowered_ans)
    term_ratio = term_hits / max(1, len(case.expected_terms))

    if abstained:
        return (
            False,
            0.0,
            grounded_valid,
            f"false_abstention status=unknown model={result.model_used}",
        )

    quality = round(
        (0.5 if expected_art_hit else 0.0) + (0.5 * term_ratio),
        4,
    )
    passed = expected_art_hit and result.dropped_claims_count == 0 and term_ratio >= 0.5
    return (
        passed,
        quality,
        grounded_valid,
        f"art_hit={expected_art_hit} terms={term_hits}/{len(case.expected_terms)} "
        f"status={result.status} model={result.model_used}",
    )


async def run_answer_routing_comparison(
    *,
    cases: list[AnswerEvalCase],
    kb_db_path: Path,
    llm_db_path: Path,
    results_jsonl_path: Path,
    schemas_dir: Path,
) -> list[AnswerSetupMetrics]:
    """Compare fast_only, balanced_only, and routed setups across all cases on fixture KB."""
    settings = get_settings()
    pricing = load_pricing(settings.pricing_path)
    registry = PromptRegistry(settings.prompts_dir)
    validator = load_eval_result_validator(schemas_dir / "eval_result.schema.json")

    embedder = FastEmbedProvider(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=settings.fastembed_cache_dir,
    )
    index = MemoryIndex(kb_db_path)
    expert_store = ExpertTaskStore(kb_db_path)
    logger = LLMCallLogger(llm_db_path)
    spend_guard = SpendGuard(logger=logger, max_spend_inr=settings.max_spend_inr)

    pipeline = AnswerPipeline(
        kb_db_path=kb_db_path,
        memory_index=index,
        embedder=embedder,
        expert_store=expert_store,
        answer_client=FixtureAnswerClient(),
        pricing=pricing,
        usd_inr=settings.usd_inr,
        llm_logger=logger,
        spend_guard=spend_guard,
        prompt_registry=registry,
        model_fast=settings.model_fast,
        model_balanced=settings.model_balanced,
        retrieval_mode="hybrid",
        confidence_threshold=settings.answer_confidence_threshold,
        partial_threshold=settings.answer_partial_threshold,
    )

    setups: list[tuple[str, AnswerRoutingMode]] = [
        ("fast_only", "fast"),
        ("balanced_only", "balanced"),
        ("routed", "routed"),
    ]

    metrics_list: list[AnswerSetupMetrics] = []
    eval_rows: list[EvalResult] = []

    for setup_id, mode in setups:
        scores: list[float] = []
        latencies: list[float] = []
        costs: list[float] = []
        grounded_count = 0
        answerable_hits = 0
        answerable_total = 0
        tp_idk = 0
        fp_idk = 0
        fn_idk = 0
        fast_cnt = 0
        balanced_cnt = 0

        for case in cases:
            res = await pipeline.ask(
                question=case.question,
                routing_mode=mode,
                run_id=f"eval-{setup_id}-{case.case_id}",
                create_expert_task_on_low_confidence=False,
            )
            passed, q_score, g_valid, note = score_answer_case(case=case, result=res)
            scores.append(q_score)
            latencies.append(res.latency_ms)
            costs.append(res.cost_inr)
            if g_valid:
                grounded_count += 1
            if res.model_used == settings.model_fast:
                fast_cnt += 1
            else:
                balanced_cnt += 1

            is_abstain = res.status == "unknown"
            expects_abstain = case.expected_kind in ("unanswerable", "trick")
            if expects_abstain:
                if is_abstain:
                    tp_idk += 1
                else:
                    fn_idk += 1
            else:
                answerable_total += 1
                if passed:
                    answerable_hits += 1
                if is_abstain:
                    fp_idk += 1

            row = EvalResult(
                case_id=f"{setup_id}__{case.case_id}",
                task="task1_answer_routing",
                model=res.model_used,
                prompt_version=res.prompt_version,
                passed=passed,
                score=q_score,
                cost_inr=res.cost_inr,
                latency_ms=res.latency_ms,
                notes=note,
            )
            validator.validate(row.model_dump())
            eval_rows.append(row)

        idk_precision = round(tp_idk / (tp_idk + fp_idk), 4) if (tp_idk + fp_idk) else 0.0
        idk_recall = round(tp_idk / (tp_idk + fn_idk), 4) if (tp_idk + fn_idk) else 0.0
        total_cost = round(sum(costs), 6)
        abstain_total = sum(1 for c in cases if c.expected_kind in ("unanswerable", "trick"))

        metrics_list.append(
            AnswerSetupMetrics(
                setup_id=setup_id,
                routing_mode=mode,
                total_cases=len(cases),
                answerable_cases=answerable_total,
                abstain_expected_cases=abstain_total,
                avg_quality_score=round(sum(scores) / len(cases), 4),
                grounded_claim_rate=round(grounded_count / len(cases), 4),
                answerable_hit_rate=round(answerable_hits / max(1, answerable_total), 4),
                idk_precision=idk_precision,
                idk_recall=idk_recall,
                cost_per_answer_inr=round(total_cost / len(cases), 6),
                total_cost_inr=total_cost,
                p50_latency_ms=_percentile(latencies, 0.50),
                p95_latency_ms=_percentile(latencies, 0.95),
                routed_fast_count=fast_cnt,
                routed_balanced_count=balanced_cnt,
            )
        )

    results_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    results_jsonl_path.write_text(
        "\n".join(json.dumps(r.model_dump()) for r in eval_rows) + "\n",
        encoding="utf-8",
    )
    return metrics_list


def format_answer_comparison_table(metrics: list[AnswerSetupMetrics]) -> str:
    header = (
        f"{'Setup':<15} | {'Quality':>7} | {'AnsHit':>7} | {'IDK-P':>6} | "
        f"{'IDK-R':>6} | {'INR/Ans':>9} | {'p50 ms':>7} | {'p95 ms':>7} | {'Fast/Bal':>8}"
    )
    lines = [header, "-" * len(header)]
    for m in metrics:
        lines.append(
            f"{m.setup_id:<15} | {m.avg_quality_score:>7.3f} | {m.answerable_hit_rate:>7.3f} | "
            f"{m.idk_precision:>6.3f} | {m.idk_recall:>6.3f} | {m.cost_per_answer_inr:>9.5f} | "
            f"{m.p50_latency_ms:>7.1f} | {m.p95_latency_ms:>7.1f} | "
            f"{m.routed_fast_count:>3}/{m.routed_balanced_count:<4}"
        )
    return "\n".join(lines)


def save_answer_routing_decision(
    *,
    output_path: Path,
    metrics: list[AnswerSetupMetrics],
    retrieval_default: str,
    fixture_retrieval_winner: str,
) -> dict[str, Any]:
    settings = get_settings()
    routed = next((m for m in metrics if m.setup_id == "routed"), metrics[0])
    payload: dict[str, Any] = {
        "decision_id": "task1_answer_routing_v0",
        "created_at": datetime.now(tz=UTC).isoformat(),
        "is_simulated": True,
        "provenance": {
            "dataset_type": "isolated_fixture_pack",
            "fixture_module": "tests.fixtures.kb_sample.pack",
            "eval_cases_path": "evals/task1/answer_cases_v0.jsonl",
            "total_cases": routed.total_cases,
            "answerable_cases": routed.answerable_cases,
            "unanswerable_or_trick_cases": routed.abstain_expected_cases,
            "answer_backend": "FixtureAnswerClient (offline deterministic context synthesis)",
            "pricing_source": "pricing.json",
            "usd_inr": settings.usd_inr,
        },
        "retrieval_policy": {
            "application_default": retrieval_default,
            "fixture_benchmark_winner": fixture_retrieval_winner,
            "status": "live retrieval comparison pending full crawl",
        },
        "selected_config": {
            "answer_mode": "routed",
            "model_fast": settings.model_fast,
            "model_balanced": settings.model_balanced,
            "confidence_threshold": settings.answer_confidence_threshold,
            "partial_threshold": settings.answer_partial_threshold,
        },
        "pending_live_checks": [
            "Run live Anthropic Haiku/Sonnet comparison once ANTHROPIC_API_KEY is set in .env",
            "Recalibrate confidence_threshold & partial_threshold on real 20+ crawled articles",
        ],
        "comparison": [m.model_dump() for m in metrics],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


async def _run_cli_eval() -> int:
    from tests.fixtures.kb_sample.pack import populate_fixture_crawl_db

    settings = get_settings()
    repo_root = next(
        (p for p in Path(__file__).resolve().parents if (p / "evals").is_dir()),
        Path(__file__).resolve().parents[3],
    )
    cases_path = repo_root / "evals" / "task1" / "answer_cases_v0.jsonl"
    decision_path = repo_root / "evals" / "decisions" / "answer_routing.json"
    results_path = repo_root / "evals" / "task1" / "results" / "answer_routing_v0.jsonl"

    cases = load_answer_eval_cases(cases_path)
    pricing = load_pricing(settings.pricing_path)
    registry = PromptRegistry(settings.prompts_dir)

    with tempfile.TemporaryDirectory(prefix="kb_eval_ans_") as tmp:
        tmp_dir = Path(tmp)
        kb_db_path = tmp_dir / "fixture_kb.sqlite"
        images_dir = tmp_dir / "images"
        llm_db_path = tmp_dir / "fixture_llm.sqlite"

        _, vision_client = await populate_fixture_crawl_db(
            db_path=kb_db_path, images_dir=images_dir
        )
        llm_logger = LLMCallLogger(llm_db_path)
        spend_guard = SpendGuard(logger=llm_logger, max_spend_inr=settings.max_spend_inr)
        captioner = VisionCaptioner(
            kb_db_path=kb_db_path,
            client=vision_client,
            pricing=pricing,
            usd_inr=settings.usd_inr,
            llm_logger=llm_logger,
            spend_guard=spend_guard,
            prompt_registry=registry,
            model=settings.model_fast,
        )
        embedder = FastEmbedProvider(
            model_name="BAAI/bge-small-en-v1.5",
            cache_dir=settings.fastembed_cache_dir,
        )
        indexer = MemoryIndexer(db_path=kb_db_path, embedder=embedder, captioner=captioner)
        await indexer.index_all(run_id="eval-ans-index", include_captions=True)

        metrics = await run_answer_routing_comparison(
            cases=cases,
            kb_db_path=kb_db_path,
            llm_db_path=llm_db_path,
            results_jsonl_path=results_path,
            schemas_dir=settings.schemas_dir,
        )
        save_answer_routing_decision(
            output_path=decision_path,
            metrics=metrics,
            retrieval_default=settings.retrieval_default_mode,
            fixture_retrieval_winner="dense_all-MiniLM-L6-v2_with_captions",
        )
        print(
            "SIMULATED BENCHMARK (FixtureAnswerClient + 14-article fixture KB; "
            "live Claude run pending):"
        )
        print(format_answer_comparison_table(metrics))
        print(f"\nSaved decision to {decision_path}")
        print(f"Saved 75 EvalResult rows to {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_run_cli_eval()))
