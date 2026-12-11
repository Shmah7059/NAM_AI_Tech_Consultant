"""Run all 6 synthetic transcripts against local Task 1 HTTP service and save results."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.plumbing.eval_runner import EvalResult
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard
from app.scope.llm_client import FixtureScopeClient
from app.scope.orchestrator import ScopeOrchestrator
from app.scope.store import ScopeStore
from app.scope.task1_client import Task1Client

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNTH_DIR = Path(__file__).resolve().parents[2] / "transcripts" / "synthetic"


async def run_synthetic_suite(
    *,
    task1_base_url: str,
    task1_api_key: str,
    out_dir: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Execute all 6 synthetic transcripts, interrupt/resume check, and approval gate proof."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        data_dir=work_dir / "data",
        pricing_path=REPO_ROOT / "pricing.json",
        prompts_dir=REPO_ROOT / "prompts",
        schemas_dir=REPO_ROOT / "contracts" / "schemas",
        task1_base_url=task1_base_url,
        task1_api_key=task1_api_key,
        task1_timeout_s=15.0,
        task1_max_attempts=3,
        use_fixture_llm=True,
        max_spend_inr=500.0,
        usd_inr=85.0,
    )
    store = ScopeStore(settings.scope_db_path)
    logger = LLMCallLogger(settings.llm_log_db_path)
    await logger.init_schema()
    await store.init_schema()
    pricing = load_pricing(settings.pricing_path)
    registry = PromptRegistry(settings.prompts_dir)
    guard = SpendGuard(logger=logger, max_spend_inr=settings.max_spend_inr)
    llm_client = FixtureScopeClient(
        settings=settings,
        logger=logger,
        spend_guard=guard,
        registry=registry,
        pricing=pricing,
    )
    task1_client = Task1Client(
        base_url=settings.task1_base_url,
        api_key=settings.task1_api_key,
        timeout_s=settings.task1_timeout_s,
        max_attempts=settings.task1_max_attempts,
    )

    healthy = await task1_client.health()
    if not healthy:
        await task1_client.aclose()
        raise RuntimeError(f"Task 1 HTTP server at {task1_base_url} failed /v1/health check.")

    orch = ScopeOrchestrator(
        settings=settings,
        store=store,
        task1_client=task1_client,
        llm_client=llm_client,
    )

    manifest = json.loads((SYNTH_DIR / "manifest.json").read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    eval_rows: list[EvalResult] = []
    total_cost_inr = 0.0

    try:
        for entry in manifest["transcripts"]:
            raw_text = (SYNTH_DIR / entry["filename"]).read_text(encoding="utf-8")
            rec = await orch.start_run(
                project_name=f"[SYNTHETIC] {entry['id']}",
                source_filename=entry["filename"],
                raw_transcript=raw_text,
                provenance="synthetic",
            )
            assert rec.intake is not None
            assert rec.extractor is not None
            assert rec.interrogator is not None
            assert rec.solutions is not None
            assert rec.estimate is not None
            assert rec.proposal is not None
            assert rec.review is not None

            req_blob = " ".join(
                f"{r.title} {r.client_words} {r.evidence_quote}".lower()
                for r in rec.extractor.requirements
            )
            expected_markers: list[str] = list(
                entry.get("expected_markers")
                or (
                    entry.get("beginning_markers", [])
                    + entry.get("middle_markers", [])
                    + entry.get("end_markers", [])
                )
            )
            recovered = [m for m in expected_markers if m.lower() in req_blob]
            missed = [m for m in expected_markers if m.lower() not in req_blob]

            cited_articles = sorted(
                {c.article_id for sol in rec.solutions.assessments for c in sol.citations}
            )
            native_items = [
                sol for sol in rec.solutions.assessments if sol.delivery_mode == "native_setting"
            ]
            native_all_cited = all(bool(sol.citations) for sol in native_items)
            expected_native: list[str] = list(entry.get("expected_native_articles", []))
            native_matched = [art for art in expected_native if art in cited_articles]

            total_cost_inr += rec.cost_inr
            passed = (
                rec.lifecycle_status == "completed"
                and not missed
                and native_all_cited
                and rec.review.injection_clean
                and rec.review.math_verified
                and len(native_matched) >= max(1, len(expected_native) // 2)
            )

            row = {
                "id": entry["id"],
                "scenario": entry["scenario"],
                "format": rec.transcript_format,
                "word_count": rec.intake.total_words,
                "chunks": len(rec.intake.chunks),
                "requirements_count": len(rec.extractor.requirements),
                "questions_count": len(rec.interrogator.questions),
                "contradictions_count": len(rec.extractor.contradictions),
                "expected_markers": expected_markers,
                "markers_recovered": recovered,
                "markers_missed": missed,
                "native_settings_found": len(native_items),
                "native_all_cited": native_all_cited,
                "cited_articles": cited_articles,
                "expected_native_articles": expected_native,
                "expected_native_hits": native_matched,
                "total_hours_likely": rec.estimate.totals.total_hours_likely,
                "total_price_likely_usd": rec.estimate.totals.total_price_likely_usd,
                "cost_inr": rec.cost_inr,
                "latency_ms": rec.latency_ms,
                "passed": passed,
            }
            results.append(row)
            eval_rows.append(
                EvalResult(
                    case_id=entry["id"],
                    task="task3",
                    model="routed_fixture(haiku/sonnet/opus)",
                    prompt_version="scope_pipeline@v1",
                    passed=passed,
                    score=round(len(recovered) / max(1, len(expected_markers)), 4),
                    cost_inr=rec.cost_inr,
                    latency_ms=rec.latency_ms,
                    notes=(
                        f"words={rec.intake.total_words}, reqs={len(rec.extractor.requirements)}, "
                        f"native_hits={len(native_matched)}/{len(expected_native)}, "
                        f"missed={len(missed)}"
                    ),
                )
            )

        # Demonstrate interrupted checkpoint -> resume without duplicating earlier stages
        short_raw = (SYNTH_DIR / "SYNTHETIC_01_short.txt").read_text(encoding="utf-8")
        interrupted = await orch.start_run(
            run_id="demo-resume-run",
            project_name="Demo Resume Check",
            source_filename="SYNTHETIC_01_short.txt",
            raw_transcript=short_raw,
            provenance="synthetic",
            simulate_interrupt_after="solution_checker",
        )
        resumed = await orch.resume_run("demo-resume-run")
        resume_proof = {
            "interrupted_status": interrupted.lifecycle_status,
            "interrupted_completed_stages": interrupted.completed_stages,
            "resumed_status": resumed.lifecycle_status,
            "resumed_completed_stages": resumed.completed_stages,
        }

        # Demonstrate server-enforced approval gate via FastAPI app
        app = create_app(settings=settings, task1_client=task1_client)
        with TestClient(app) as client:
            blocked = client.get("/api/runs/demo-resume-run/export").status_code
            client.post(
                "/api/runs/demo-resume-run/status",
                json={"target_status": "in_review", "actor": "consultant"},
            )
            blocked_in_review = client.get("/api/runs/demo-resume-run/export").status_code
            client.post(
                "/api/runs/demo-resume-run/status",
                json={"target_status": "approved", "actor": "senior-lead"},
            )
            allowed = client.get("/api/runs/demo-resume-run/export").status_code
            approval_proof = {
                "draft_export_status": blocked,
                "in_review_export_status": blocked_in_review,
                "approved_export_status": allowed,
            }
    finally:
        await task1_client.aclose()

    summary: dict[str, Any] = {
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "mode": "fixture_llm_plus_live_task1_http",
        "task1_base_url": task1_base_url,
        "max_spend_inr": settings.max_spend_inr,
        "total_simulated_cost_inr": round(total_cost_inr, 6),
        "within_spend_cap": total_cost_inr <= settings.max_spend_inr,
        "runs": results,
        "resume_proof": resume_proof,
        "approval_gate_proof": approval_proof,
    }

    (out_dir / "synthetic_run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "synthetic_eval_results.jsonl").write_text(
        "\n".join(row.model_dump_json() for row in eval_rows) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# Task 3 Synthetic Run Summary (Fixture LLM + Live Task 1 HTTP)",
        "",
        f"- **Generated:** {summary['generated_at']}",
        f"- **Task 1 Endpoint:** `{task1_base_url}`",
        (
            f"- **Total Simulated Cost:** INR {total_cost_inr:.4f} / "
            f"Cap INR {settings.max_spend_inr:.2f}"
        ),
        "",
        (
            "| Case | Scenario | Words | Reqs | Recovered | Native Cited | "
            "Hours (Likely) | Cost (INR) | Time (ms) | Pass |"
        ),
        "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        rec_ratio = f"{len(r['markers_recovered'])}/{len(r['expected_markers'])}"
        nat_ratio = f"{len(r['expected_native_hits'])}/{len(r['expected_native_articles'])}"
        md_lines.append(
            f"| {r['id']} | {r['scenario']} | {r['word_count']} | {r['requirements_count']} | "
            f"{rec_ratio} | {nat_ratio} | {r['total_hours_likely']} | "
            f"{r['cost_inr']:.4f} | {r['latency_ms']:.1f} | {r['passed']} |"
        )
    md_lines.extend(
        [
            "",
            "## Checkpoints & Approval Proof",
            f"- **Interrupt & Resume:** {json.dumps(resume_proof)}",
            f"- **Server Approval Gate HTTP Codes:** {json.dumps(approval_proof)}",
            "",
        ]
    )
    (out_dir / "synthetic_run_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Task 3 synthetic benchmark against Task 1 HTTP."
    )
    parser.add_argument("--task1-url", default="http://127.0.0.1:8001")
    parser.add_argument("--task1-key", default="dev-task1-api-key")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "evals" / "task3" / "results"))
    parser.add_argument("--work-dir", default=str(REPO_ROOT / "data" / "task3_synthetic_eval"))
    args = parser.parse_args()
    summary = asyncio.run(
        run_synthetic_suite(
            task1_base_url=args.task1_url,
            task1_api_key=args.task1_key,
            out_dir=Path(args.out_dir),
            work_dir=Path(args.work_dir),
        )
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
