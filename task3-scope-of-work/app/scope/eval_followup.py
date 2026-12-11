"""Run a repeatable synthetic evaluation of Meeting 2 classification suggestions."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import aiosqlite

from app.config import Settings
from app.scope.changes import suggest
from app.scope.schemas import ExtractorOutput, MergedRequirement, ScopeRunRecord
from app.scope.service import ScopeService

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "evals" / "task3" / "results"
KINDS = ("unchanged", "modified", "new", "removed", "out of scope", "conflicting")


def _cases(baseline: list[str]) -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    for index, quote in enumerate(baseline):
        cases.append(
            {"id": f"unchanged-{index + 1}", "expected": "unchanged", "text": f"Client: {quote}"}
        )
        cases.append(
            {
                "id": f"modified-{index + 1}",
                "expected": "modified",
                "text": f"Client: {quote} with an approval check",
            }
        )
        cases.append(
            {
                "id": f"removed-{index + 1}",
                "expected": "removed",
                "text": f"Client: Please remove {quote}",
            }
        )
        cases.append(
            {
                "id": f"extra-{index + 1}",
                "expected": "out of scope",
                "text": f"Client: Extra request outside scope: add a separate module {index + 1}",
            }
        )
        cases.append(
            {
                "id": f"conflict-{index + 1}",
                "expected": "conflicting",
                "text": f"Client: There is a conflict about requirement {index + 1}",
            }
        )
    cases.extend(
        [
            {
                "id": "new-1",
                "expected": "new",
                "text": "Client: Create a forecasting dashboard for managers",
            },
            {"id": "new-2", "expected": "new", "text": "Client: Add a warehouse stock alert panel"},
            {
                "id": "new-3",
                "expected": "new",
                "text": "Client: Build an appointment reminder timeline",
            },
            {"id": "new-4", "expected": "new", "text": "Client: Provide regional usage analytics"},
            {
                "id": "new-5",
                "expected": "new",
                "text": "Client: Create a team onboarding checklist",
            },
        ]
    )
    return cases


async def _run() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = [
        "The account owner can configure a billing reminder schedule.",
        "The workspace shows a usage summary for each billing period.",
        "Managers can export an audit report as a spreadsheet.",
        "Members can set their preferred notification channel.",
        "The system records a timestamp for each approval.",
    ]
    requirements = [
        MergedRequirement(
            req_id=f"REQ-{index + 1:03d}",
            title=quote,
            client_words=quote,
            evidence_quote=quote,
            speaker="Meeting 1",
            vagueness=0.0,
        )
        for index, quote in enumerate(baseline)
    ]
    now = datetime.now(tz=UTC).isoformat(timespec="seconds")
    base = ScopeRunRecord(
        run_id="synthetic-eval-baseline",
        project_name="Synthetic Eval",
        source_filename="meeting1.txt",
        transcript_format="txt",
        provenance="synthetic",
        raw_transcript="Synthetic Meeting 1 baseline.",
        lifecycle_status="completed",
        approval_status="approved",
        current_stage="complete",
        hourly_rate_usd=150.0,
        ai_assisted_factor=0.65,
        risk_buffer_pct=0.15,
        usd_inr=85.0,
        created_at=now,
        updated_at=now,
        extractor=ExtractorOutput(requirements=requirements),
    )
    with tempfile.TemporaryDirectory(prefix="task3-followup-eval-") as temp:
        settings = Settings(data_dir=Path(temp), use_fixture_llm=True, max_spend_inr=500.0)
        service = ScopeService(settings)
        await service.startup()
        results: list[dict[str, object]] = []
        for case in _cases(baseline):
            started = time.perf_counter()
            run_id = f"synthetic-eval-{case['id']}"
            case_base = base.model_copy(update={"run_id": run_id})
            plan = await suggest(service, case_base, str(case["text"]))
            elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
            actual = plan.decisions[0].kind if plan.decisions else "missing"
            results.append(
                {
                    **case,
                    "run_id": run_id,
                    "actual": actual,
                    "passed": actual == case["expected"],
                    "elapsed_ms": elapsed_ms,
                }
            )
        async with aiosqlite.connect(settings.llm_log_db_path) as db:
            cursor = await db.execute(
                "SELECT run_id, tokens_in, tokens_out, cost_inr FROM llm_calls "
                "WHERE run_id LIKE 'synthetic-eval-%' ORDER BY rowid"
            )
            usage = list(await cursor.fetchall())
        for index, result in enumerate(results):
            row = usage[index] if index < len(usage) else ("", 0, 0, 0.0)
            result["tokens_in"] = int(row[1])
            result["tokens_out"] = int(row[2])
            result["cost_inr"] = float(row[3])
        await service.shutdown()
    jsonl = OUT / "followup_classification_v2.jsonl"
    jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8"
    )
    failures = [r for r in results if not cast(bool, r["passed"])]
    initial_summary_path = OUT / "followup_classification_initial_summary.json"
    initial_summary = (
        json.loads(initial_summary_path.read_text(encoding="utf-8"))
        if initial_summary_path.exists()
        else None
    )
    expected_counts = {
        kind: sum(result["expected"] == kind for result in results) for kind in KINDS
    }
    summary = {
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "mode": "synthetic inputs with simulated FixtureScopeClient",
        "cases": len(results),
        "unique_expected_counts": expected_counts,
        "passed": len(results) - len(failures),
        "accuracy": round((len(results) - len(failures)) / len(results), 4),
        "cost_inr": round(sum(cast(float, r["cost_inr"]) for r in results), 6),
        "elapsed_ms": round(sum(cast(float, r["elapsed_ms"]) for r in results), 3),
        "failures": failures,
        "worst_failure": failures[0] if failures else None,
        "preserved_initial_run": (
            {
                "cases": initial_summary.get("cases"),
                "passed": initial_summary.get("passed"),
                "accuracy": initial_summary.get("accuracy"),
                "worst_failure": initial_summary.get("worst_failure"),
                "result_path": "evals/task3/results/followup_classification_initial.jsonl",
            }
            if initial_summary is not None
            else None
        ),
        "result_path": str(jsonl.relative_to(ROOT)),
    }
    (OUT / "followup_classification_v2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    worst = summary["worst_failure"]
    failure_lines = [
        f"Current class counts: `{json.dumps(expected_counts, sort_keys=True)}`.",
        (
            f"Current worst failure: `{json.dumps(worst, ensure_ascii=False)}`."
            if worst
            else "The current run has no failing case."
        ),
    ]
    if initial_summary is not None:
        initial_worst = initial_summary.get("worst_failure")
        failure_lines.extend(
            [
                "",
                f"Preserved initial run: {initial_summary['passed']}/{initial_summary['cases']} "
                f"passed ({initial_summary['accuracy']:.4f}); its worst failure was "
                f"`{json.dumps(initial_worst, ensure_ascii=False)}`.",
                "Cause: the synthetic utterance began with `Extra request outside scope:` "
                "instead of a recognized `Client:` speaker label. Intake parsed the leading "
                "phrase as the speaker and left `add a separate module` as the utterance, so "
                "the out-of-scope cue was lost. The rerun standardized speaker labels; it did "
                "not change the six classification rules.",
            ]
        )
    (ROOT / "evals" / "task3" / "failure_analysis.md").write_text(
        "# Task 3 follow-up failure analysis\n\n"
        f"The {summary['cases']}-case rerun passed {summary['passed']} cases "
        f"(accuracy {summary['accuracy']}). Inputs were labelled synthetic and "
        "outputs came from FixtureScopeClient. The initial run is retained in "
        "followup_classification_initial.jsonl.\n\n" + "\n".join(failure_lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_run()))
