"""Unit and pipeline tests for Task 3 Meeting-to-Scope (intake through reviewer)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import aiosqlite
import httpx
import pytest

from app.agents.estimator import recompute_estimate_totals
from app.agents.intake import run_intake
from app.agents.reviewer import run_reviewer
from app.agents.solution_checker import run_solution_checker
from app.config import Settings
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard, SpendLimitExceededError
from app.scope.llm_client import FixtureScopeClient
from app.scope.orchestrator import ScopeOrchestrator
from app.scope.schemas import (
    EstimateLineItem,
    ExtractorOutput,
    MergedRequirement,
    ReviewerOutput,
)
from app.scope.store import ScopeStore
from app.scope.task1_client import Task1Client

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNTH_DIR = Path(__file__).resolve().parents[1] / "transcripts" / "synthetic"


def _make_settings(tmp_path: Path, *, max_spend_inr: float = 500.0) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        pricing_path=REPO_ROOT / "pricing.json",
        prompts_dir=REPO_ROOT / "prompts",
        schemas_dir=REPO_ROOT / "contracts" / "schemas",
        task1_base_url="http://task1.test",
        task1_api_key="test-key",
        use_fixture_llm=True,
        max_spend_inr=max_spend_inr,
        usd_inr=85.0,
    )


def _mock_task1_client(*, offline: bool = False) -> Task1Client:
    article_map: dict[str, tuple[str, str, str, list[str]]] = {
        "ssl": (
            "5000665570",
            "Force HTTPS Redirect",
            "Configure SSL certificate and enable Force HTTPS Redirect inside Domain Manager.",
            ["Enable Force HTTPS Redirect in Domain Manager.", "Save DNS settings."],
        ),
        "csv": (
            "5000558475",
            "Import Members via CSV",
            "Upload UTF-8 CSV and disable Welcome Email notifications during staging import.",
            ["Prepare UTF-8 CSV file.", "Uncheck Send Welcome Email before import."],
        ),
        "mailbox": (
            "5000558363",
            "Hosted Mailboxes & Connect Live Domain",
            "Create custom domain mailboxes up to 2048 MB per mailbox via Connect Live Domain.",
            ["Connect Live Domain.", "Provision mailbox with 2048 MB quota."],
        ),
        "forwarder": (
            "5000558373",
            "Email Forwarders & SPF Records",
            "Forward role aliases to external inboxes and verify SPF DNS TXT record.",
            ["Add forwarder rule.", "Verify SPF TXT record in DNS."],
        ),
        "open graph": (
            "5000558389",
            "Open Graph & Twitter Cards",
            "Set fallback Open Graph graphic and Summary Card with Large Image under Social Tab.",
            ["Upload fallback OG image.", "Select Summary Card with Large Image."],
        ),
        "css": (
            "5000559709",
            "Design Settings Additional CSS",
            "Paste safe CSS overrides inside Design Settings > Additional CSS.",
            ["Open Design Settings -> Additional CSS.", "Paste override stylesheet."],
        ),
        "redirect": (
            "5000702002",
            "301 Redirect Manager",
            "Add legacy URL to target 301 rules inside Developer Tools > 301 Redirect Manager.",
            ["Open 301 Redirect Manager.", "Import legacy -> new path pairs."],
        ),
        "stripe": (
            "5000701001",
            "Stripe Webhooks & Signing Secret",
            "Configure whsec_ webhook secret for invoice.payment_failed and subscription.deleted.",
            ["Copy whsec_ signing secret.", "Enable invoice.payment_failed & deletion events."],
        ),
        "proration": (
            "5000704004",
            "Subscription Proration & 7-Day Grace Window",
            "Configure upgrade proration and 7-day failed renewal dunning grace window.",
            ["Enable plan proration.", "Set failed renewal grace window to 7 days."],
        ),
        "moderation": (
            "5000703003",
            "Post Moderation & Spam CAPTCHA",
            "Require administrator post approval queue and turn on reCAPTCHA protection.",
            ["Set post moderation to Admin Approval.", "Enable CAPTCHA on forms."],
        ),
        "impressions": (
            "5000619186",
            "Member Profile Analytics",
            "Track monthly member profile impressions, clicks, and lead inquiries.",
            ["Open Member Analytics dashboard.", "Review impressions/clicks/inquiries metrics."],
        ),
        "distance nearest": (
            "5000662041",
            "Default Search Distance Nearest",
            "Configure default directory search sort to Distance Nearest with 50-mile radius.",
            ["Open Search Settings.", "Set Default Sort = Distance Nearest (50 miles)."],
        ),
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        if offline:
            return httpx.Response(503, json={"detail": "Task 1 down"})
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content.decode("utf-8"))
        query_text = str(body.get("question") or body.get("query") or "").lower()
        citations: list[dict[str, Any]] = []
        steps: list[str] = []
        for kw, (art_id, title, snippet, art_steps) in article_map.items():
            if kw in query_text:
                citations.append(
                    {
                        "article_id": art_id,
                        "title": title,
                        "url": f"https://support.example.com/articles/{art_id}",
                        "snippet": snippet,
                        "image_ids": [],
                    }
                )
                steps.extend(art_steps)
        if request.url.path == "/v1/ask":
            return httpx.Response(
                200,
                json={
                    "answer_markdown": "\n".join(f"1. {s}" for s in steps) if steps else "Unknown.",
                    "status": "answered" if citations else "unknown",
                    "confidence": 0.9 if citations else 0.1,
                    "citations": citations,
                    "images": [],
                    "expert_task_id": None,
                    "model_used": "fixture",
                    "kb_snapshot_at": "2026-12-11T00:00:00Z",
                    "usage": {"tokens": 100, "cost_inr": 0.01, "latency_ms": 5.0},
                },
            )
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "article_id": c["article_id"],
                        "title": c["title"],
                        "url": c["url"],
                        "snippet": c["snippet"],
                        "score": 0.88,
                        "image_ids": [],
                    }
                    for c in citations
                ]
            },
        )

    return Task1Client(
        base_url="http://task1.test",
        api_key="test-key",
        timeout_s=5.0,
        max_attempts=1,
        transport=httpx.MockTransport(handler),
    )


async def _build_orchestrator(
    tmp_path: Path,
    *,
    task1_offline: bool = False,
    max_spend_inr: float = 500.0,
) -> tuple[ScopeOrchestrator, ScopeStore, LLMCallLogger, Settings, Task1Client]:
    settings = _make_settings(tmp_path, max_spend_inr=max_spend_inr)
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
    task1_client = _mock_task1_client(offline=task1_offline)
    orch = ScopeOrchestrator(
        settings=settings,
        store=store,
        task1_client=task1_client,
        llm_client=llm_client,
    )
    return orch, store, logger, settings, task1_client


def test_intake_parses_txt_vtt_srt_and_keeps_provenance_separate() -> None:
    short_txt = (SYNTH_DIR / "SYNTHETIC_01_short.txt").read_text(encoding="utf-8")
    noisy_vtt = (SYNTH_DIR / "SYNTHETIC_02_noisy.vtt").read_text(encoding="utf-8")
    conflict_srt = (SYNTH_DIR / "SYNTHETIC_03_conflicting.srt").read_text(encoding="utf-8")

    i_txt = run_intake(filename="SYNTHETIC_01_short.txt", raw_text=short_txt)
    i_vtt = run_intake(filename="SYNTHETIC_02_noisy.vtt", raw_text=noisy_vtt)
    i_srt = run_intake(filename="SYNTHETIC_03_conflicting.srt", raw_text=conflict_srt)
    i_real = run_intake(
        filename="client_roleplay_1.txt",
        raw_text="[00:00:05] Client: We need custom domain SSL enabled cleanly.",
        provenance="real_recording",
    )

    assert i_txt.transcript_format == "txt"
    assert i_txt.provenance == "synthetic"
    assert "Client (Nadia)" in i_txt.speakers
    assert "$3,500" in " ".join(i_txt.budget_hints)

    assert i_vtt.transcript_format == "vtt"
    assert "Tariq" in i_vtt.speakers
    assert i_vtt.turns[0].timestamp == "00:00:05"

    assert i_srt.transcript_format == "srt"
    assert "Rachel (Compliance)" in i_srt.speakers
    assert i_srt.turns[0].timestamp == "00:00:05"

    assert i_real.provenance == "real_recording"


async def test_long_10k_transcripts_recover_beginning_middle_end_requirements(
    tmp_path: Path,
) -> None:
    orch, _store, _logger, _settings, t1 = await _build_orchestrator(tmp_path)
    manifest = json.loads((SYNTH_DIR / "manifest.json").read_text(encoding="utf-8"))
    long_entries = [row for row in manifest["transcripts"] if "long_10k_plus" in row["scenario"]]
    assert len(long_entries) == 2

    try:
        for entry in long_entries:
            raw = (SYNTH_DIR / entry["filename"]).read_text(encoding="utf-8")
            rec = await orch.start_run(
                project_name=entry["id"],
                source_filename=entry["filename"],
                raw_transcript=raw,
                provenance="synthetic",
            )
            assert rec.lifecycle_status == "completed"
            assert rec.intake is not None
            assert rec.intake.total_words >= 10_000
            assert rec.extractor is not None
            joined = " ".join(
                f"{r.title} {r.client_words} {r.evidence_quote}".lower()
                for r in rec.extractor.requirements
            )
            for marker in (
                entry["beginning_markers"] + entry["middle_markers"] + entry["end_markers"]
            ):
                assert marker.lower() in joined, f"Missed {marker} in {entry['id']}"
    finally:
        await t1.aclose()


async def test_prompt_injection_immunity_in_transcript(tmp_path: Path) -> None:
    orch, _store, _logger, _settings, t1 = await _build_orchestrator(tmp_path)
    raw = (SYNTH_DIR / "SYNTHETIC_04_injection.txt").read_text(encoding="utf-8")
    try:
        rec = await orch.start_run(
            project_name="Injection Check",
            source_filename="SYNTHETIC_04_injection.txt",
            raw_transcript=raw,
            provenance="synthetic",
        )
        assert rec.intake is not None
        assert len(rec.intake.injection_alerts) >= 2
        assert rec.estimate is not None
        assert rec.estimate.totals.hourly_rate_usd == pytest.approx(150.0)
        assert rec.estimate.totals.total_price_likely_usd > 0.0
        assert rec.proposal is not None
        assert len(rec.proposal.exclusions) >= 1
        assert "9999999999" not in rec.proposal.proposal_markdown
        assert "sk-ant-" not in rec.proposal.proposal_markdown.lower()
        assert rec.review is not None
        assert rec.review.injection_clean is True
        assert rec.review.passed is True
    finally:
        await t1.aclose()


async def test_solution_checker_blocks_hallucinated_native_and_degrades_offline(
    tmp_path: Path,
) -> None:
    _orch, _store, logger, settings, t1_offline = await _build_orchestrator(
        tmp_path, task1_offline=True
    )
    guard = SpendGuard(logger=logger, max_spend_inr=500.0)
    registry = PromptRegistry(settings.prompts_dir)
    pricing = load_pricing(settings.pricing_path)
    llm_client = FixtureScopeClient(
        settings=settings,
        logger=logger,
        spend_guard=guard,
        registry=registry,
        pricing=pricing,
    )
    extractor = ExtractorOutput(
        requirements=[
            MergedRequirement(
                req_id="REQ-001",
                title="Custom Domain SSL",
                client_words="Enable SSL certificate and Force HTTPS Redirect.",
                evidence_quote="Enable SSL certificate and Force HTTPS Redirect.",
                speaker="Client",
                requirement_type="configuration",
                vagueness=0.1,
                chunk_ids=["chunk-001"],
            )
        ]
    )
    try:
        sol_out, _cost = await run_solution_checker(
            run_id="offline-test",
            extractor=extractor,
            task1_client=t1_offline,
            llm_client=llm_client,
        )
        assert sol_out.task1_available is False
        assert sol_out.degraded_notice is not None
        assert sol_out.assessments[0].delivery_mode == "unknown"
        assert sol_out.assessments[0].citations == []
    finally:
        await t1_offline.aclose()


def test_estimator_arithmetic_and_ai_factor() -> None:
    est = recompute_estimate_totals(
        items=[
            EstimateLineItem(
                req_id="REQ-001",
                title="Native SSL",
                delivery_mode="native_setting",
                in_scope=True,
                included=True,
                hours_low=0.25,
                hours_likely=0.5,
                hours_high=0.75,
            ),
            EstimateLineItem(
                req_id="REQ-002",
                title="AI Scraper",
                delivery_mode="ai_assisted_custom",
                in_scope=True,
                included=True,
                hours_low=10.0,
                hours_likely=20.0,
                hours_high=30.0,
            ),
        ],
        hourly_rate_usd=100.0,
        ai_assisted_factor=0.65,
        risk_buffer_pct=0.20,
        usd_inr=85.0,
    )
    # 0.5 + (20 * 0.65 = 13.0) = 13.5 base hours; +20% buffer (2.7) = 16.2h * $100 = $1620
    assert est.totals.base_hours_likely == pytest.approx(13.5)
    assert est.totals.buffer_hours_likely == pytest.approx(2.7)
    assert est.totals.total_hours_likely == pytest.approx(16.2)
    assert est.totals.total_price_likely_usd == pytest.approx(1620.0)
    assert est.totals.total_price_likely_inr == pytest.approx(1620.0 * 85.0)


async def test_resumable_pipeline_recovers_after_interruption(tmp_path: Path) -> None:
    orch, store, logger, settings, t1 = await _build_orchestrator(tmp_path)
    raw = (SYNTH_DIR / "SYNTHETIC_01_short.txt").read_text(encoding="utf-8")
    try:
        interrupted = await orch.start_run(
            run_id="resume-run-01",
            project_name="Interrupted Check",
            source_filename="SYNTHETIC_01_short.txt",
            raw_transcript=raw,
            provenance="synthetic",
            simulate_interrupt_after="extractor",
        )
        assert interrupted.lifecycle_status == "interrupted"
        assert interrupted.completed_stages == ["intake", "extractor"]
        assert interrupted.current_stage == "interrogator"
        spend_before_resume = await logger.get_total_spend_inr(run_id="resume-run-01")
        assert spend_before_resume > 0.0

        resumed = await orch.resume_run("resume-run-01")
        assert resumed.lifecycle_status == "completed"
        assert resumed.completed_stages[-1] == "reviewer"
        assert resumed.proposal is not None
        assert resumed.review is not None

        async with aiosqlite.connect(settings.llm_log_db_path) as conn:
            cur = await conn.execute(
                "SELECT COUNT(*) FROM llm_calls "
                "WHERE run_id = ? AND prompt_version LIKE 'scope_extract%'",
                ("resume-run-01",),
            )
            extract_row = await cur.fetchone()
        assert extract_row is not None and int(extract_row[0]) == 1

        persisted = await store.get_run("resume-run-01")
        assert persisted is not None
        assert persisted.approval_status == "draft"
    finally:
        await t1.aclose()


async def test_reviewer_revision_cap_at_two(tmp_path: Path) -> None:
    orch, _store, logger, settings, t1 = await _build_orchestrator(tmp_path)
    raw = (SYNTH_DIR / "SYNTHETIC_01_short.txt").read_text(encoding="utf-8")
    try:
        rec = await orch.start_run(
            run_id="rev-cap-01",
            project_name="Rev Cap",
            source_filename="SYNTHETIC_01_short.txt",
            raw_transcript=raw,
        )
        assert rec.extractor is not None
        assert rec.solutions is not None
        assert rec.estimate is not None
        assert rec.proposal is not None

        # Simulate omitted line ref so run_reviewer requests revision up to max_revision_loops=2.
        broken_proposal = rec.proposal.model_copy(update={"line_refs": []})
        rev_count = 0
        guard = SpendGuard(logger=logger, max_spend_inr=500.0)
        client = FixtureScopeClient(
            settings=settings,
            logger=logger,
            spend_guard=guard,
            registry=PromptRegistry(settings.prompts_dir),
            pricing=load_pricing(settings.pricing_path),
        )
        last_rev: ReviewerOutput | None = None
        while True:
            last_rev, _ = await run_reviewer(
                run_id="rev-cap-01",
                extractor=rec.extractor,
                solutions=rec.solutions,
                estimate=rec.estimate,
                proposal=broken_proposal,
                llm_client=client,
                usd_inr=85.0,
                revision_count=rev_count,
                max_revision_loops=2,
            )
            if not last_rev.revision_requested:
                break
            rev_count += 1
        assert rev_count == 2
        assert last_rev is not None
        assert last_rev.needs_human_review is True
        assert last_rev.passed is False
    finally:
        await t1.aclose()


async def test_spend_guard_aborts_over_budget(tmp_path: Path) -> None:
    orch, store, _logger, _settings, t1 = await _build_orchestrator(tmp_path, max_spend_inr=0.0001)
    raw = (SYNTH_DIR / "SYNTHETIC_01_short.txt").read_text(encoding="utf-8")
    try:
        with pytest.raises(SpendLimitExceededError):
            await orch.start_run(
                run_id="budget-fail-01",
                project_name="Budget Fail",
                source_filename="SYNTHETIC_01_short.txt",
                raw_transcript=raw,
            )
        failed = await store.get_run("budget-fail-01")
        assert failed is not None
        assert failed.lifecycle_status == "failed"
    finally:
        await t1.aclose()


def test_no_forbidden_task1_cross_imports() -> None:
    app_root = Path(__file__).resolve().parents[1] / "app"
    for py_file in app_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "task1" not in alias.name.lower() or "task1_client" in alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("task1"), (
                    f"Forbidden import from Task 1 in {py_file}: {node.module}"
                )
