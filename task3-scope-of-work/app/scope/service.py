"""Shared Task 3 application service coordinating persistence, pipeline runs, edits, and gates."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from app.agents.estimator import recompute_estimate_totals
from app.agents.proposal_writer import run_proposal_writer
from app.agents.reviewer import run_reviewer
from app.config import Settings
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard
from app.scope.llm_client import AnthropicScopeClient, FixtureScopeClient, ScopeLLMClient
from app.scope.orchestrator import ScopeOrchestrator
from app.scope.schemas import (
    ApprovalStatus,
    PipelineStage,
    Provenance,
    ScopeRunRecord,
)
from app.scope.store import ScopeStore
from app.scope.task1_client import Task1Client


class ApprovalRequiredError(PermissionError):
    """Raised when a client-ready export is requested before server approval."""


class InvalidTransitionError(ValueError):
    """Raised when a state transition violates draft -> in_review -> approved rules."""


class EstimateItemPatch(BaseModel):
    """Per-item human estimate edit submitted via API or UI."""

    req_id: str
    included: bool = True
    hours_low: float = Field(ge=0.0)
    hours_likely: float = Field(ge=0.0)
    hours_high: float = Field(ge=0.0)


class EstimatePatchPayload(BaseModel):
    """Full editable estimate payload."""

    hourly_rate_usd: float = Field(gt=0.0)
    risk_buffer_pct: float = Field(ge=0.0, le=0.5)
    items: list[EstimateItemPatch] = Field(default_factory=list)
    actor: str = "consultant"


class ScopeService:
    """Facade wrapping Task 3 pipeline orchestration, human review actions, and export gates."""

    def __init__(
        self,
        settings: Settings,
        *,
        task1_client: Task1Client | None = None,
        llm_client: ScopeLLMClient | None = None,
    ) -> None:
        self.settings = settings
        self.store = ScopeStore(settings.scope_db_path)
        self.llm_logger = LLMCallLogger(settings.llm_log_db_path)
        self.pricing = load_pricing(settings.pricing_path)
        self.registry = PromptRegistry(settings.prompts_dir)
        self.spend_guard = SpendGuard(logger=self.llm_logger, max_spend_inr=settings.max_spend_inr)
        self.task1_client = task1_client or Task1Client(
            base_url=settings.task1_base_url,
            api_key=settings.task1_api_key,
            timeout_s=settings.task1_timeout_s,
            max_attempts=settings.task1_max_attempts,
        )
        if llm_client is not None:
            self.llm_client = llm_client
        elif settings.use_fixture_llm:
            self.llm_client = FixtureScopeClient(
                settings=settings,
                logger=self.llm_logger,
                spend_guard=self.spend_guard,
                registry=self.registry,
                pricing=self.pricing,
            )
        else:
            self.llm_client = AnthropicScopeClient(
                settings=settings,
                logger=self.llm_logger,
                spend_guard=self.spend_guard,
                registry=self.registry,
                pricing=self.pricing,
            )
        self.orchestrator = ScopeOrchestrator(
            settings=settings,
            store=self.store,
            task1_client=self.task1_client,
            llm_client=self.llm_client,
        )

    async def startup(self) -> None:
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        await self.llm_logger.init_schema()
        await self.store.init_schema()

    async def shutdown(self) -> None:
        await self.task1_client.aclose()

    def synthetic_dir(self) -> Path:
        return Path(__file__).resolve().parents[2] / "transcripts" / "synthetic"

    def list_synthetic_fixtures(self) -> list[dict[str, str]]:
        """List labelled synthetic transcripts separately from client recordings."""
        manifest = self.synthetic_dir() / "manifest.json"
        if not manifest.exists():
            return []
        import json

        data = json.loads(manifest.read_text(encoding="utf-8"))
        rows: list[dict[str, str]] = []
        for item in data.get("transcripts", []):
            rows.append(
                {
                    "id": str(item.get("id", "")),
                    "filename": str(item.get("filename", "")),
                    "scenario": str(item.get("scenario", "")),
                    "word_count": str(item.get("word_count", "")),
                    "provenance": "synthetic",
                }
            )
        return rows

    async def submit_run(
        self,
        *,
        project_name: str,
        source_filename: str,
        raw_transcript: str,
        provenance: Provenance | None = None,
        run_id: str | None = None,
        simulate_interrupt_after: PipelineStage | None = None,
    ) -> ScopeRunRecord:
        if not raw_transcript.strip():
            raise ValueError("Transcript text must not be empty.")
        return await self.orchestrator.start_run(
            project_name=project_name,
            source_filename=source_filename,
            raw_transcript=raw_transcript,
            provenance=provenance,
            run_id=run_id,
            simulate_interrupt_after=simulate_interrupt_after,
        )

    async def resume_run(
        self,
        run_id: str,
        *,
        simulate_interrupt_after: PipelineStage | None = None,
    ) -> ScopeRunRecord:
        return await self.orchestrator.resume_run(
            run_id,
            simulate_interrupt_after=simulate_interrupt_after,
        )

    @staticmethod
    def draft_from(record: ScopeRunRecord) -> ScopeRunRecord:
        draft = record.model_copy(deep=True)
        draft.run_id = f"{record.run_id.split('~')[0]}~{uuid4().hex[:12]}"
        draft.created_at = datetime.now(UTC).isoformat(timespec="seconds")
        draft.approval_status = "draft"
        draft.approved_by = draft.approved_at = None
        if draft.proposal:
            draft.proposal.revision_number += 1
        return draft

    async def save_question_answers(
        self,
        *,
        run_id: str,
        answers: dict[str, str],
        actor: str = "consultant",
    ) -> ScopeRunRecord:
        record = await self.store.get_run(run_id)
        if record is None or record.interrogator is None:
            raise KeyError(f"Run or questions not found for {run_id}")
        interrogator = record.interrogator

        if record.approval_status == "approved":
            record = self.draft_from(record)
        record.approval_status = "draft"
        updated_count = 0
        for question in interrogator.questions:
            if question.question_id in answers:
                cleaned = answers[question.question_id].strip()
                question.client_answer = cleaned or None
                updated_count += 1

        if (
            record.intake is not None
            and record.extractor is not None
            and record.solutions is not None
            and record.estimate is not None
        ):
            prop_out, extra_cost = await run_proposal_writer(
                run_id=record.run_id,
                project_name=record.project_name,
                intake=record.intake,
                extractor=record.extractor,
                interrogator=interrogator,
                solutions=record.solutions,
                estimate=record.estimate,
                llm_client=self.llm_client,
                revision_number=(record.proposal.revision_number if record.proposal else 1),
            )
            record.proposal = prop_out
            record.cost_inr = round(record.cost_inr + extra_cost, 6)

        await self.store.save_run(record)
        await self.store.append_event(
            run_id=record.run_id,
            actor=actor,
            action="questions_updated",
            details=f"Edited from {run_id}. Saved client answers for {updated_count} question(s).",
        )
        return record

    async def update_estimate(
        self,
        *,
        run_id: str,
        patch: EstimatePatchPayload,
    ) -> ScopeRunRecord:
        record = await self.store.get_run(run_id)
        if record is None or record.estimate is None:
            raise KeyError(f"Run or estimate not found for {run_id}")
        estimate = record.estimate

        if record.approval_status == "approved":
            record = self.draft_from(record)
        record.approval_status = "draft"
        patch_map = {item.req_id: item for item in patch.items}
        updated_items = []
        for item in estimate.items:
            p = patch_map.get(item.req_id)
            if p is None:
                updated_items.append(item)
                continue
            low = p.hours_low
            likely = max(low, p.hours_likely)
            high = max(likely, p.hours_high)
            updated_items.append(
                item.model_copy(
                    update={
                        "included": p.included,
                        "hours_low": round(low, 2),
                        "hours_likely": round(likely, 2),
                        "hours_high": round(high, 2),
                    }
                )
            )

        recalculated = recompute_estimate_totals(
            items=updated_items,
            hourly_rate_usd=patch.hourly_rate_usd,
            ai_assisted_factor=record.ai_assisted_factor,
            risk_buffer_pct=patch.risk_buffer_pct,
            usd_inr=record.usd_inr,
        )
        record.hourly_rate_usd = patch.hourly_rate_usd
        record.risk_buffer_pct = patch.risk_buffer_pct
        record.estimate = recalculated

        if record.approval_status != "draft":
            record.approval_status = "draft"
            record.approved_by = None
            record.approved_at = None

        if (
            record.intake is not None
            and record.extractor is not None
            and record.interrogator is not None
            and record.solutions is not None
        ):
            prop_out, cost_prop = await run_proposal_writer(
                run_id=record.run_id,
                project_name=record.project_name,
                intake=record.intake,
                extractor=record.extractor,
                interrogator=record.interrogator,
                solutions=record.solutions,
                estimate=recalculated,
                llm_client=self.llm_client,
                revision_number=(record.proposal.revision_number if record.proposal else 1) + 1,
            )
            rev_out, cost_rev = await run_reviewer(
                run_id=record.run_id,
                extractor=record.extractor,
                solutions=record.solutions,
                estimate=recalculated,
                proposal=prop_out,
                llm_client=self.llm_client,
                usd_inr=record.usd_inr,
                revision_count=record.revision_count,
                max_revision_loops=self.settings.max_revision_loops,
            )
            record.proposal = prop_out
            record.review = rev_out
            record.cost_inr = round(record.cost_inr + cost_prop + cost_rev, 6)

        await self.store.save_run(record)
        await self.store.append_event(
            run_id=record.run_id,
            actor=patch.actor,
            action="estimate_edited",
            details=(
                f"Edited from {run_id}. Updated rate=${patch.hourly_rate_usd:.2f}, "
                f"buffer={patch.risk_buffer_pct * 100:.0f}%, "
                f"likely=${recalculated.totals.total_price_likely_usd:,.2f}"
            ),
        )
        return record

    async def transition_approval(
        self,
        *,
        run_id: str,
        target_status: ApprovalStatus,
        actor: str = "reviewer",
        notes: str = "",
    ) -> ScopeRunRecord:
        """Enforce draft -> in_review -> approved transitions on the server."""
        record = await self.store.get_run(run_id)
        if record is None:
            raise KeyError(f"Scope run not found: {run_id}")

        current = record.approval_status
        allowed: dict[ApprovalStatus, set[ApprovalStatus]] = {
            "draft": {"in_review"},
            "in_review": {"approved", "draft"},
            "approved": set(),
        }
        if target_status == current:
            return record
        if target_status not in allowed[current]:
            raise InvalidTransitionError(
                f"Invalid approval transition '{current}' -> '{target_status}'. "
                "Required workflow: draft -> in_review -> approved."
            )
        if target_status in {"in_review", "approved"} and record.proposal is None:
            raise InvalidTransitionError(
                "Cannot submit or approve a run before proposal generation completes."
            )

        record.approval_status = target_status
        if target_status == "approved":
            record.approved_by = actor.strip() or "reviewer"
            record.approved_at = datetime.now(tz=UTC).isoformat(timespec="seconds")
        else:
            record.approved_by = None
            record.approved_at = None

        await self.store.save_run(record)
        await self.store.append_event(
            run_id=run_id,
            actor=actor,
            action=f"status_{target_status}",
            details=notes or f"Transitioned approval gate {current} -> {target_status}",
        )
        return record

    async def export_approved_proposal(
        self, run_id: str, actor: str = "local reviewer", format: str = "markdown"
    ) -> tuple[str, str, ScopeRunRecord]:
        """Server-enforced export gate blocking export unless approval_status == 'approved'."""
        record = await self.store.get_run(run_id)
        if record is None:
            raise KeyError(f"Scope run not found: {run_id}")
        if record.approval_status != "approved":
            raise ApprovalRequiredError(
                f"Export blocked: run '{run_id}' has approval_status='{record.approval_status}'. "
                "Complete draft -> in_review -> approved before exporting."
            )
        if record.proposal is None:
            raise ApprovalRequiredError(
                f"Export blocked: run '{run_id}' does not have a generated proposal."
            )

        filename = f"{run_id}_proposal_approved.md"
        header = (
            f"<!-- APPROVED BY: {record.approved_by} AT: {record.approved_at} "
            f"PROVENANCE: {record.provenance} -->\n\n"
        )
        assert record.proposal is not None and record.estimate is not None
        integrity = (
            f"Approved version {record.proposal.revision_number} | "
            f"Total hours {record.estimate.totals.total_hours_likely:.2f} | "
            f"Total price ${record.estimate.totals.total_price_likely_usd:.2f} USD | "
            f"{record.estimate.totals.formula_summary}\n\n"
        )
        await self.store.append_event(
            run_id=run_id,
            actor=actor,
            action="proposal_exported",
            details=(
                f"Exported approved proposal ({format}, version {record.proposal.revision_number})"
            ),
        )
        return filename, header + integrity + record.proposal.proposal_markdown, record
