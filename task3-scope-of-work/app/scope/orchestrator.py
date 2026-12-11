"""Plain async Python state machine orchestrating all 7 Task 3 stages with SQLite checkpoints."""

from __future__ import annotations

import time
import uuid

from app.agents.estimator import run_estimator
from app.agents.extractor import run_extractor
from app.agents.intake import run_intake
from app.agents.interrogator import run_interrogator
from app.agents.proposal_writer import run_proposal_writer
from app.agents.reviewer import run_reviewer
from app.agents.solution_checker import run_solution_checker
from app.config import Settings
from app.scope.llm_client import ScopeLLMClient
from app.scope.schemas import PipelineStage, Provenance, ScopeRunRecord
from app.scope.store import ScopeStore
from app.scope.task1_client import Task1Client


def _mark_completed(
    record: ScopeRunRecord, stage: PipelineStage, next_stage: PipelineStage
) -> None:
    if stage not in record.completed_stages:
        record.completed_stages.append(stage)
    record.current_stage = next_stage


class ScopeOrchestrator:
    """Resumable async orchestrator persisting state after every stage."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: ScopeStore,
        task1_client: Task1Client,
        llm_client: ScopeLLMClient,
    ) -> None:
        self._settings = settings
        self._store = store
        self._task1_client = task1_client
        self._llm_client = llm_client

    async def start_run(
        self,
        *,
        project_name: str,
        source_filename: str,
        raw_transcript: str,
        provenance: Provenance | None = None,
        run_id: str | None = None,
        simulate_interrupt_after: PipelineStage | None = None,
    ) -> ScopeRunRecord:
        """Create a persisted run record and execute pipeline stages."""
        resolved_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
        intake_preview = run_intake(
            filename=source_filename,
            raw_text=raw_transcript,
            provenance=provenance,
            chunk_target_words=self._settings.chunk_target_words,
            chunk_overlap_turns=self._settings.chunk_overlap_turns,
        )
        await self._store.create_run(
            run_id=resolved_id,
            project_name=project_name.strip() or source_filename,
            source_filename=source_filename,
            transcript_format=intake_preview.transcript_format,
            provenance=intake_preview.provenance,
            raw_transcript=raw_transcript,
            hourly_rate_usd=self._settings.default_hourly_rate_usd,
            ai_assisted_factor=self._settings.ai_assisted_factor,
            risk_buffer_pct=self._settings.default_risk_buffer_pct,
            usd_inr=self._settings.usd_inr,
        )
        return await self.resume_run(
            resolved_id,
            simulate_interrupt_after=simulate_interrupt_after,
        )

    async def resume_run(
        self,
        run_id: str,
        *,
        simulate_interrupt_after: PipelineStage | None = None,
    ) -> ScopeRunRecord:
        """Execute remaining pipeline stages from the last persisted checkpoint."""
        record = await self._store.get_run(run_id)
        if record is None:
            raise ValueError(f"Scope run not found: {run_id}")

        if record.lifecycle_status == "completed":
            return record
        started = time.perf_counter()
        record.lifecycle_status = "running"
        record.error_message = None
        await self._store.save_run(record)

        try:
            if "intake" not in record.completed_stages or record.intake is None:
                record.intake = run_intake(
                    filename=record.source_filename,
                    raw_text=record.raw_transcript,
                    provenance=record.provenance,
                    chunk_target_words=self._settings.chunk_target_words,
                    chunk_overlap_turns=self._settings.chunk_overlap_turns,
                )
                _mark_completed(record, "intake", "extractor")
                await self._store.save_run(record)
                await self._store.append_event(
                    run_id=run_id,
                    actor="pipeline",
                    action="stage_completed",
                    details=(
                        f"intake completed ({record.intake.total_words} words, "
                        f"{len(record.intake.chunks)} chunks)"
                    ),
                )
                if simulate_interrupt_after == "intake":
                    return await self._interrupt_run(record, "intake")

            if "extractor" not in record.completed_stages or record.extractor is None:
                extractor_out, stage_cost = await run_extractor(
                    run_id=run_id,
                    intake=record.intake,
                    llm_client=self._llm_client,
                )
                record.extractor = extractor_out
                record.cost_inr = round(record.cost_inr + stage_cost, 6)
                _mark_completed(record, "extractor", "interrogator")
                await self._store.save_run(record)
                await self._store.append_event(
                    run_id=run_id,
                    actor="pipeline",
                    action="stage_completed",
                    details=(
                        f"extractor completed ({len(extractor_out.requirements)} reqs, "
                        f"{len(extractor_out.contradictions)} contradictions)"
                    ),
                )
                if simulate_interrupt_after == "extractor":
                    return await self._interrupt_run(record, "extractor")

            if "interrogator" not in record.completed_stages or record.interrogator is None:
                interr_out, stage_cost = await run_interrogator(
                    run_id=run_id,
                    extractor=record.extractor,
                    llm_client=self._llm_client,
                )
                record.interrogator = interr_out
                record.cost_inr = round(record.cost_inr + stage_cost, 6)
                _mark_completed(record, "interrogator", "solution_checker")
                await self._store.save_run(record)
                await self._store.append_event(
                    run_id=run_id,
                    actor="pipeline",
                    action="stage_completed",
                    details=f"interrogator completed ({len(interr_out.questions)} questions)",
                )
                if simulate_interrupt_after == "interrogator":
                    return await self._interrupt_run(record, "interrogator")

            if "solution_checker" not in record.completed_stages or record.solutions is None:
                sol_out, stage_cost = await run_solution_checker(
                    run_id=run_id,
                    extractor=record.extractor,
                    task1_client=self._task1_client,
                    llm_client=self._llm_client,
                )
                record.solutions = sol_out
                record.cost_inr = round(record.cost_inr + stage_cost, 6)
                _mark_completed(record, "solution_checker", "estimator")
                await self._store.save_run(record)
                await self._store.append_event(
                    run_id=run_id,
                    actor="pipeline",
                    action="stage_completed",
                    details=f"solution_checker done (kb_available={sol_out.task1_available})",
                )
                if simulate_interrupt_after == "solution_checker":
                    return await self._interrupt_run(record, "solution_checker")

            if "estimator" not in record.completed_stages or record.estimate is None:
                est_out, stage_cost = await run_estimator(
                    run_id=run_id,
                    extractor=record.extractor,
                    solutions=record.solutions,
                    llm_client=self._llm_client,
                    hourly_rate_usd=record.hourly_rate_usd,
                    ai_assisted_factor=record.ai_assisted_factor,
                    risk_buffer_pct=record.risk_buffer_pct,
                    usd_inr=record.usd_inr,
                )
                record.estimate = est_out
                record.cost_inr = round(record.cost_inr + stage_cost, 6)
                _mark_completed(record, "estimator", "proposal_writer")
                await self._store.save_run(record)
                await self._store.append_event(
                    run_id=run_id,
                    actor="pipeline",
                    action="stage_completed",
                    details=(
                        f"estimator completed (likely={est_out.totals.total_hours_likely}h, "
                        f"${est_out.totals.total_price_likely_usd})"
                    ),
                )
                if simulate_interrupt_after == "estimator":
                    return await self._interrupt_run(record, "estimator")

            # Stages 6 & 7 support bounded revision loops up to max_revision_loops (2).
            if (
                "proposal_writer" not in record.completed_stages
                or "reviewer" not in record.completed_stages
                or record.proposal is None
                or record.review is None
            ):
                feedback = ""
                while True:
                    if (
                        record.proposal is None
                        or "proposal_writer" not in record.completed_stages
                        or feedback
                    ):
                        prop_out, stage_cost = await run_proposal_writer(
                            run_id=run_id,
                            project_name=record.project_name,
                            intake=record.intake,
                            extractor=record.extractor,
                            interrogator=record.interrogator,
                            solutions=record.solutions,
                            estimate=record.estimate,
                            llm_client=self._llm_client,
                            revision_number=record.revision_count + 1,
                            reviewer_feedback=feedback,
                        )
                        record.proposal = prop_out
                        record.cost_inr = round(record.cost_inr + stage_cost, 6)
                        _mark_completed(record, "proposal_writer", "reviewer")
                        await self._store.save_run(record)
                        await self._store.append_event(
                            run_id=run_id,
                            actor="pipeline",
                            action="stage_completed",
                            details=f"proposal_writer v{prop_out.revision_number} completed",
                        )
                        if simulate_interrupt_after == "proposal_writer":
                            return await self._interrupt_run(record, "proposal_writer")

                    rev_out, rev_cost = await run_reviewer(
                        run_id=run_id,
                        extractor=record.extractor,
                        solutions=record.solutions,
                        estimate=record.estimate,
                        proposal=record.proposal,
                        llm_client=self._llm_client,
                        usd_inr=record.usd_inr,
                        revision_count=record.revision_count,
                        max_revision_loops=self._settings.max_revision_loops,
                    )
                    record.review = rev_out
                    record.cost_inr = round(record.cost_inr + rev_cost, 6)
                    if (
                        rev_out.revision_requested
                        and record.revision_count < self._settings.max_revision_loops
                    ):
                        record.revision_count += 1
                        feedback = "; ".join(
                            iss.message for iss in rev_out.issues if iss.severity == "blocking"
                        )
                        await self._store.append_event(
                            run_id=run_id,
                            actor="reviewer",
                            action="revision_requested",
                            details=(
                                f"Loop {record.revision_count}/"
                                f"{self._settings.max_revision_loops}: {feedback}"
                            ),
                        )
                        continue
                    _mark_completed(record, "reviewer", "complete")
                    break

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record.latency_ms = round(record.latency_ms + elapsed_ms, 2)
            record.lifecycle_status = "completed"
            record.current_stage = "complete"
            await self._store.save_run(record)
            await self._store.append_event(
                run_id=run_id,
                actor="pipeline",
                action="run_completed",
                details=f"Completed in {record.latency_ms:.1f}ms, cost INR {record.cost_inr:.4f}",
            )
            return record
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record.latency_ms = round(record.latency_ms + elapsed_ms, 2)
            record.lifecycle_status = "failed"
            record.error_message = str(exc)
            await self._store.save_run(record)
            await self._store.append_event(
                run_id=run_id,
                actor="pipeline",
                action="run_failed",
                details=str(exc),
            )
            raise

    async def _interrupt_run(
        self, record: ScopeRunRecord, after_stage: PipelineStage
    ) -> ScopeRunRecord:
        record.lifecycle_status = "interrupted"
        await self._store.save_run(record)
        await self._store.append_event(
            run_id=record.run_id,
            actor="system",
            action="run_interrupted",
            details=(
                f"Interrupted after {after_stage}; ready to resume from {record.current_stage}."
            ),
        )
        return record
