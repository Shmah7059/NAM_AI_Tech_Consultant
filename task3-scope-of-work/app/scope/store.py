"""Async SQLite persistence for Task 3 scoping runs, checkpoints, and audit logs."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
from pydantic import BaseModel

from app.scope.schemas import (
    ApprovalStatus,
    EstimatorOutput,
    ExtractorOutput,
    IntakeOutput,
    InterrogatorOutput,
    PipelineStage,
    ProposalOutput,
    Provenance,
    ReviewerOutput,
    RunLifecycleStatus,
    ScopeAuditEvent,
    ScopeRunRecord,
    SolutionCheckerOutput,
    TranscriptFormat,
)


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def _dump_opt(model: BaseModel | None) -> str | None:
    return model.model_dump_json() if model is not None else None


def _load_opt[TModel: BaseModel](raw: str | None, model_cls: type[TModel]) -> TModel | None:
    if raw is None or not raw.strip():
        return None
    return model_cls.model_validate_json(raw)


class ScopeStore:
    """SQLite state store enabling resumable pipeline execution and approval audits."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    async def init_schema(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scope_runs (
                    run_id TEXT PRIMARY KEY,
                    project_name TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    transcript_format TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    raw_transcript TEXT NOT NULL,
                    lifecycle_status TEXT NOT NULL,
                    approval_status TEXT NOT NULL,
                    current_stage TEXT NOT NULL,
                    completed_stages_json TEXT NOT NULL,
                    revision_count INTEGER NOT NULL DEFAULT 0,
                    hourly_rate_usd REAL NOT NULL,
                    ai_assisted_factor REAL NOT NULL,
                    risk_buffer_pct REAL NOT NULL,
                    usd_inr REAL NOT NULL,
                    cost_inr REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT,
                    approved_by TEXT,
                    approved_at TEXT,
                    intake_json TEXT,
                    extractor_json TEXT,
                    interrogator_json TEXT,
                    solutions_json TEXT,
                    estimate_json TEXT,
                    proposal_json TEXT,
                    review_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scope_audit_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            # Enforce immutability even if an old client races an approval.
            await conn.execute("""
                CREATE TRIGGER IF NOT EXISTS freeze_approved BEFORE UPDATE ON scope_runs
                WHEN OLD.approval_status = 'approved'
                BEGIN SELECT RAISE(ABORT, 'Approved scope is immutable'); END
            """)
            await conn.commit()

    async def create_run(
        self,
        *,
        run_id: str,
        project_name: str,
        source_filename: str,
        transcript_format: TranscriptFormat,
        provenance: Provenance,
        raw_transcript: str,
        hourly_rate_usd: float,
        ai_assisted_factor: float,
        risk_buffer_pct: float,
        usd_inr: float,
    ) -> ScopeRunRecord:
        now = _utc_now()
        record = ScopeRunRecord(
            run_id=run_id,
            project_name=project_name,
            source_filename=source_filename,
            transcript_format=transcript_format,
            provenance=provenance,
            raw_transcript=raw_transcript,
            lifecycle_status="pending",
            approval_status="draft",
            current_stage="intake",
            completed_stages=[],
            revision_count=0,
            hourly_rate_usd=hourly_rate_usd,
            ai_assisted_factor=ai_assisted_factor,
            risk_buffer_pct=risk_buffer_pct,
            usd_inr=usd_inr,
            created_at=now,
            updated_at=now,
        )
        await self.save_run(record)
        await self.append_event(
            run_id=run_id,
            actor="system",
            action="run_created",
            details=f"Created scoping run ({transcript_format}, provenance={provenance})",
        )
        return record

    async def save_run(self, record: ScopeRunRecord) -> None:
        record.updated_at = _utc_now()
        import json

        completed_json = json.dumps(record.completed_stages)
        async with aiosqlite.connect(self._db_path) as conn:
            await conn.execute(
                """
                INSERT INTO scope_runs (
                    run_id, project_name, source_filename, transcript_format, provenance,
                    raw_transcript, lifecycle_status, approval_status, current_stage,
                    completed_stages_json, revision_count, hourly_rate_usd,
                    ai_assisted_factor, risk_buffer_pct, usd_inr, cost_inr, latency_ms,
                    error_message, approved_by, approved_at,
                    intake_json, extractor_json, interrogator_json, solutions_json,
                    estimate_json, proposal_json, review_json, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(run_id) DO UPDATE SET
                    project_name = excluded.project_name,
                    lifecycle_status = excluded.lifecycle_status,
                    approval_status = excluded.approval_status,
                    current_stage = excluded.current_stage,
                    completed_stages_json = excluded.completed_stages_json,
                    revision_count = excluded.revision_count,
                    hourly_rate_usd = excluded.hourly_rate_usd,
                    ai_assisted_factor = excluded.ai_assisted_factor,
                    risk_buffer_pct = excluded.risk_buffer_pct,
                    usd_inr = excluded.usd_inr,
                    cost_inr = excluded.cost_inr,
                    latency_ms = excluded.latency_ms,
                    error_message = excluded.error_message,
                    approved_by = excluded.approved_by,
                    approved_at = excluded.approved_at,
                    intake_json = excluded.intake_json,
                    extractor_json = excluded.extractor_json,
                    interrogator_json = excluded.interrogator_json,
                    solutions_json = excluded.solutions_json,
                    estimate_json = excluded.estimate_json,
                    proposal_json = excluded.proposal_json,
                    review_json = excluded.review_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.run_id,
                    record.project_name,
                    record.source_filename,
                    record.transcript_format,
                    record.provenance,
                    record.raw_transcript,
                    record.lifecycle_status,
                    record.approval_status,
                    record.current_stage,
                    completed_json,
                    record.revision_count,
                    record.hourly_rate_usd,
                    record.ai_assisted_factor,
                    record.risk_buffer_pct,
                    record.usd_inr,
                    record.cost_inr,
                    record.latency_ms,
                    record.error_message,
                    record.approved_by,
                    record.approved_at,
                    _dump_opt(record.intake),
                    _dump_opt(record.extractor),
                    _dump_opt(record.interrogator),
                    _dump_opt(record.solutions),
                    _dump_opt(record.estimate),
                    _dump_opt(record.proposal),
                    _dump_opt(record.review),
                    record.created_at,
                    record.updated_at,
                ),
            )
            await conn.commit()

    async def get_run(self, run_id: str) -> ScopeRunRecord | None:
        import json

        async with aiosqlite.connect(self._db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                "SELECT * FROM scope_runs WHERE run_id = ?",
                (run_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            completed_raw = json.loads(str(row["completed_stages_json"]))
            completed_stages: list[PipelineStage] = [str(s) for s in completed_raw]  # type: ignore[misc]
            lifecycle: RunLifecycleStatus = str(row["lifecycle_status"])  # type: ignore[assignment]
            approval: ApprovalStatus = str(row["approval_status"])  # type: ignore[assignment]
            stage: PipelineStage = str(row["current_stage"])  # type: ignore[assignment]
            fmt: TranscriptFormat = str(row["transcript_format"])  # type: ignore[assignment]
            prov: Provenance = str(row["provenance"])  # type: ignore[assignment]
            return ScopeRunRecord(
                run_id=str(row["run_id"]),
                project_name=str(row["project_name"]),
                source_filename=str(row["source_filename"]),
                transcript_format=fmt,
                provenance=prov,
                raw_transcript=str(row["raw_transcript"]),
                lifecycle_status=lifecycle,
                approval_status=approval,
                current_stage=stage,
                completed_stages=completed_stages,
                revision_count=int(row["revision_count"]),
                hourly_rate_usd=float(row["hourly_rate_usd"]),
                ai_assisted_factor=float(row["ai_assisted_factor"]),
                risk_buffer_pct=float(row["risk_buffer_pct"]),
                usd_inr=float(row["usd_inr"]),
                cost_inr=float(row["cost_inr"]),
                latency_ms=float(row["latency_ms"]),
                error_message=str(row["error_message"]) if row["error_message"] else None,
                approved_by=str(row["approved_by"]) if row["approved_by"] else None,
                approved_at=str(row["approved_at"]) if row["approved_at"] else None,
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
                intake=_load_opt(row["intake_json"], IntakeOutput),
                extractor=_load_opt(row["extractor_json"], ExtractorOutput),
                interrogator=_load_opt(row["interrogator_json"], InterrogatorOutput),
                solutions=_load_opt(row["solutions_json"], SolutionCheckerOutput),
                estimate=_load_opt(row["estimate_json"], EstimatorOutput),
                proposal=_load_opt(row["proposal_json"], ProposalOutput),
                review=_load_opt(row["review_json"], ReviewerOutput),
            )

    async def list_runs(self, limit: int = 50) -> list[ScopeRunRecord]:
        async with aiosqlite.connect(self._db_path) as conn:
            cursor = await conn.execute(
                "SELECT run_id FROM scope_runs ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
        runs: list[ScopeRunRecord] = []
        for (run_id,) in rows:
            loaded = await self.get_run(str(run_id))
            if loaded is not None:
                runs.append(loaded)
        return runs

    async def append_event(
        self,
        *,
        run_id: str,
        actor: str,
        action: str,
        details: str,
    ) -> None:
        now = _utc_now()
        async with aiosqlite.connect(self._db_path) as conn:
            await conn.execute(
                """
                INSERT INTO scope_audit_events (run_id, actor, action, details, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, actor, action, details, now),
            )
            await conn.commit()

    async def list_events(self, run_id: str) -> list[ScopeAuditEvent]:
        async with aiosqlite.connect(self._db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cursor = await conn.execute(
                """
                SELECT event_id, run_id, actor, action, details, created_at
                FROM scope_audit_events
                WHERE run_id = ?
                ORDER BY event_id DESC
                """,
                (run_id,),
            )
            rows = await cursor.fetchall()
        return [
            ScopeAuditEvent(
                event_id=int(row["event_id"]),
                run_id=str(row["run_id"]),
                actor=str(row["actor"]),
                action=str(row["action"]),
                details=str(row["details"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]
