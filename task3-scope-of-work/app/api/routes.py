"""FastAPI JSON API routes for Task 3 Meeting-to-Scope and approval-gated exports."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from app.scope.schemas import (
    ApprovalStatus,
    PipelineStage,
    Provenance,
    ScopeAuditEvent,
    ScopeRunRecord,
)
from app.scope.service import (
    ApprovalRequiredError,
    EstimatePatchPayload,
    InvalidTransitionError,
    ScopeService,
)

api_router = APIRouter(prefix="/api", tags=["task3-scope"])


class CreateRunPayload(BaseModel):
    """JSON body for submitting a transcript scoping run."""

    project_name: str = Field(min_length=1)
    source_filename: str = "meeting.txt"
    raw_transcript: str = Field(min_length=1)
    provenance: Provenance | None = None
    run_id: str | None = None
    simulate_interrupt_after: PipelineStage | None = None


class ResumeRunPayload(BaseModel):
    """Optional parameters when resuming an interrupted run."""

    simulate_interrupt_after: PipelineStage | None = None


class QuestionsUpdatePayload(BaseModel):
    """Client answers keyed by clarification question_id."""

    answers: dict[str, str] = Field(default_factory=dict)
    actor: str = "consultant"


class StatusTransitionPayload(BaseModel):
    """Approval state machine transition payload."""

    target_status: ApprovalStatus
    actor: str = "reviewer"
    notes: str = ""


class RunSummaryItem(BaseModel):
    """Compact list item returned by GET /api/runs."""

    run_id: str
    project_name: str
    source_filename: str
    transcript_format: str
    provenance: Provenance
    lifecycle_status: str
    approval_status: ApprovalStatus
    current_stage: PipelineStage
    total_hours_likely: float | None = None
    total_price_likely_usd: float | None = None
    cost_inr: float
    created_at: str
    updated_at: str


class RunDetailEnvelope(BaseModel):
    """Full run details paired with its audit log."""

    run: ScopeRunRecord
    events: list[ScopeAuditEvent]


def _get_service(request: Request) -> ScopeService:
    return request.app.state.scope_service  # type: ignore[no-any-return]


@api_router.get("/runs", response_model=list[RunSummaryItem])
async def list_runs(request: Request) -> list[RunSummaryItem]:
    svc = _get_service(request)
    runs = await svc.store.list_runs()
    return [
        RunSummaryItem(
            run_id=r.run_id,
            project_name=r.project_name,
            source_filename=r.source_filename,
            transcript_format=r.transcript_format,
            provenance=r.provenance,
            lifecycle_status=r.lifecycle_status,
            approval_status=r.approval_status,
            current_stage=r.current_stage,
            total_hours_likely=r.estimate.totals.total_hours_likely if r.estimate else None,
            total_price_likely_usd=(
                r.estimate.totals.total_price_likely_usd if r.estimate else None
            ),
            cost_inr=r.cost_inr,
            created_at=r.created_at,
            updated_at=r.updated_at,
        )
        for r in runs
    ]


@api_router.post("/runs", response_model=RunDetailEnvelope, status_code=201)
async def create_run(payload: CreateRunPayload, request: Request) -> RunDetailEnvelope:
    svc = _get_service(request)
    try:
        record = await svc.submit_run(
            project_name=payload.project_name,
            source_filename=payload.source_filename,
            raw_transcript=payload.raw_transcript,
            provenance=payload.provenance,
            run_id=payload.run_id,
            simulate_interrupt_after=payload.simulate_interrupt_after,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    events = await svc.store.list_events(record.run_id)
    return RunDetailEnvelope(run=record, events=events)


@api_router.get("/runs/{run_id}", response_model=RunDetailEnvelope)
async def get_run(run_id: str, request: Request) -> RunDetailEnvelope:
    svc = _get_service(request)
    record = await svc.store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    events = await svc.store.list_events(run_id)
    return RunDetailEnvelope(run=record, events=events)


@api_router.post("/runs/{run_id}/resume", response_model=RunDetailEnvelope)
async def resume_run(
    run_id: str,
    request: Request,
    payload: ResumeRunPayload | None = None,
) -> RunDetailEnvelope:
    svc = _get_service(request)
    try:
        record = await svc.resume_run(
            run_id,
            simulate_interrupt_after=(payload.simulate_interrupt_after if payload else None),
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    events = await svc.store.list_events(run_id)
    return RunDetailEnvelope(run=record, events=events)


@api_router.post("/runs/{run_id}/questions", response_model=RunDetailEnvelope)
async def save_questions(
    run_id: str,
    payload: QuestionsUpdatePayload,
    request: Request,
) -> RunDetailEnvelope:
    svc = _get_service(request)
    try:
        record = await svc.save_question_answers(
            run_id=run_id,
            answers=payload.answers,
            actor=payload.actor,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    events = await svc.store.list_events(run_id)
    return RunDetailEnvelope(run=record, events=events)


@api_router.patch("/runs/{run_id}/estimate", response_model=RunDetailEnvelope)
async def patch_estimate(
    run_id: str,
    payload: EstimatePatchPayload,
    request: Request,
) -> RunDetailEnvelope:
    svc = _get_service(request)
    try:
        record = await svc.update_estimate(run_id=run_id, patch=payload)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    events = await svc.store.list_events(run_id)
    return RunDetailEnvelope(run=record, events=events)


@api_router.post("/runs/{run_id}/status", response_model=RunDetailEnvelope)
async def transition_status(
    run_id: str,
    payload: StatusTransitionPayload,
    request: Request,
) -> RunDetailEnvelope:
    svc = _get_service(request)
    try:
        record = await svc.transition_approval(
            run_id=run_id,
            target_status=payload.target_status,
            actor=payload.actor,
            notes=payload.notes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    events = await svc.store.list_events(run_id)
    return RunDetailEnvelope(run=record, events=events)


@api_router.get("/runs/{run_id}/export")
async def export_run(
    run_id: str,
    request: Request,
    format: str = Query(default="markdown", pattern="^(markdown|json|docx|pdf)$"),
) -> Response:
    svc = _get_service(request)
    try:
        filename, markdown, record = await svc.export_approved_proposal(
            run_id, request.query_params.get("actor", "local reviewer"), format
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApprovalRequiredError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    if format in {"pdf", "docx"}:
        from app.scope.exports import document_response

        return document_response(markdown, format, filename)
    if format == "json":
        assert record.proposal is not None
        return Response(
            content=record.proposal.model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{run_id}_proposal.json"'},
        )
    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@api_router.get("/runs/{run_id}/changes")
async def get_changes(run_id: str, request: Request) -> dict[str, object]:
    from app.scope.changes import Decision

    record = await _get_service(request).store.get_run(run_id)
    if record is None or not record.extractor or not record.extractor.change_parent:
        raise HTTPException(status_code=404, detail="Change order not found")
    return {
        "parent": record.extractor.change_parent,
        "decisions": [
            Decision.model_validate_json(v).model_dump()
            for v in record.extractor.change_decisions.values()
        ],
    }


@api_router.post("/runs/{run_id}/changes/preview")
async def preview_changes(
    run_id: str, request: Request, payload: dict[str, str]
) -> dict[str, object]:
    from app.scope.changes import suggest

    record = await _get_service(request).store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    plan = await suggest(_get_service(request), record, payload["meeting"])
    return {"decisions": [item.model_dump() for item in plan.decisions]}


@api_router.post("/runs/{run_id}/changes")
async def apply_changes(
    run_id: str, request: Request, payload: dict[str, object]
) -> RunDetailEnvelope:
    from app.scope.changes import MatchPlan, revise

    svc = _get_service(request)
    record = await svc.store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    try:
        plan = MatchPlan.model_validate(payload["plan"])
        updated = await revise(
            svc,
            record,
            str(payload["meeting"]),
            plan,
            str(payload.get("actor", "consultant")),
            full=bool(payload.get("full_replay", False)),
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RunDetailEnvelope(run=updated, events=await svc.store.list_events(updated.run_id))


@api_router.get("/runs/{run_id}/changes/order")
async def export_change_order(run_id: str, request: Request) -> Response:
    record = await _get_service(request).store.get_run(run_id)
    if record is None or record.approval_status != "approved" or record.estimate is None:
        raise HTTPException(
            status_code=403, detail="Approve the revised scope before exporting extras"
        )
    extras = [item for item in record.estimate.items if not item.in_scope]
    body = [
        f"# Change Order — {record.project_name}",
        f"Approved version {record.proposal.revision_number if record.proposal else 1}",
        "",
    ]
    body.extend(
        f"- {item.req_id}: {item.title} — {item.hours_low}–{item.hours_high} hours, "
        f"${item.price_likely_usd:.2f}"
        for item in extras
    )
    return Response("\n".join(body), media_type="text/markdown")
