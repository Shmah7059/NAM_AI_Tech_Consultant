"""Server-rendered Jinja2 + HTMX routes for Task 3 Meeting-to-Scope (no custom JS files)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.scope.schemas import ApprovalStatus, PipelineStage, Provenance, ScopeRunRecord
from app.scope.service import (
    ApprovalRequiredError,
    EstimateItemPatch,
    EstimatePatchPayload,
    InvalidTransitionError,
    ScopeService,
)

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

ui_router = APIRouter(tags=["task3-ui"])

_STAGES_META: list[tuple[PipelineStage, str]] = [
    ("intake", "1. Intake"),
    ("extractor", "2. Extractor"),
    ("interrogator", "3. Interrogator"),
    ("solution_checker", "4. Task 1 Check"),
    ("estimator", "5. Estimator"),
    ("proposal_writer", "6. Proposal"),
    ("reviewer", "7. Reviewer"),
]


def _get_service(request: Request) -> ScopeService:
    return request.app.state.scope_service  # type: ignore[no-any-return]


async def _render_workflow(
    request: Request,
    svc: ScopeService,
    record: ScopeRunRecord,
    *,
    banner_message: str | None = None,
    banner_kind: str = "info",
) -> HTMLResponse:
    events = await svc.store.list_events(record.run_id)
    req_map = {r.req_id: r for r in record.extractor.requirements} if record.extractor else {}
    sol_map = (
        {a.requirement_id: a for a in record.solutions.assessments} if record.solutions else {}
    )
    context = {
        "request": request,
        "run": record,
        "events": events,
        "req_map": req_map,
        "sol_map": sol_map,
        "stages_meta": _STAGES_META,
        "banner_message": banner_message,
        "banner_kind": banner_kind,
    }
    if request.headers.get("HX-Request") == "true":
        return templates.TemplateResponse(request, "partials/workflow_body.html", context)
    return templates.TemplateResponse(request, "run_detail.html", context)


@ui_router.get("/", response_class=HTMLResponse)
async def home(request: Request, error: str | None = None) -> HTMLResponse:
    svc = _get_service(request)
    runs = await svc.store.list_runs()
    real_runs = [r for r in runs if r.provenance == "real_recording"]
    synthetic_runs = [r for r in runs if r.provenance == "synthetic"]
    task1_ok = await svc.task1_client.health()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "real_runs": real_runs,
            "synthetic_runs": synthetic_runs,
            "synthetic_fixtures": svc.list_synthetic_fixtures(),
            "task1_ok": task1_ok,
            "use_fixture_llm": svc.settings.use_fixture_llm,
            "max_spend_inr": svc.settings.max_spend_inr,
            "error_message": error,
        },
    )


@ui_router.post("/ui/runs", response_model=None)
async def ui_create_run(
    request: Request,
    project_name: Annotated[str, Form()] = "",
    provenance: Annotated[Provenance, Form()] = "real_recording",
    pasted_transcript: Annotated[str, Form()] = "",
    simulate_interrupt_after: Annotated[str, Form()] = "",
    transcript_file: Annotated[UploadFile | None, File()] = None,
) -> Response:
    svc = _get_service(request)
    source_filename = "pasted_meeting.txt"
    raw_text = pasted_transcript.strip()

    if transcript_file is not None and transcript_file.filename:
        raw_bytes = await transcript_file.read()
        decoded = raw_bytes.decode("utf-8-sig", errors="replace").strip()
        if decoded:
            raw_text = decoded
            source_filename = Path(transcript_file.filename).name

    if not raw_text:
        return RedirectResponse(
            url="/?error=Please+upload+a+transcript+file+or+paste+transcript+text.",
            status_code=303,
        )

    interrupt_stage: PipelineStage | None = (
        simulate_interrupt_after.strip()  # type: ignore[assignment]
        if simulate_interrupt_after.strip()
        else None
    )
    resolved_name = project_name.strip() or Path(source_filename).stem.replace("_", " ").title()
    record = await svc.submit_run(
        project_name=resolved_name,
        source_filename=source_filename,
        raw_transcript=raw_text,
        provenance=provenance,
        simulate_interrupt_after=interrupt_stage,
    )
    return RedirectResponse(url=f"/runs/{record.run_id}", status_code=303)


@ui_router.post("/ui/runs/synthetic/{fixture_id}", response_model=None)
async def ui_run_synthetic_fixture(
    fixture_id: str,
    request: Request,
    simulate_interrupt_after: Annotated[str, Form()] = "",
) -> RedirectResponse:
    svc = _get_service(request)
    fixtures = {row["id"]: row for row in svc.list_synthetic_fixtures()}
    meta = fixtures.get(fixture_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Unknown synthetic fixture: {fixture_id}")
    file_path = svc.synthetic_dir() / meta["filename"]
    raw_text = file_path.read_text(encoding="utf-8")
    interrupt_stage: PipelineStage | None = (
        simulate_interrupt_after.strip()  # type: ignore[assignment]
        if simulate_interrupt_after.strip()
        else None
    )
    record = await svc.submit_run(
        project_name=f"[SYNTHETIC] {meta['id']} ({meta['scenario']})",
        source_filename=meta["filename"],
        raw_transcript=raw_text,
        provenance="synthetic",
        simulate_interrupt_after=interrupt_stage,
    )
    return RedirectResponse(url=f"/runs/{record.run_id}", status_code=303)


@ui_router.get("/runs/{run_id}", response_class=HTMLResponse)
async def run_detail(
    run_id: str,
    request: Request,
    banner: str | None = None,
) -> HTMLResponse:
    svc = _get_service(request)
    record = await svc.store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return await _render_workflow(request, svc, record, banner_message=banner)


@ui_router.post("/ui/runs/{run_id}/resume", response_model=None)
async def ui_resume_run(run_id: str, request: Request) -> Response:
    svc = _get_service(request)
    try:
        record = await svc.resume_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if request.headers.get("HX-Request") == "true":
        return await _render_workflow(
            request,
            svc,
            record,
            banner_message=f"Resumed pipeline cleanly through '{record.current_stage}'.",
        )
    return RedirectResponse(url=f"/runs/{run_id}", status_code=303)


@ui_router.post("/ui/runs/{run_id}/questions", response_model=None)
async def ui_save_questions(run_id: str, request: Request) -> Response:
    svc = _get_service(request)
    form = await request.form()
    answers: dict[str, str] = {}
    for key, val in form.items():
        if key.startswith("answer_"):
            answers[key.removeprefix("answer_")] = str(val)
    actor = str(form.get("actor", "consultant"))
    record = await svc.save_question_answers(run_id=run_id, answers=answers, actor=actor)
    if record.run_id != run_id:
        return RedirectResponse(
            f"/runs/{record.run_id}",
            status_code=303,
            headers={"HX-Redirect": f"/runs/{record.run_id}"},
        )
    if request.headers.get("HX-Request") == "true":
        return await _render_workflow(
            request,
            svc,
            record,
            banner_message="Saved clarification answers and synced proposal text.",
        )
    return RedirectResponse(url=f"/runs/{run_id}", status_code=303)


@ui_router.post("/ui/runs/{run_id}/estimate", response_model=None)
async def ui_update_estimate(run_id: str, request: Request) -> Response:
    svc = _get_service(request)
    record = await svc.store.get_run(run_id)
    if record is None or record.estimate is None:
        raise HTTPException(status_code=404, detail=f"Run or estimate not found: {run_id}")

    form = await request.form()
    hourly_rate_usd = float(str(form.get("hourly_rate_usd", record.hourly_rate_usd)))
    risk_buffer_pct = float(str(form.get("risk_buffer_pct", record.risk_buffer_pct)))
    if risk_buffer_pct > 1.0:
        risk_buffer_pct = risk_buffer_pct / 100.0
    actor = str(form.get("actor", "consultant"))

    item_patches: list[EstimateItemPatch] = []
    for item in record.estimate.items:
        req_id = item.req_id
        included = f"included_{req_id}" in form
        low = float(str(form.get(f"low_{req_id}", item.hours_low)))
        likely = float(str(form.get(f"likely_{req_id}", item.hours_likely)))
        high = float(str(form.get(f"high_{req_id}", item.hours_high)))
        item_patches.append(
            EstimateItemPatch(
                req_id=req_id,
                included=included,
                hours_low=low,
                hours_likely=likely,
                hours_high=high,
            )
        )

    updated = await svc.update_estimate(
        run_id=run_id,
        patch=EstimatePatchPayload(
            hourly_rate_usd=hourly_rate_usd,
            risk_buffer_pct=min(0.5, max(0.0, risk_buffer_pct)),
            items=item_patches,
            actor=actor,
        ),
    )
    if updated.run_id != run_id:
        return RedirectResponse(
            f"/runs/{updated.run_id}",
            status_code=303,
            headers={"HX-Redirect": f"/runs/{updated.run_id}"},
        )
    if request.headers.get("HX-Request") == "true":
        return await _render_workflow(
            request,
            svc,
            updated,
            banner_message="Recalculated effort/price totals and re-verified proposal math.",
        )
    return RedirectResponse(url=f"/runs/{run_id}", status_code=303)


@ui_router.post("/ui/runs/{run_id}/status", response_model=None)
async def ui_transition_status(
    run_id: str,
    request: Request,
    target_status: Annotated[ApprovalStatus, Form()],
    actor: Annotated[str, Form()] = "reviewer",
    notes: Annotated[str, Form()] = "",
) -> Response:
    svc = _get_service(request)
    try:
        record = await svc.transition_approval(
            run_id=run_id,
            target_status=target_status,
            actor=actor,
            notes=notes,
        )
        msg = f"Approval status transitioned cleanly to '{record.approval_status}'."
        kind = "success" if record.approval_status == "approved" else "info"
    except InvalidTransitionError as exc:
        existing = await svc.store.get_run(run_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}") from exc
        if request.headers.get("HX-Request") == "true":
            return await _render_workflow(
                request,
                svc,
                existing,
                banner_message=str(exc),
                banner_kind="error",
            )
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if request.headers.get("HX-Request") == "true":
        return await _render_workflow(request, svc, record, banner_message=msg, banner_kind=kind)
    return RedirectResponse(url=f"/runs/{run_id}", status_code=303)


@ui_router.get("/runs/{run_id}/export")
async def ui_export_proposal(run_id: str, request: Request) -> Response:
    svc = _get_service(request)
    try:
        filename, markdown, _ = await svc.export_approved_proposal(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApprovalRequiredError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@ui_router.post("/runs/{run_id}/changes/preview", response_class=HTMLResponse)
async def ui_preview_changes(
    run_id: str,
    request: Request,
    meeting: Annotated[str, Form()],
) -> HTMLResponse:
    from app.scope.changes import suggest

    svc = _get_service(request)
    record = await svc.store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    plan = await suggest(svc, record, meeting)
    return templates.TemplateResponse(
        request,
        "changes.html",
        {"request": request, "run": record, "meeting": meeting, "plan": plan},
    )


@ui_router.post("/runs/{run_id}/changes/apply", response_model=None)
async def ui_apply_changes(
    run_id: str,
    request: Request,
    meeting: Annotated[str, Form()],
    plan_json: Annotated[str, Form()],
    actor: Annotated[str, Form()] = "consultant",
) -> Response:
    from app.scope.changes import MatchPlan, revise

    svc = _get_service(request)
    record = await svc.store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    try:
        plan = MatchPlan.model_validate_json(plan_json)
        updated = await revise(svc, record, meeting, plan, actor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RedirectResponse(url=f"/runs/{updated.run_id}", status_code=303)
