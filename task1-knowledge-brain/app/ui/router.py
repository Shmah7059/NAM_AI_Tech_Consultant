from __future__ import annotations

import base64
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import aiosqlite
from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from markupsafe import escape
from starlette.responses import Response

from app.answer.expert import ExpertTaskStatus, ExpertTaskStore
from app.answer.pipeline import (
    AnswerUpstreamError,
    ImageUploadInput,
    build_degraded_search_result,
)
from app.answer.router import AnswerRoutingMode
from app.api.articles import FreshnessResponseModel, get_freshness
from app.api.deps import ApiUpstreamUnavailableError, build_answer_pipeline
from app.config import Settings, get_settings
from app.crawl.service import sync_knowledge_base
from app.crawl.sync import SyncAlreadyRunningError
from app.memory.embeddings import EmbeddingProvider
from app.memory.index import MemoryIndex

_TEMPLATES = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(((?:https?://|/)[^)\s]+)\)")
_BOLD_RE = re.compile(r"\*\*([^*\n]+)\*\*")


def _safe_render_markdown(markdown_text: str) -> str:
    """Escape untrusted prose first, then format links, bold spans, and lists into safe HTML."""
    escaped = str(escape(markdown_text))
    escaped = _LINK_RE.sub(r'<a href="\2" target="_blank" rel="noopener">\1</a>', escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)

    html_parts: list[str] = []
    in_list = False
    for raw_line in escaped.splitlines():
        line = raw_line.strip()
        if not line:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            continue
        if line.startswith("&gt; "):
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f'<blockquote class="notice-banner">{line[5:]}</blockquote>')
        elif line.startswith("- "):
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{line[2:]}</li>")
        else:
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            html_parts.append(f"<p>{line}</p>")
    if in_list:
        html_parts.append("</ul>")
    return "\n".join(html_parts)


async def _open_expert_count(request: Request) -> int:
    store: ExpertTaskStore = request.app.state.expert_store
    tasks = await store.list_tasks(status="open")
    return len(tasks)


def _is_htmx(request: Request) -> bool:
    return request.headers.get("HX-Request", "").lower() == "true"


def _detect_upload_media_type(
    content_type: str | None,
    filename: str | None,
) -> Literal["image/png", "image/jpeg", "image/webp"] | None:
    ct = (content_type or "").lower().split(";")[0].strip()
    if ct == "image/png":
        return "image/png"
    if ct in ("image/jpeg", "image/jpg"):
        return "image/jpeg"
    if ct == "image/webp":
        return "image/webp"
    if filename:
        lower = filename.lower()
        if lower.endswith(".png"):
            return "image/png"
        if lower.endswith((".jpg", ".jpeg")):
            return "image/jpeg"
        if lower.endswith(".webp"):
            return "image/webp"
    return None


router = APIRouter(tags=["ui"])


async def _freshness_context(request: Request, settings: Settings) -> dict[str, Any]:
    """Load contract-compatible freshness data and UI-only sync failure details."""
    freshness = await get_freshness(request, settings.task1_api_key, settings)
    async with aiosqlite.connect(settings.kb_db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT run_id, COUNT(*) AS failure_count FROM sync_items
            WHERE status = 'failed' GROUP BY run_id
            """
        ) as cursor:
            failure_counts = {
                str(row["run_id"]): int(row["failure_count"]) for row in await cursor.fetchall()
            }
        async with db.execute(
            """
            SELECT run_id, url, COALESCE(error, 'Unknown sync failure') AS error
            FROM sync_items WHERE status = 'failed'
            ORDER BY updated_at DESC LIMIT 25
            """
        ) as cursor:
            failures = [dict(row) for row in await cursor.fetchall()]
        async with db.execute(
            """
            SELECT 1 FROM crawl_runs
            WHERE sitemap_url = ? AND status = 'completed'
              AND target_limit IS NULL AND parsed_count > 0 LIMIT 1
            """,
            (settings.crawl_sitemap_url,),
        ) as cursor:
            full_crawl_exists = await cursor.fetchone() is not None

    return {
        "freshness": freshness,
        "sync_failure_counts": failure_counts,
        "sync_failures": failures,
        "sync_enabled": (
            full_crawl_exists
            and freshness.counts.active_articles >= settings.sync_min_baseline_articles
        ),
        "fixture_llm_active": settings.use_fixture_llm,
    }


def _freshness_panel_response(
    request: Request,
    *,
    freshness: FreshnessResponseModel,
    context: dict[str, Any],
    sync_message: str | None = None,
) -> HTMLResponse:
    """Render the same panel for initial load and after a manual sync."""
    return _TEMPLATES.TemplateResponse(
        request=request,
        name="partials/freshness_panel.html",
        context={**context, "sync_message": sync_message, "freshness": freshness},
    )


@router.get("/", response_class=HTMLResponse)
@router.get("/chat", response_class=HTMLResponse)
async def chat_page(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    open_cnt = await _open_expert_count(request)
    return _TEMPLATES.TemplateResponse(
        request=request,
        name="chat.html",
        context={
            "active_tab": "chat",
            "open_expert_count": open_cnt,
            "fixture_llm_active": settings.use_fixture_llm,
            "selected_mode": settings.answer_mode,
            "initial_question": "",
            "initial_conversation_id": "",
            "result": None,
            "error_message": None,
        },
    )


@router.get("/freshness", response_class=HTMLResponse)
async def freshness_page(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    context = await _freshness_context(request, settings)
    return _TEMPLATES.TemplateResponse(
        request=request,
        name="freshness.html",
        context={
            "active_tab": "freshness",
            "open_expert_count": await _open_expert_count(request),
            **context,
        },
    )


@router.post("/ui/sync", response_class=HTMLResponse)
async def run_manual_sync(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> HTMLResponse:
    embedder: EmbeddingProvider = request.app.state.embedder
    sync_message: str
    try:
        outcome = await sync_knowledge_base(settings, embedder=embedder)
        sync_message = (
            f"Sync {outcome.status}: {outcome.added} added, {outcome.updated} updated, "
            f"{outcome.removed} removed, {outcome.failed} failed. {outcome.notes}"
        )
    except SyncAlreadyRunningError:
        sync_message = (
            "A Knowledge Base sync is already running. Refresh this page to see its result."
        )
    except Exception as exc:
        sync_message = (
            f"Sync could not complete ({type(exc).__name__}). "
            "Existing Knowledge Base content was preserved."
        )
    context = await _freshness_context(request, settings)
    freshness = context.pop("freshness")
    assert isinstance(freshness, FreshnessResponseModel)
    return _freshness_panel_response(
        request,
        freshness=freshness,
        context=context,
        sync_message=sync_message,
    )


async def _handle_chat_ask(
    *,
    request: Request,
    settings: Settings,
    question: str,
    conversation_id: str,
    routing_mode: str,
    screenshot: UploadFile | None,
) -> Response:
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    clean_q = question.strip()
    mode: AnswerRoutingMode = (
        "fast"
        if routing_mode == "fast"
        else ("balanced" if routing_mode == "balanced" else "routed")
    )

    upload_input: ImageUploadInput | None = None
    error_message: str | None = None
    if screenshot is not None and screenshot.filename:
        raw_bytes = await screenshot.read()
        if raw_bytes:
            media_type = _detect_upload_media_type(screenshot.content_type, screenshot.filename)
            if media_type is None:
                error_message = "Unsupported screenshot format; upload PNG, JPEG, or WebP."
            elif len(raw_bytes) > 5 * 1024 * 1024:
                error_message = "Uploaded screenshot exceeds 5 MB limit."
            else:
                upload_input = ImageUploadInput(
                    media_type=media_type,
                    data_base64=base64.b64encode(raw_bytes).decode("ascii"),
                    filename=screenshot.filename,
                )

    result = None
    rendered_html = ""
    if error_message is None:
        if not clean_q:
            error_message = "Please enter a question before submitting."
        else:
            try:
                pipeline = build_answer_pipeline(request, settings)
                result = await pipeline.ask(
                    question=clean_q,
                    image=upload_input,
                    conversation_id=conversation_id.strip() or None,
                    routing_mode=mode,
                    run_id=f"ui-ask-{req_id}",
                )
                rendered_html = _safe_render_markdown(result.answer_markdown)
            except ApiUpstreamUnavailableError as exc:
                memory_index: MemoryIndex = request.app.state.memory_index
                embedder: EmbeddingProvider = request.app.state.embedder
                expert_store: ExpertTaskStore = request.app.state.expert_store
                q_vec = (
                    await embedder.embed_query(clean_q)
                    if settings.retrieval_default_mode in ("hybrid", "dense")
                    else None
                )
                hits = await memory_index.search(
                    query=clean_q,
                    query_vector=q_vec,
                    top_k=settings.answer_top_k,
                    mode=settings.retrieval_default_mode,
                    embedding_model=embedder.model_name,
                )
                result = await build_degraded_search_result(
                    question=clean_q,
                    hits=hits,
                    memory_index=memory_index,
                    expert_store=expert_store,
                    err_label=type(exc).__name__,
                    conversation_id=conversation_id.strip() or None,
                    create_expert_task=False,
                )
                rendered_html = _safe_render_markdown(result.answer_markdown)
            except (AnswerUpstreamError, ValueError) as exc:
                error_message = str(exc)

    if _is_htmx(request):
        if result is not None:
            return _TEMPLATES.TemplateResponse(
                request=request,
                name="partials/chat_result.html",
                context={
                    "result": result,
                    "rendered_answer_html": rendered_html,
                    "asked_question": clean_q,
                    "conversation_id": conversation_id.strip() or None,
                    "request_id": req_id,
                },
            )
        return HTMLResponse(
            content=f'<div class="card"><span class="badge badge-unknown">Error</span>'
            f"<p>{escape(error_message or 'Request failed')}</p></div>",
            status_code=400 if error_message else 500,
        )

    open_cnt = await _open_expert_count(request)
    return _TEMPLATES.TemplateResponse(
        request=request,
        name="chat.html",
        context={
            "active_tab": "chat",
            "open_expert_count": open_cnt,
            "fixture_llm_active": settings.use_fixture_llm,
            "selected_mode": mode,
            "initial_question": clean_q,
            "initial_conversation_id": conversation_id.strip(),
            "result": result,
            "rendered_answer_html": rendered_html,
            "asked_question": clean_q,
            "conversation_id": conversation_id.strip() or None,
            "request_id": req_id,
            "error_message": error_message,
        },
    )


@router.post("/ui/ask", response_class=HTMLResponse)
async def ui_ask_post(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    question: Annotated[str, Form()] = "",
    conversation_id: Annotated[str, Form()] = "",
    routing_mode: Annotated[str, Form()] = "routed",
    screenshot: Annotated[UploadFile | None, File()] = None,
) -> Response:
    return await _handle_chat_ask(
        request=request,
        settings=settings,
        question=question,
        conversation_id=conversation_id,
        routing_mode=routing_mode,
        screenshot=screenshot,
    )


@router.post("/chat", response_class=HTMLResponse)
async def chat_form_post(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    question: Annotated[str, Form()] = "",
    conversation_id: Annotated[str, Form()] = "",
    routing_mode: Annotated[str, Form()] = "routed",
    screenshot: Annotated[UploadFile | None, File()] = None,
) -> Response:
    return await _handle_chat_ask(
        request=request,
        settings=settings,
        question=question,
        conversation_id=conversation_id,
        routing_mode=routing_mode,
        screenshot=screenshot,
    )


@router.post("/ui/feedback", response_class=HTMLResponse)
async def ui_feedback_post(
    request: Request,
    question: Annotated[str, Form()],
    rating: Annotated[Literal["helpful", "not_helpful"], Form()],
    request_id: Annotated[str, Form()] = "",
    conversation_id: Annotated[str, Form()] = "",
) -> HTMLResponse:
    store: ExpertTaskStore = request.app.state.expert_store
    saved = await store.save_feedback(
        question=question,
        rating=rating,
        conversation_id=conversation_id.strip() or None,
        request_id=request_id.strip() or None,
    )
    return _TEMPLATES.TemplateResponse(
        request=request,
        name="partials/feedback_saved.html",
        context={"feedback": saved},
    )


@router.get("/expert", response_class=HTMLResponse)
async def expert_queue_page(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    status: Annotated[ExpertTaskStatus | None, Query()] = None,
) -> HTMLResponse:
    store: ExpertTaskStore = request.app.state.expert_store
    all_tasks = await store.list_tasks()
    filtered = [t for t in all_tasks if status is None or t.status == status]
    open_cnt = sum(1 for t in all_tasks if t.status == "open")
    return _TEMPLATES.TemplateResponse(
        request=request,
        name="expert.html",
        context={
            "active_tab": "expert",
            "open_expert_count": open_cnt,
            "fixture_llm_active": settings.use_fixture_llm,
            "tasks": filtered,
            "all_count": len(all_tasks),
            "status_filter": status,
        },
    )


@router.post("/ui/expert/{task_id}/answer", response_class=HTMLResponse)
async def ui_expert_answer_post(
    task_id: str,
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    author: Annotated[str, Form()],
    answer_markdown: Annotated[str, Form()],
) -> Response:
    store: ExpertTaskStore = request.app.state.expert_store
    index: MemoryIndex = request.app.state.memory_index
    embedder: EmbeddingProvider = request.app.state.embedder
    result = await store.answer_and_publish(
        task_id=task_id,
        answer_markdown=answer_markdown,
        author=author,
        publish_to_memory=True,
        memory_index=index,
        embedder=embedder,
        base_url=settings.task1_base_url,
    )
    if result is None:
        return HTMLResponse(
            content=f"<p>Expert task {escape(task_id)} not found.</p>", status_code=404
        )

    if _is_htmx(request):
        return _TEMPLATES.TemplateResponse(
            request=request,
            name="partials/expert_task_card.html",
            context={"task": result.task},
        )
    return RedirectResponse(url=f"/expert#task-{task_id}", status_code=303)


@router.get("/ui/images/{image_id}", response_model=None)
async def serve_kb_image(
    image_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Safely serve downloaded SHA-256 content images for Chat source thumbnails."""
    clean_sha = image_id.lower().strip()
    if not _SHA256_RE.match(clean_sha) or not settings.kb_db_path.exists():
        return HTMLResponse(content="Image not found", status_code=404)

    async with aiosqlite.connect(settings.kb_db_path) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT file_path FROM images WHERE sha256 = ? AND status = 'saved' LIMIT 1",
            (clean_sha,),
        ) as cursor:
            row = await cursor.fetchone()

    if row is None or not row["file_path"]:
        return HTMLResponse(content="Image not found", status_code=404)
    img_path = Path(str(row["file_path"])).resolve()
    if not img_path.is_file():
        return HTMLResponse(content="Image file missing on disk", status_code=404)

    suffix = img_path.suffix.lower()
    media_type = "image/png"
    if suffix in (".jpg", ".jpeg"):
        media_type = "image/jpeg"
    elif suffix == ".webp":
        media_type = "image/webp"
    elif suffix == ".gif":
        media_type = "image/gif"
    return FileResponse(path=img_path, media_type=media_type)
