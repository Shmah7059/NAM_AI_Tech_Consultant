from __future__ import annotations

import base64
import re
import uuid
from pathlib import Path
from typing import Annotated, Literal

import aiosqlite
from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from markupsafe import escape
from starlette.responses import Response

from app.answer.expert import ExpertTaskStatus, ExpertTaskStore
from app.answer.pipeline import AnswerUpstreamError, ImageUploadInput
from app.answer.router import AnswerRoutingMode
from app.api.deps import ApiUpstreamUnavailableError, build_answer_pipeline
from app.config import Settings, get_settings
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
        if line.startswith("- "):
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
            except (ApiUpstreamUnavailableError, AnswerUpstreamError, ValueError) as exc:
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
