from __future__ import annotations

import os
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


def _mock_api_key() -> str:
    return os.environ.get("TASK1_API_KEY", "dev-task1-api-key")


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    details: dict[str, object] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    kb_snapshot_at: str | None
    request_id: str


class ImageUpload(BaseModel):
    media_type: str
    data_base64: str
    filename: str | None = None


class Citation(BaseModel):
    article_id: str
    title: str
    url: str
    snippet: str
    image_ids: list[str]
    chunk_id: str | None = None
    source: str = "kb"


class UsageTokens(BaseModel):
    input: int
    output: int
    total: int


class Usage(BaseModel):
    tokens: UsageTokens
    cost_inr: float
    latency_ms: float


class ImageRef(BaseModel):
    image_id: str
    article_id: str
    url: str
    caption: str
    alt_text: str
    position: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    image: ImageUpload | None = None
    conversation_id: str | None = None


class AskResponse(BaseModel):
    answer_markdown: str
    status: str
    confidence: float
    citations: list[Citation]
    images: list[ImageRef]
    expert_task_id: str | None
    expert_verified: bool = False
    model_used: str
    kb_snapshot_at: str
    usage: Usage
    request_id: str


class SearchFilters(BaseModel):
    category: str | None = None
    folder: str | None = None
    type: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    filters: SearchFilters | None = None


class SearchPassage(BaseModel):
    chunk_id: str
    article_id: str
    title: str
    url: str
    category: str
    folder: str
    chunk_type: str
    score: float
    snippet: str
    text: str
    image_ids: list[str]
    image_url: str | None = None
    article_hash: str | None = None


class SearchResponse(BaseModel):
    query: str
    passages: list[SearchPassage]
    total: int
    kb_snapshot_at: str
    request_id: str


class ArticleResponse(BaseModel):
    article_id: str
    title: str
    url: str
    category: str
    folder: str
    status: str
    updated_at: str | None
    content_hash: str
    markdown: str
    breadcrumbs: list[str]
    images: list[ImageRef]
    request_id: str


class SyncRunSummary(BaseModel):
    run_id: str
    started_at: str
    finished_at: str | None
    added: int
    updated: int
    removed: int
    status: str
    notes: str | None = None


class FailedPageSummary(BaseModel):
    url: str
    error: str
    attempts: int
    updated_at: str


class FreshnessCounts(BaseModel):
    active_articles: int
    removed_articles: int
    failed_pages: int
    images: int
    chunks: int


class FreshnessResponse(BaseModel):
    kb_snapshot_at: str | None
    last_sync_at: str | None
    last_sync_status: str
    counts: FreshnessCounts
    last_run: SyncRunSummary | None
    history: list[SyncRunSummary]
    failed_pages: list[FailedPageSummary]
    request_id: str


class ExpertTask(BaseModel):
    task_id: str
    question: str
    status: str
    conversation_id: str | None = None
    source: str = "chat"
    retrieved_snapshot: list[SearchPassage] = Field(default_factory=list)
    answer_markdown: str | None = None
    author: str | None = None
    published_chunk_id: str | None = None
    created_at: str
    updated_at: str


class CreateExpertTaskRequest(BaseModel):
    question: str = Field(min_length=1)
    conversation_id: str | None = None
    source: str = "api"
    retrieved_snapshot: list[SearchPassage] = Field(default_factory=list)


class ExpertTaskListResponse(BaseModel):
    tasks: list[ExpertTask]
    total: int
    request_id: str


class ExpertTaskResponse(BaseModel):
    task: ExpertTask
    request_id: str


class AnswerExpertTaskRequest(BaseModel):
    answer_markdown: str = Field(min_length=1)
    author: str = Field(min_length=1)
    publish_to_memory: bool = True


class AnswerExpertTaskResponse(BaseModel):
    task: ExpertTask
    published_chunk_id: str | None
    request_id: str


_SNAPSHOT_AT = "2026-12-10T00:00:00Z"

_SAMPLE_IMAGE = ImageRef(
    image_id="img-search-settings-01",
    article_id="art-search-settings",
    url="https://example.invalid/mock/images/search-settings.png",
    caption="General Settings screen highlighting Search Behavior toggle.",
    alt_text="Search Behavior settings screenshot",
    position="Configuring Search Results > paragraph 2",
)

_SAMPLE_PASSAGE = SearchPassage(
    chunk_id="chunk-art-search-settings-01",
    article_id="art-search-settings",
    title="How to Configure Member Search Behavior",
    url="https://example.invalid/support/articles/search-behavior",
    category="General Settings",
    folder="Search Configuration",
    chunk_type="text",
    score=0.94,
    snippet="Open Settings > General Settings > Search Settings to toggle strict keyword matching.",
    text=(
        "To configure member search behavior, navigate to Settings > General Settings > "
        "Search Settings and enable the exact match option."
    ),
    image_ids=["img-search-settings-01"],
    image_url=None,
    article_hash="sha256:mock-article-hash-01",
)

_SAMPLE_ARTICLE = ArticleResponse(
    article_id="art-search-settings",
    title="How to Configure Member Search Behavior",
    url="https://example.invalid/support/articles/search-behavior",
    category="General Settings",
    folder="Search Configuration",
    status="active",
    updated_at="2026-12-09T12:00:00Z",
    content_hash="sha256:mock-article-hash-01",
    markdown=(
        "# How to Configure Member Search Behavior\n\n"
        "1. Open **Settings > General Settings**."
    ),
    breadcrumbs=["Home", "General Settings", "Search Configuration"],
    images=[_SAMPLE_IMAGE],
    request_id="placeholder",
)


class _ApiUnauthorized(Exception):
    pass


def _error_response(
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: dict[str, object] | None = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorBody(code=code, message=message, request_id=request_id, details=details)
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(),
        headers={"X-Request-ID": request_id},
    )


def create_mock_app() -> FastAPI:
    """Create the deterministic contract-compliant Task 1 Mock Server."""
    app = FastAPI(title="Task 1 Mock KB Server", version="1.0.0")

    expert_tasks: dict[str, ExpertTask] = {
        "exp-001": ExpertTask(
            task_id="exp-001",
            question="Can custom webhooks trigger on cancelled member invoices?",
            status="open",
            conversation_id="conv-mock-1",
            source="chat",
            retrieved_snapshot=[_SAMPLE_PASSAGE],
            answer_markdown=None,
            author=None,
            published_chunk_id=None,
            created_at="2026-12-10T10:00:00Z",
            updated_at="2026-12-10T10:00:00Z",
        )
    }

    @app.middleware("http")
    async def request_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(_ApiUnauthorized)
    async def unauthorized_handler(request: Request, _exc: _ApiUnauthorized) -> JSONResponse:
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return _error_response(
            401,
            "unauthorized",
            "Missing or invalid X-API-Key header.",
            req_id,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return _error_response(
            422,
            "validation_error",
            "Request body or query parameters failed validation.",
            req_id,
            details={"errors": exc.errors()},
        )

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> str:
        expected = _mock_api_key()
        if not x_api_key or x_api_key != expected:
            raise _ApiUnauthorized()
        return x_api_key

    def _req_id(request: Request) -> str:
        return str(getattr(request.state, "request_id", str(uuid.uuid4())))

    @app.get("/health", response_model=HealthResponse)
    async def root_health(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="task1-mock-kb",
            version="1.0.0",
            kb_snapshot_at=_SNAPSHOT_AT,
            request_id=_req_id(request),
        )

    @app.get("/v1/health", response_model=HealthResponse)
    async def v1_health(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="task1-mock-kb",
            version="1.0.0",
            kb_snapshot_at=_SNAPSHOT_AT,
            request_id=_req_id(request),
        )

    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(
        payload: AskRequest,
        request: Request,
        _api_key: str = Depends(require_api_key),
    ) -> AskResponse:
        req_id = _req_id(request)
        lowered = payload.question.lower()
        # Deterministic unknown response branch so Task 2/3 can test unknown + expert flows early.
        if "unknown" in lowered or "unanswerable" in lowered or "teleport" in lowered:
            return AskResponse(
                answer_markdown=(
                    "I could not find verified documentation covering this request in the "
                    "mock knowledge base."
                ),
                status="unknown",
                confidence=0.18,
                citations=[
                    Citation(
                        article_id=_SAMPLE_PASSAGE.article_id,
                        title=_SAMPLE_PASSAGE.title,
                        url=_SAMPLE_PASSAGE.url,
                        snippet=_SAMPLE_PASSAGE.snippet,
                        image_ids=_SAMPLE_PASSAGE.image_ids,
                        chunk_id=_SAMPLE_PASSAGE.chunk_id,
                        source="kb",
                    )
                ],
                images=[],
                expert_task_id="exp-001",
                expert_verified=False,
                model_used="claude-haiku-5-5",
                kb_snapshot_at=_SNAPSHOT_AT,
                usage=Usage(
                    tokens=UsageTokens(input=180, output=42, total=222),
                    cost_inr=0.003315,
                    latency_ms=42.0,
                ),
                request_id=req_id,
            )

        return AskResponse(
            answer_markdown=(
                "You can adjust member search behavior under **Settings > General Settings > "
                "Search Settings**."
            ),
            status="answered",
            confidence=0.92,
            citations=[
                Citation(
                    article_id=_SAMPLE_PASSAGE.article_id,
                    title=_SAMPLE_PASSAGE.title,
                    url=_SAMPLE_PASSAGE.url,
                    snippet=_SAMPLE_PASSAGE.snippet,
                    image_ids=_SAMPLE_PASSAGE.image_ids,
                    chunk_id=_SAMPLE_PASSAGE.chunk_id,
                    source="kb",
                )
            ],
            images=[_SAMPLE_IMAGE],
            expert_task_id=None,
            expert_verified=False,
            model_used="claude-haiku-5-5",
            kb_snapshot_at=_SNAPSHOT_AT,
            usage=Usage(
                tokens=UsageTokens(input=240, output=60, total=300),
                cost_inr=0.00459,
                latency_ms=35.5,
            ),
            request_id=req_id,
        )

    @app.post("/v1/search", response_model=SearchResponse)
    async def search(
        payload: SearchRequest,
        request: Request,
        _api_key: str = Depends(require_api_key),
    ) -> SearchResponse:
        passages = [_SAMPLE_PASSAGE]
        if payload.filters and payload.filters.category:
            passages = [
                p for p in passages if p.category.lower() == payload.filters.category.lower()
            ]
        return SearchResponse(
            query=payload.query,
            passages=passages[: payload.top_k],
            total=len(passages),
            kb_snapshot_at=_SNAPSHOT_AT,
            request_id=_req_id(request),
        )

    @app.get("/v1/articles/{article_id}", response_model=ArticleResponse)
    async def get_article(
        article_id: str,
        request: Request,
        _api_key: str = Depends(require_api_key),
    ) -> ArticleResponse | JSONResponse:
        req_id = _req_id(request)
        if article_id != _SAMPLE_ARTICLE.article_id:
            return _error_response(404, "not_found", f"Article '{article_id}' not found.", req_id)
        return _SAMPLE_ARTICLE.model_copy(update={"request_id": req_id})

    @app.get("/v1/freshness", response_model=FreshnessResponse)
    async def get_freshness(
        request: Request,
        _api_key: str = Depends(require_api_key),
    ) -> FreshnessResponse:
        run = SyncRunSummary(
            run_id="mock-sync-001",
            started_at="2026-12-10T00:00:00Z",
            finished_at="2026-12-10T00:00:12Z",
            added=1,
            updated=0,
            removed=0,
            status="healthy",
            notes="Deterministic mock KB snapshot.",
        )
        return FreshnessResponse(
            kb_snapshot_at=_SNAPSHOT_AT,
            last_sync_at="2026-12-10T00:00:12Z",
            last_sync_status="healthy",
            counts=FreshnessCounts(
                active_articles=1,
                removed_articles=0,
                failed_pages=0,
                images=1,
                chunks=1,
            ),
            last_run=run,
            history=[run],
            failed_pages=[],
            request_id=_req_id(request),
        )

    @app.get("/v1/expert-tasks", response_model=ExpertTaskListResponse)
    async def list_expert_tasks(
        request: Request,
        status: str | None = Query(default=None),
        _api_key: str = Depends(require_api_key),
    ) -> ExpertTaskListResponse:
        items = list(expert_tasks.values())
        if status is not None:
            items = [t for t in items if t.status == status]
        return ExpertTaskListResponse(
            tasks=items,
            total=len(items),
            request_id=_req_id(request),
        )

    @app.post("/v1/expert-tasks", response_model=ExpertTaskResponse, status_code=201)
    async def create_expert_task(
        payload: CreateExpertTaskRequest,
        request: Request,
        _api_key: str = Depends(require_api_key),
    ) -> ExpertTaskResponse:
        now = datetime.now(tz=UTC).isoformat()
        task_id = f"exp-{len(expert_tasks) + 1:03d}"
        created = ExpertTask(
            task_id=task_id,
            question=payload.question,
            status="open",
            conversation_id=payload.conversation_id,
            source=payload.source,
            retrieved_snapshot=payload.retrieved_snapshot,
            answer_markdown=None,
            author=None,
            published_chunk_id=None,
            created_at=now,
            updated_at=now,
        )
        expert_tasks[task_id] = created
        return ExpertTaskResponse(task=created, request_id=_req_id(request))

    @app.get("/v1/expert-tasks/{task_id}", response_model=ExpertTaskResponse)
    async def get_expert_task(
        task_id: str,
        request: Request,
        _api_key: str = Depends(require_api_key),
    ) -> ExpertTaskResponse | JSONResponse:
        req_id = _req_id(request)
        task = expert_tasks.get(task_id)
        if task is None:
            return _error_response(404, "not_found", f"Expert task '{task_id}' not found.", req_id)
        return ExpertTaskResponse(task=task, request_id=req_id)

    @app.post("/v1/expert-tasks/{task_id}/answer", response_model=AnswerExpertTaskResponse)
    async def answer_expert_task(
        task_id: str,
        payload: AnswerExpertTaskRequest,
        request: Request,
        _api_key: str = Depends(require_api_key),
    ) -> AnswerExpertTaskResponse | JSONResponse:
        req_id = _req_id(request)
        task = expert_tasks.get(task_id)
        if task is None:
            return _error_response(404, "not_found", f"Expert task '{task_id}' not found.", req_id)
        now = datetime.now(tz=UTC).isoformat()
        chunk_id = f"chunk-expert-{task_id}" if payload.publish_to_memory else None
        updated = task.model_copy(
            update={
                "status": "answered",
                "answer_markdown": payload.answer_markdown,
                "author": payload.author,
                "published_chunk_id": chunk_id,
                "updated_at": now,
            }
        )
        expert_tasks[task_id] = updated
        return AnswerExpertTaskResponse(
            task=updated,
            published_chunk_id=chunk_id,
            request_id=req_id,
        )

    return app


app = create_mock_app()
