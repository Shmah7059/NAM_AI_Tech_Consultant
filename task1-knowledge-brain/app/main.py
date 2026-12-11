from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.answer.expert import ExpertTaskStore
from app.answer.pipeline import AnswerUpstreamError
from app.api.articles import router as articles_router
from app.api.ask import router as ask_router
from app.api.deps import (
    ApiNotFoundError,
    ApiRateLimitedError,
    ApiUnauthorizedError,
    ApiUpstreamUnavailableError,
    SlidingWindowRateLimiter,
)
from app.api.expert import router as expert_router
from app.api.search import router as search_router
from app.config import get_settings
from app.crawl.db import CrawlDatabase
from app.crawl.scheduler import DailySyncScheduler
from app.crawl.service import sync_knowledge_base
from app.memory.embeddings import EmbeddingProvider, FastEmbedProvider
from app.memory.index import MemoryIndex
from app.memory.rerank import AnthropicRerankClient, OptionalReranker
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard, SpendLimitExceededError
from app.ui.router import router as ui_router


class HealthPayload(BaseModel):
    """Contract-compatible health status payload."""

    status: str
    service: str
    version: str
    kb_snapshot_at: str | None
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Validate startup config, pricing table, SQLite stores, and retrieval index."""
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    pricing = load_pricing(settings.pricing_path) if settings.pricing_path.exists() else None
    app.state.pricing = pricing

    logger = LLMCallLogger(settings.llm_log_db_path)
    await logger.init_schema()
    app.state.llm_logger = logger

    await CrawlDatabase(settings.kb_db_path).init_schema()
    memory_index = MemoryIndex(settings.kb_db_path)
    await memory_index.init_schema()
    app.state.memory_index = memory_index

    expert_store = ExpertTaskStore(settings.kb_db_path)
    await expert_store.init_schema()
    app.state.expert_store = expert_store

    prompt_registry = PromptRegistry(settings.prompts_dir)
    app.state.prompt_registry = prompt_registry

    if getattr(app.state, "rate_limiter", None) is None:
        app.state.rate_limiter = SlidingWindowRateLimiter(
            max_requests_per_min=settings.api_rate_limit_per_min
        )

    created_embedder = False
    if getattr(app.state, "embedder", None) is None:
        embedder: EmbeddingProvider = FastEmbedProvider(
            model_name=settings.embedding_model,
            cache_dir=settings.fastembed_cache_dir,
        )
        app.state.embedder = embedder
        created_embedder = True

    if getattr(app.state, "reranker", None) is None and pricing is not None:
        rerank_client = (
            AnthropicRerankClient(api_key=settings.anthropic_api_key)
            if (settings.enable_rerank and settings.anthropic_api_key.strip())
            else None
        )
        app.state.reranker = OptionalReranker(
            enabled=settings.enable_rerank,
            client=rerank_client,
            pricing=pricing,
            usd_inr=settings.usd_inr,
            llm_logger=logger,
            spend_guard=SpendGuard(logger=logger, max_spend_inr=settings.max_spend_inr),
            prompt_registry=prompt_registry,
            model=settings.model_fast,
        )

    async def sync_once() -> object:
        return await sync_knowledge_base(settings, embedder=app.state.embedder)

    scheduler = DailySyncScheduler(interval_s=settings.daily_sync_interval_s, sync_fn=sync_once)
    if settings.enable_daily_sync:
        scheduler.start()
    try:
        yield
    finally:
        await scheduler.stop()
        if created_embedder and isinstance(app.state.embedder, FastEmbedProvider):
            app.state.embedder.close()


def _error_json(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    details: dict[str, object] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    headers = {"X-Request-ID": request_id}
    if extra_headers:
        headers.update(extra_headers)
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id,
                "details": details,
            }
        },
        headers=headers,
    )


def create_app() -> FastAPI:
    """Create the Task 1 Knowledge Brain FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="Task 1 Knowledge Brain",
        version=settings.service_version,
        description="Knowledge Brain API, Jinja2+HTMX Chat UI, and Expert Review Queue.",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    static_dir = Path(__file__).resolve().parent / "ui" / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.middleware("http")
    async def attach_request_id(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(ApiUnauthorizedError)
    async def unauthorized_handler(request: Request, exc: ApiUnauthorizedError) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
        return _error_json(
            status_code=401,
            code="unauthorized",
            message=str(exc),
            request_id=req_id,
        )

    @app.exception_handler(ApiNotFoundError)
    async def not_found_handler(request: Request, exc: ApiNotFoundError) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
        return _error_json(
            status_code=404,
            code="not_found",
            message=str(exc),
            request_id=req_id,
        )

    @app.exception_handler(ApiRateLimitedError)
    async def rate_limited_handler(request: Request, exc: ApiRateLimitedError) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
        return _error_json(
            status_code=429,
            code="rate_limited",
            message=str(exc),
            request_id=req_id,
            extra_headers={"Retry-After": str(exc.retry_after_s)},
        )

    @app.exception_handler(SpendLimitExceededError)
    async def budget_exceeded_handler(
        request: Request, exc: SpendLimitExceededError
    ) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
        return _error_json(
            status_code=429,
            code="budget_exceeded",
            message=str(exc),
            request_id=req_id,
        )

    @app.exception_handler(ApiUpstreamUnavailableError)
    @app.exception_handler(AnswerUpstreamError)
    async def upstream_unavailable_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
        return _error_json(
            status_code=503,
            code="upstream_unavailable",
            message=str(exc),
            request_id=req_id,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
        return _error_json(
            status_code=422,
            code="validation_error",
            message="Request payload failed validation.",
            request_id=req_id,
            details={"errors": exc.errors()},
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
        return _error_json(
            status_code=422,
            code="validation_error",
            message=str(exc),
            request_id=req_id,
        )

    @app.get("/health", response_model=HealthPayload)
    async def health(request: Request) -> HealthPayload:
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        index: MemoryIndex | None = getattr(request.app.state, "memory_index", None)
        snap = (
            await index.get_latest_snapshot_at()
            if index is not None and await index.count_chunks() > 0
            else None
        )
        return HealthPayload(
            status="ok",
            service=settings.service_name,
            version=settings.service_version,
            kb_snapshot_at=snap,
            request_id=req_id,
        )

    @app.get("/v1/health", response_model=HealthPayload)
    async def v1_health(request: Request) -> HealthPayload:
        return await health(request)

    app.include_router(ask_router)
    app.include_router(search_router)
    app.include_router(articles_router)
    app.include_router(expert_router)
    app.include_router(ui_router)
    return app


app = create_app()
