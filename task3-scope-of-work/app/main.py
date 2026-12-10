from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from pydantic import BaseModel

from app.config import get_settings
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing


class HealthPayload(BaseModel):
    """Health status response for Task 3."""

    status: str
    service: str
    version: str
    request_id: str


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Validate startup config, pricing table, and SQLite telemetry DB."""
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    if settings.pricing_path.exists():
        load_pricing(settings.pricing_path)
    logger = LLMCallLogger(settings.llm_log_db_path)
    await logger.init_schema()
    yield


def create_app() -> FastAPI:
    """Create the Task 3 Meeting-to-Scope FastAPI foundation app."""
    settings = get_settings()
    app = FastAPI(
        title="Task 3 Meeting-to-Scope",
        version=settings.service_version,
        lifespan=lifespan,
    )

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

    @app.get("/health", response_model=HealthPayload)
    async def health(request: Request) -> HealthPayload:
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return HealthPayload(
            status="ok",
            service=settings.service_name,
            version=settings.service_version,
            request_id=req_id,
        )

    return app


app = create_app()
