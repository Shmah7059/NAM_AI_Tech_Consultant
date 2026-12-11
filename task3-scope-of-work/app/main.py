from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.api.routes import api_router
from app.config import Settings, get_settings
from app.plumbing.pricing import load_pricing
from app.scope.llm_client import ScopeLLMClient
from app.scope.service import ScopeService
from app.scope.task1_client import Task1Client
from app.ui.router import ui_router


class HealthPayload(BaseModel):
    """Health status response for Task 3."""

    status: str
    service: str
    version: str
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Validate startup config, pricing table, and initialize SQLite stores."""
    service: ScopeService = app.state.scope_service
    if service.settings.pricing_path.exists():
        load_pricing(service.settings.pricing_path)
    await service.startup()
    try:
        yield
    finally:
        await service.shutdown()


def create_app(
    settings: Settings | None = None,
    *,
    task1_client: Task1Client | None = None,
    llm_client: ScopeLLMClient | None = None,
) -> FastAPI:
    """Create the Task 3 Meeting-to-Scope FastAPI application."""
    resolved = settings or get_settings()
    app = FastAPI(
        title="Task 3 Meeting-to-Scope",
        version=resolved.service_version,
        lifespan=lifespan,
    )
    app.state.scope_service = ScopeService(
        resolved,
        task1_client=task1_client,
        llm_client=llm_client,
    )

    static_dir = Path(__file__).resolve().parent / "ui" / "static"
    if static_dir.exists():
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

    @app.get("/health", response_model=HealthPayload)
    async def health(request: Request) -> HealthPayload:
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return HealthPayload(
            status="ok",
            service=resolved.service_name,
            version=resolved.service_version,
            request_id=req_id,
        )

    app.include_router(api_router)
    app.include_router(ui_router)
    return app


app = create_app()
