from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app.answer.expert import ExpertTaskModel, ExpertTaskStatus, ExpertTaskStore
from app.api.deps import ApiNotFoundError, require_api_key
from app.config import Settings, get_settings
from app.memory.embeddings import EmbeddingProvider
from app.memory.index import MemoryIndex, SearchHit


class CreateExpertTaskRequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    conversation_id: str | None = None
    source: str = "api"
    retrieved_snapshot: list[SearchHit] = Field(default_factory=list)


class ExpertTaskListResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[ExpertTaskModel]
    total: int = Field(ge=0)
    request_id: str


class ExpertTaskResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: ExpertTaskModel
    request_id: str


class AnswerExpertTaskRequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_markdown: str = Field(min_length=1)
    author: str = Field(min_length=1)
    publish_to_memory: bool = True


class AnswerExpertTaskResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: ExpertTaskModel
    published_chunk_id: str | None
    request_id: str


router = APIRouter(prefix="/v1", tags=["expert"])


@router.get("/expert-tasks", response_model=ExpertTaskListResponseModel)
async def list_expert_tasks(
    request: Request,
    _api_key: Annotated[str, Depends(require_api_key)],
    status: Annotated[ExpertTaskStatus | None, Query()] = None,
) -> ExpertTaskListResponseModel:
    """List open, answered, or needs_review human-expert tasks."""
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    store: ExpertTaskStore = request.app.state.expert_store
    items = await store.list_tasks(status=status)
    return ExpertTaskListResponseModel(tasks=items, total=len(items), request_id=req_id)


@router.post("/expert-tasks", response_model=ExpertTaskResponseModel, status_code=201)
async def create_expert_task(
    payload: CreateExpertTaskRequestModel,
    request: Request,
    _api_key: Annotated[str, Depends(require_api_key)],
) -> ExpertTaskResponseModel:
    """Create a new human-expert review task."""
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    store: ExpertTaskStore = request.app.state.expert_store
    created = await store.create_task(
        question=payload.question,
        conversation_id=payload.conversation_id,
        source=payload.source,
        retrieved_snapshot=payload.retrieved_snapshot,
    )
    return ExpertTaskResponseModel(task=created, request_id=req_id)


@router.get("/expert-tasks/{task_id}", response_model=ExpertTaskResponseModel)
async def get_expert_task(
    task_id: str,
    request: Request,
    _api_key: Annotated[str, Depends(require_api_key)],
) -> ExpertTaskResponseModel:
    """Fetch a single human-expert review task by ID."""
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    store: ExpertTaskStore = request.app.state.expert_store
    task = await store.get_task(task_id)
    if task is None:
        raise ApiNotFoundError(f"Expert task '{task_id}' not found.")
    return ExpertTaskResponseModel(task=task, request_id=req_id)


@router.post("/expert-tasks/{task_id}/answer", response_model=AnswerExpertTaskResponseModel)
async def answer_expert_task(
    task_id: str,
    payload: AnswerExpertTaskRequestModel,
    request: Request,
    _api_key: Annotated[str, Depends(require_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AnswerExpertTaskResponseModel:
    """Submit an expert answer and index it immediately when publish_to_memory=true."""
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    store: ExpertTaskStore = request.app.state.expert_store
    index: MemoryIndex = request.app.state.memory_index
    embedder: EmbeddingProvider = request.app.state.embedder
    result = await store.answer_and_publish(
        task_id=task_id,
        answer_markdown=payload.answer_markdown,
        author=payload.author,
        publish_to_memory=payload.publish_to_memory,
        memory_index=index,
        embedder=embedder,
        base_url=settings.task1_base_url,
    )
    if result is None:
        raise ApiNotFoundError(f"Expert task '{task_id}' not found.")
    return AnswerExpertTaskResponseModel(
        task=result.task,
        published_chunk_id=result.published_chunk_id,
        request_id=req_id,
    )
