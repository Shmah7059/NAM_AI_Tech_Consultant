from __future__ import annotations

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from app.answer.pipeline import ImageUploadInput, VerifiedCitation, VerifiedImageRef
from app.api.deps import build_answer_pipeline, require_api_key
from app.config import Settings, get_settings


class UsageTokensModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: int = Field(ge=0)
    output: int = Field(ge=0)
    total: int = Field(ge=0)


class UsageModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tokens: UsageTokensModel
    cost_inr: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)


class AskRequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    image: ImageUploadInput | None = None
    conversation_id: str | None = None


class AskResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_markdown: str
    status: Literal["answered", "partial", "unknown"]
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[VerifiedCitation]
    images: list[VerifiedImageRef]
    expert_task_id: str | None
    expert_verified: bool = False
    model_used: str
    kb_snapshot_at: str
    usage: UsageModel
    request_id: str


router = APIRouter(prefix="/v1", tags=["answer"])


@router.post("/ask", response_model=AskResponseModel)
async def ask_knowledge_brain(
    payload: AskRequestModel,
    request: Request,
    _api_key: Annotated[str, Depends(require_api_key)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AskResponseModel:
    """Synthesize a claim-verified answer or abstain with closest articles and expert task."""
    req_id = str(getattr(request.state, "request_id", str(uuid.uuid4())))
    pipeline = build_answer_pipeline(request, settings)
    result = await pipeline.ask(
        question=payload.question,
        image=payload.image,
        conversation_id=payload.conversation_id,
        routing_mode=settings.answer_mode,
        run_id=f"ask-{req_id}",
    )
    return AskResponseModel(
        answer_markdown=result.answer_markdown,
        status=result.status,
        confidence=result.confidence,
        citations=result.citations,
        images=result.images,
        expert_task_id=result.expert_task_id,
        expert_verified=result.expert_verified,
        model_used=result.model_used,
        kb_snapshot_at=result.kb_snapshot_at,
        usage=UsageModel(
            tokens=UsageTokensModel(
                input=result.tokens_in,
                output=result.tokens_out,
                total=result.tokens_in + result.tokens_out,
            ),
            cost_inr=result.cost_inr,
            latency_ms=result.latency_ms,
        ),
        request_id=req_id,
    )
