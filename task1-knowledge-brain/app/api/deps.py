from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Depends, Header, Request

from app.answer.expert import ExpertTaskStore
from app.answer.pipeline import (
    AnswerClientProtocol,
    AnswerPipeline,
    AnthropicAnswerClient,
    FixtureAnswerClient,
)
from app.config import Settings, get_settings
from app.memory.embeddings import EmbeddingProvider
from app.memory.index import MemoryIndex
from app.memory.rerank import OptionalReranker
from app.memory.vision import AnthropicVisionClient, FixtureVisionClient, VisionClientProtocol
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import PricingTable, load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard


class ApiUnauthorizedError(Exception):
    """Raised when X-API-Key header is missing or invalid."""


class ApiNotFoundError(Exception):
    """Raised when a requested resource ID does not exist."""


class ApiRateLimitedError(Exception):
    """Raised when client requests exceed API_RATE_LIMIT_PER_MIN."""

    def __init__(self, message: str, *, retry_after_s: int = 1) -> None:
        super().__init__(message)
        self.retry_after_s = max(1, retry_after_s)


class ApiUpstreamUnavailableError(Exception):
    """Raised when Claude API credentials or upstream endpoint are unavailable."""


class SlidingWindowRateLimiter:
    """In-memory per-client 60-second sliding-window rate limiter for Task 1 endpoints."""

    def __init__(self, *, max_requests_per_min: int) -> None:
        self.max_requests_per_min = max(1, max_requests_per_min)
        self._window_s = 60.0
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self._window_s
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests_per_min:
                retry_after = max(1, int(self._window_s - (now - bucket[0])) + 1)
                raise ApiRateLimitedError(
                    f"Rate limit exceeded ({self.max_requests_per_min}/min). Retry later.",
                    retry_after_s=retry_after,
                )
            bucket.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def require_api_key(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> str:
    """Validate X-API-Key and enforce per-client sliding-window rate limit."""
    if not x_api_key or x_api_key != settings.task1_api_key:
        raise ApiUnauthorizedError("Missing or invalid X-API-Key header.")

    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None:
        client_host = request.client.host if request.client else "unknown"
        limiter.check(f"{client_host}:{x_api_key}")
    return x_api_key


def resolve_answer_client(request: Request, settings: Settings) -> AnswerClientProtocol:
    """Resolve explicit injected client, fixture client, or live Anthropic client."""
    injected: AnswerClientProtocol | None = getattr(request.app.state, "answer_client", None)
    if injected is not None:
        return injected
    if settings.use_fixture_llm:
        return FixtureAnswerClient()
    if settings.anthropic_api_key.strip():
        return AnthropicAnswerClient(
            api_key=settings.anthropic_api_key,
            timeout_s=settings.answer_timeout_s,
        )
    raise ApiUpstreamUnavailableError(
        "ANTHROPIC_API_KEY is not configured. Set ANTHROPIC_API_KEY in .env or "
        "enable USE_FIXTURE_LLM=true for fixture mode."
    )


def resolve_vision_client(request: Request, settings: Settings) -> VisionClientProtocol | None:
    """Resolve optional vision client for uploaded screenshot attachments."""
    injected: VisionClientProtocol | None = getattr(request.app.state, "vision_client", None)
    if injected is not None:
        return injected
    if settings.use_fixture_llm:
        return FixtureVisionClient()
    if settings.anthropic_api_key.strip():
        return AnthropicVisionClient(
            api_key=settings.anthropic_api_key,
            timeout_s=settings.vision_timeout_s,
        )
    return None


def build_answer_pipeline(request: Request, settings: Settings) -> AnswerPipeline:
    """Build AnswerPipeline cleanly from application state without duplicate wiring."""
    pricing: PricingTable | None = getattr(request.app.state, "pricing", None)
    if pricing is None:
        pricing = load_pricing(settings.pricing_path)
    llm_logger: LLMCallLogger = getattr(
        request.app.state, "llm_logger", LLMCallLogger(settings.llm_log_db_path)
    )
    memory_index: MemoryIndex = request.app.state.memory_index
    embedder: EmbeddingProvider = request.app.state.embedder
    expert_store: ExpertTaskStore = request.app.state.expert_store
    reranker: OptionalReranker | None = getattr(request.app.state, "reranker", None)
    prompt_registry: PromptRegistry = getattr(
        request.app.state, "prompt_registry", PromptRegistry(settings.prompts_dir)
    )

    return AnswerPipeline(
        kb_db_path=settings.kb_db_path,
        memory_index=memory_index,
        embedder=embedder,
        expert_store=expert_store,
        answer_client=resolve_answer_client(request, settings),
        pricing=pricing,
        usd_inr=settings.usd_inr,
        llm_logger=llm_logger,
        spend_guard=SpendGuard(logger=llm_logger, max_spend_inr=settings.max_spend_inr),
        prompt_registry=prompt_registry,
        model_fast=settings.model_fast,
        model_balanced=settings.model_balanced,
        retrieval_mode=settings.retrieval_default_mode,
        reranker=reranker,
        vision_client=resolve_vision_client(request, settings),
        confidence_threshold=settings.answer_confidence_threshold,
        partial_threshold=settings.answer_partial_threshold,
        top_k=settings.answer_top_k,
        max_attempts=settings.answer_max_attempts,
    )
