from __future__ import annotations

import json
import time
from typing import Any, Protocol

from anthropic import AsyncAnthropic
from pydantic import BaseModel, Field

from app.memory.index import SearchHit
from app.plumbing.llm_logger import LLMCallLogger, LLMCallRecord
from app.plumbing.pricing import PricingTable, calculate_cost_inr
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard


class RerankOutput(BaseModel):
    """Structured tool schema returned by the optional Claude reranker."""

    ranked_chunk_ids: list[str] = Field(default_factory=list)


class RerankClientProtocol(Protocol):
    """Pluggable rerank backend."""

    async def rerank(self, *, prompt_text: str, model: str) -> tuple[RerankOutput, int, int]: ...


class AnthropicRerankClient:
    """Live Claude reranker (disabled by default via ENABLE_RERANK=false)."""

    def __init__(self, *, api_key: str, timeout_s: float = 20.0) -> None:
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout_s)

    async def rerank(self, *, prompt_text: str, model: str) -> tuple[RerankOutput, int, int]:
        schema: dict[str, Any] = RerankOutput.model_json_schema()
        response = await self._client.messages.create(
            model=model,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt_text}],
            tools=[
                {
                    "name": "submit_rerank",
                    "description": "Submit chunk IDs ordered from most relevant to least relevant.",
                    "input_schema": schema,
                }
            ],
            tool_choice={"type": "tool", "name": "submit_rerank"},
        )
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                raw_input = getattr(block, "input", None)
                if isinstance(raw_input, dict):
                    parsed = RerankOutput.model_validate(raw_input)
                    return (
                        parsed,
                        int(response.usage.input_tokens),
                        int(response.usage.output_tokens),
                    )
        raise ValueError("Rerank response missing submit_rerank tool_use")


class OptionalReranker:
    """Optional Claude rerank pass that safely preserves RRF order when OFF or on failure."""

    def __init__(
        self,
        *,
        enabled: bool,
        client: RerankClientProtocol | None,
        pricing: PricingTable,
        usd_inr: float,
        llm_logger: LLMCallLogger,
        spend_guard: SpendGuard,
        prompt_registry: PromptRegistry,
        model: str,
    ) -> None:
        self.enabled = enabled
        self.client = client
        self.pricing = pricing
        self.usd_inr = usd_inr
        self.llm_logger = llm_logger
        self.spend_guard = spend_guard
        self.prompt_registry = prompt_registry
        self.model = model

    async def rerank_hits(
        self,
        *,
        query: str,
        hits: list[SearchHit],
        top_k: int,
        run_id: str,
    ) -> list[SearchHit]:
        if not self.enabled or self.client is None or len(hits) <= 1:
            return hits[:top_k]

        prompt = self.prompt_registry.load_prompt("rerank")
        passages_payload = [
            {
                "chunk_id": h.chunk_id,
                "title": h.title,
                "chunk_type": h.chunk_type,
                "snippet": h.snippet[:260],
            }
            for h in hits
        ]
        rendered = prompt.render(
            {
                "query": query,
                "passages_json": json.dumps(passages_payload),
            }
        )

        await self.spend_guard.assert_within_budget(projected_cost_inr=0.0, run_id=run_id)
        t0 = time.perf_counter()
        try:
            out, tok_in, tok_out = await self.client.rerank(prompt_text=rendered, model=self.model)
        except Exception:
            return hits[:top_k]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cost_inr = calculate_cost_inr(
            self.pricing,
            self.model,
            tokens_in=tok_in,
            tokens_out=tok_out,
            usd_inr=self.usd_inr,
        )
        await self.spend_guard.assert_within_budget(projected_cost_inr=cost_inr, run_id=run_id)
        await self.llm_logger.log_call(
            LLMCallRecord(
                run_id=run_id,
                task="task1_rerank",
                model=self.model,
                prompt_version=f"{prompt.name}@{prompt.version}",
                tokens_in=tok_in,
                tokens_out=tok_out,
                latency_ms=latency_ms,
                cost_inr=cost_inr,
                status="ok",
            )
        )

        by_id = {h.chunk_id: h for h in hits}
        reordered: list[SearchHit] = []
        seen: set[str] = set()
        for cid in out.ranked_chunk_ids:
            if cid in by_id and cid not in seen:
                reordered.append(by_id[cid])
                seen.add(cid)
        for h in hits:
            if h.chunk_id not in seen:
                reordered.append(h)
        return reordered[:top_k]
