from __future__ import annotations

import asyncio
import base64
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import aiosqlite
from anthropic import APIConnectionError, APIStatusError, APITimeoutError, AsyncAnthropic
from anthropic.types import MessageParam, ToolChoiceToolParam, ToolParam
from pydantic import BaseModel, Field

from app.plumbing.llm_logger import LLMCallLogger, LLMCallRecord
from app.plumbing.pricing import PricingTable, calculate_cost_inr
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard


class ImageCaptionOutput(BaseModel):
    """Structured schema required from Claude Vision for every image."""

    what_it_shows: str = Field(min_length=1)
    ui_elements_and_labels: list[str] = Field(default_factory=list)
    visible_text: str = ""
    steps_or_settings_shown: list[str] = Field(default_factory=list)
    questions_this_image_answers: list[str] = Field(min_length=3, max_length=3)
    is_decorative: bool = False
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass(frozen=True)
class CaptionCallResponse:
    """Raw structured caption response with exact token accounting."""

    caption: ImageCaptionOutput
    tokens_in: int
    tokens_out: int
    latency_ms: float


@dataclass(frozen=True)
class CaptionTaskInput:
    """Context supplied to caption one deduplicated image file."""

    sha256: str
    file_path: Path
    article_id: str
    article_title: str
    nearest_heading: str
    paragraph_context: str
    alt_text: str


@dataclass(frozen=True)
class CachedCaptionResult:
    """Result returned by VisionCaptioner with cache hit indicator."""

    sha256: str
    prompt_version: str
    model: str
    caption: ImageCaptionOutput
    cache_hit: bool
    cost_inr: float
    latency_ms: float


class VisionClientProtocol(Protocol):
    """Pluggable vision backend (live Anthropic API or deterministic test fixture)."""

    async def caption_image(
        self,
        *,
        image_bytes: bytes,
        media_type: str,
        prompt_text: str,
        model: str,
    ) -> CaptionCallResponse: ...


def _infer_media_type(
    file_path: Path,
) -> Literal["image/png", "image/jpeg", "image/webp", "image/gif"]:
    suffix = file_path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    if suffix == ".gif":
        return "image/gif"
    return "image/png"


class AnthropicVisionClient:
    """Live Claude Vision client enforcing tool-schema JSON output and timeouts."""

    def __init__(self, *, api_key: str, timeout_s: float = 30.0) -> None:
        if not api_key.strip():
            raise ValueError("ANTHROPIC_API_KEY must be set for live Vision captioning")
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout_s)

    async def caption_image(
        self,
        *,
        image_bytes: bytes,
        media_type: str,
        prompt_text: str,
        model: str,
    ) -> CaptionCallResponse:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        t0 = time.perf_counter()
        tool_schema: dict[str, Any] = ImageCaptionOutput.model_json_schema()
        messages_payload = cast(
            list[MessageParam],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
        )
        tools_payload = cast(
            list[ToolParam],
            [
                {
                    "name": "record_image_caption",
                    "description": "Record structured visual extraction for a help-center image.",
                    "input_schema": tool_schema,
                }
            ],
        )
        tool_choice_payload: ToolChoiceToolParam = {
            "type": "tool",
            "name": "record_image_caption",
        }

        response = await self._client.messages.create(
            model=model,
            max_tokens=900,
            messages=messages_payload,
            tools=tools_payload,
            tool_choice=tool_choice_payload,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tool_input: dict[str, Any] | None = None
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                raw_input = getattr(block, "input", None)
                if isinstance(raw_input, dict):
                    tool_input = raw_input
                    break
        if tool_input is None:
            raise ValueError("Claude Vision response omitted record_image_caption tool_use block")

        parsed = ImageCaptionOutput.model_validate(tool_input)
        return CaptionCallResponse(
            caption=parsed,
            tokens_in=int(response.usage.input_tokens),
            tokens_out=int(response.usage.output_tokens),
            latency_ms=round(latency_ms, 2),
        )


class FixtureVisionClient:
    """Offline vision client returning pre-authored or deterministic structured captions."""

    def __init__(
        self,
        *,
        captions_by_sha: dict[str, ImageCaptionOutput] | None = None,
        captions_by_title: dict[str, ImageCaptionOutput] | None = None,
        tokens_in: int = 1250,
        tokens_out: int = 240,
        latency_ms: float = 18.0,
    ) -> None:
        self.captions_by_sha = captions_by_sha or {}
        self.captions_by_title = captions_by_title or {}
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.latency_ms = latency_ms
        self.calls_count = 0

    async def caption_image(
        self,
        *,
        image_bytes: bytes,
        media_type: str,
        prompt_text: str,
        model: str,
    ) -> CaptionCallResponse:
        _ = (media_type, model)
        self.calls_count += 1
        import hashlib

        sha = hashlib.sha256(image_bytes).hexdigest()
        if sha in self.captions_by_sha:
            return CaptionCallResponse(
                caption=self.captions_by_sha[sha],
                tokens_in=self.tokens_in,
                tokens_out=self.tokens_out,
                latency_ms=self.latency_ms,
            )

        for title_key, cap in self.captions_by_title.items():
            if title_key in prompt_text:
                return CaptionCallResponse(
                    caption=cap,
                    tokens_in=self.tokens_in,
                    tokens_out=self.tokens_out,
                    latency_ms=self.latency_ms,
                )

        fallback = ImageCaptionOutput(
            what_it_shows="Help-center interface screenshot illustrating configuration controls.",
            ui_elements_and_labels=["Save Settings"],
            visible_text="Settings Panel",
            steps_or_settings_shown=["Open the documented configuration screen."],
            questions_this_image_answers=[
                "Where do I configure this setting?",
                "What button saves changes on this screen?",
                "Which panel displays these controls?",
            ],
            is_decorative=False,
            confidence=0.88,
        )
        return CaptionCallResponse(
            caption=fallback,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            latency_ms=self.latency_ms,
        )


_CAPTION_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS image_captions (
    sha256 TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    caption_json TEXT NOT NULL,
    is_decorative INTEGER NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    cost_inr REAL NOT NULL,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (sha256, prompt_version)
);
"""


class VisionCaptioner:
    """Cached, concurrency-bounded, spend-guarded image captioner."""

    def __init__(
        self,
        *,
        kb_db_path: Path,
        client: VisionClientProtocol,
        pricing: PricingTable,
        usd_inr: float,
        llm_logger: LLMCallLogger,
        spend_guard: SpendGuard,
        prompt_registry: PromptRegistry,
        model: str,
        concurrency: int = 4,
        max_attempts: int = 4,
        base_backoff_s: float = 0.5,
        sleep_fn: Callable[[float], object] | None = None,
    ) -> None:
        if concurrency < 1 or concurrency > 4:
            raise ValueError("vision_concurrency must be between 1 and 4")
        self.kb_db_path = kb_db_path
        self.client = client
        self.pricing = pricing
        self.usd_inr = usd_inr
        self.llm_logger = llm_logger
        self.spend_guard = spend_guard
        self.prompt_registry = prompt_registry
        self.model = model
        self._semaphore = asyncio.Semaphore(concurrency)
        self.max_attempts = max_attempts
        self.base_backoff_s = base_backoff_s
        self._sleep = sleep_fn or asyncio.sleep

    async def init_schema(self) -> None:
        self.kb_db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.kb_db_path) as db:
            await db.executescript(_CAPTION_DDL)
            await db.commit()

    async def get_cached_caption(
        self, sha256: str, prompt_version: str
    ) -> CachedCaptionResult | None:
        if not self.kb_db_path.exists():
            return None
        await self.init_schema()
        async with aiosqlite.connect(self.kb_db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT * FROM image_captions
                WHERE sha256 = ? AND prompt_version = ?
                """,
                (sha256, prompt_version),
            ) as cursor:
                row = await cursor.fetchone()
                if row is None:
                    return None
                cap = ImageCaptionOutput.model_validate_json(str(row["caption_json"]))
                return CachedCaptionResult(
                    sha256=sha256,
                    prompt_version=prompt_version,
                    model=str(row["model"]),
                    caption=cap,
                    cache_hit=True,
                    cost_inr=0.0,
                    latency_ms=0.0,
                )

    async def caption_one(
        self,
        item: CaptionTaskInput,
        *,
        run_id: str,
        prompt_version: str | None = None,
    ) -> CachedCaptionResult:
        """Caption one image if not cached under (sha256, prompt_version)."""
        loaded_prompt = self.prompt_registry.load_prompt("image_caption", version=prompt_version)
        version_tag = f"{loaded_prompt.name}@{loaded_prompt.version}"

        cached = await self.get_cached_caption(item.sha256, version_tag)
        if cached is not None:
            return cached

        await self.spend_guard.assert_within_budget(projected_cost_inr=0.0, run_id=run_id)
        image_bytes = item.file_path.read_bytes()
        media_type = _infer_media_type(item.file_path)
        rendered_prompt = loaded_prompt.render(
            {
                "article_title": item.article_title,
                "nearest_heading": item.nearest_heading,
                "paragraph_context": item.paragraph_context[:800],
                "alt_text": item.alt_text,
            }
        )

        last_exc: Exception | None = None
        resp: CaptionCallResponse | None = None

        for attempt in range(self.max_attempts):
            try:
                async with self._semaphore:
                    resp = await self.client.caption_image(
                        image_bytes=image_bytes,
                        media_type=media_type,
                        prompt_text=rendered_prompt,
                        model=self.model,
                    )
                break
            except (
                APITimeoutError,
                APIConnectionError,
                APIStatusError,
                OSError,
                ValueError,
            ) as exc:
                if isinstance(exc, APIStatusError) and exc.status_code not in (
                    429,
                    500,
                    502,
                    503,
                    529,
                ):
                    raise
                last_exc = exc
                if attempt + 1 < self.max_attempts:
                    delay = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.15)
                    maybe_coro = self._sleep(delay)
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
                    continue
                raise

        if resp is None:
            assert last_exc is not None
            raise last_exc

        cost_inr = calculate_cost_inr(
            self.pricing,
            self.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            usd_inr=self.usd_inr,
        )
        await self.spend_guard.assert_within_budget(projected_cost_inr=cost_inr, run_id=run_id)

        await self.llm_logger.log_call(
            LLMCallRecord(
                run_id=run_id,
                task="task1_vision",
                model=self.model,
                prompt_version=version_tag,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                latency_ms=resp.latency_ms,
                cost_inr=cost_inr,
                status="ok",
                notes=f"article={item.article_id} sha={item.sha256[:12]}",
            )
        )

        await self.init_schema()
        async with aiosqlite.connect(self.kb_db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO image_captions (
                    sha256, prompt_version, model, caption_json, is_decorative,
                    tokens_in, tokens_out, cost_inr, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.sha256,
                    version_tag,
                    self.model,
                    json.dumps(resp.caption.model_dump()),
                    1 if resp.caption.is_decorative else 0,
                    resp.tokens_in,
                    resp.tokens_out,
                    cost_inr,
                    resp.latency_ms,
                    datetime.now(tz=UTC).isoformat(),
                ),
            )
            await db.commit()

        return CachedCaptionResult(
            sha256=item.sha256,
            prompt_version=version_tag,
            model=self.model,
            caption=resp.caption,
            cache_hit=False,
            cost_inr=cost_inr,
            latency_ms=resp.latency_ms,
        )

    async def caption_batch(
        self,
        items: list[CaptionTaskInput],
        *,
        run_id: str,
        prompt_version: str | None = None,
    ) -> list[CachedCaptionResult]:
        """Caption unique SHA-256 images concurrently (bounded by vision_concurrency<=4)."""
        # Deduplicate in-flight tasks by SHA-256 so identical hashes never double-call API.
        unique_by_sha: dict[str, CaptionTaskInput] = {}
        for item in items:
            if item.sha256 not in unique_by_sha:
                unique_by_sha[item.sha256] = item

        tasks = [
            asyncio.create_task(
                self.caption_one(item, run_id=run_id, prompt_version=prompt_version)
            )
            for item in unique_by_sha.values()
        ]
        results_by_sha: dict[str, CachedCaptionResult] = {}
        for res in await asyncio.gather(*tasks):
            results_by_sha[res.sha256] = res
        return [results_by_sha[item.sha256] for item in items]


def compute_caption_cost_per_100_images(results: list[CachedCaptionResult]) -> float:
    """Compute observed INR cost per 100 newly captioned (non-cache-hit) images."""
    uncached = [r for r in results if not r.cache_hit]
    if not uncached:
        return 0.0
    avg = sum(r.cost_inr for r in uncached) / len(uncached)
    return round(avg * 100.0, 4)
