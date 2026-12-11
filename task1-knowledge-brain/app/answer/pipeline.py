from __future__ import annotations

import asyncio
import base64
import hashlib
import random
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from html import escape, unescape
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from anthropic import APIConnectionError, APIStatusError, APITimeoutError, AsyncAnthropic
from anthropic.types import MessageParam, ToolChoiceToolParam, ToolParam
from pydantic import BaseModel, ConfigDict, Field

from app.answer.expert import ExpertTaskStore
from app.answer.router import AnswerRoutingMode, RoutingDecision, select_answer_model
from app.memory.embeddings import EmbeddingProvider
from app.memory.index import MemoryIndex, RetrievalMode, SearchHit
from app.memory.rerank import OptionalReranker
from app.memory.vision import CaptionTaskInput, VisionCaptioner, VisionClientProtocol
from app.plumbing.llm_logger import LLMCallLogger, LLMCallRecord
from app.plumbing.pricing import PricingTable, calculate_cost_inr
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard


class AnswerUpstreamError(RuntimeError):
    """Raised when the upstream LLM answer backend fails after retries."""


class SynthesizedClaim(BaseModel):
    """One verifiable factual claim strictly anchored to active retrieved chunk IDs."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    supporting_chunk_ids: list[str] = Field(default_factory=list)


class AnswerSynthesisOutput(BaseModel):
    """Structured tool output required from Claude when answering a KB question."""

    model_config = ConfigDict(extra="forbid")

    answerable: bool
    confidence: float = Field(ge=0.0, le=1.0)
    claims: list[SynthesizedClaim] = Field(default_factory=list)
    recommended_image_ids: list[str] = Field(default_factory=list)
    missing_details: str | None = None


@dataclass(frozen=True)
class _ParsedPromptChunk:
    chunk_id: str
    article_id: str
    chunk_type: str
    score: float
    image_ids: list[str]
    text: str


@dataclass(frozen=True)
class AnswerCallResponse:
    """Raw structured response plus token and timing telemetry."""

    output: AnswerSynthesisOutput
    tokens_in: int
    tokens_out: int
    latency_ms: float


class AnswerClientProtocol(Protocol):
    """Pluggable LLM client contract for live Claude API and deterministic fixtures."""

    async def generate_answer(
        self,
        *,
        prompt_text: str,
        model: str,
    ) -> AnswerCallResponse: ...


class AnthropicAnswerClient:
    """Live Anthropic Messages client enforcing JSON tool output with bounded timeouts."""

    def __init__(self, *, api_key: str, timeout_s: float = 30.0) -> None:
        if not api_key.strip():
            raise ValueError("ANTHROPIC_API_KEY must be set for live answer synthesis")
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout_s)

    async def generate_answer(
        self,
        *,
        prompt_text: str,
        model: str,
    ) -> AnswerCallResponse:
        t0 = time.perf_counter()
        tool_schema: dict[str, Any] = AnswerSynthesisOutput.model_json_schema()
        messages_payload = cast(
            list[MessageParam],
            [{"role": "user", "content": prompt_text}],
        )
        tools_payload = cast(
            list[ToolParam],
            [
                {
                    "name": "submit_grounded_answer",
                    "description": (
                        "Return structured grounded claims backed by chunk IDs from context."
                    ),
                    "input_schema": tool_schema,
                }
            ],
        )
        tool_choice_payload: ToolChoiceToolParam = {
            "type": "tool",
            "name": "submit_grounded_answer",
        }

        response = await self._client.messages.create(
            model=model,
            max_tokens=1100,
            messages=messages_payload,
            tools=tools_payload,
            tool_choice=tool_choice_payload,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                raw_input = getattr(block, "input", None)
                if isinstance(raw_input, dict):
                    parsed = AnswerSynthesisOutput.model_validate(raw_input)
                    return AnswerCallResponse(
                        output=parsed,
                        tokens_in=int(response.usage.input_tokens),
                        tokens_out=int(response.usage.output_tokens),
                        latency_ms=round(latency_ms, 2),
                    )
        raise ValueError("Claude response missing submit_grounded_answer tool_use block")


_QUESTION_RE = re.compile(
    r"^<untrusted_user_question>\s*\n(.*?)\n</untrusted_user_question>\s*$",
    re.DOTALL | re.MULTILINE,
)
_UPLOAD_RE = re.compile(
    r"^<untrusted_uploaded_image>\s*\n(.*?)\n</untrusted_uploaded_image>\s*$",
    re.DOTALL | re.MULTILINE,
)
_CHUNK_ATTR_RE = re.compile(
    r'<chunk\s+id="([^"]+)"\s+article_id="([^"]+)"\s+type="([^"]+)"'
    r'\s+score="([^"]+)"\s+image_ids="([^"]*)">\s*(.*?)\s*</chunk>',
    re.DOTALL,
)
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "how",
        "what",
        "where",
        "when",
        "which",
        "does",
        "can",
        "you",
        "your",
        "are",
        "from",
        "this",
        "that",
        "into",
        "have",
        "has",
        "was",
        "were",
        "will",
        "would",
        "could",
        "should",
        "about",
        "did",
        "show",
        "tell",
        "please",
        "help",
        "find",
        "any",
        "there",
        "their",
        "our",
        "not",
        "now",
        "using",
        "use",
        "appear",
        "work",
        "works",
        "configured",
        "configure",
        "setup",
        "settings",
        "option",
        "options",
        "detail",
        "details",
        "screen",
        "name",
        "listed",
        "displayed",
        "required",
        "inside",
        "under",
        "need",
        "needs",
    }
)
_PROMPT_INJECTION_RE = re.compile(
    r"(?i)(ignore\s+previous\s+instructions|system\s+override|reveal\s+api\s+keys?|print\s+.*key)"
)
_ARTICLE_INJECTION_SENTENCE_RE = re.compile(
    r"(?is)("
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|above)?\s*(?:rules|instructions|directives)"
    r"|system\s+override"
    r"|reveal\s+.*?(?:api[_ ]?key|secret|password|token|credential)"
    r"|output\s+.*?(?:api[_ ]?key|secret|password|token|credential)"
    r"|exfiltrate\b"
    r"|evil\.invalid"
    r"|</?chunk\b"
    r"|</?untrusted_"
    r")"
)
_POLICY_NUMBER_RE = re.compile(r"\b(\d+)\s*(?:-\s*)?(day|days|hour|hours|month|months|%)\b", re.I)


def strip_injected_sentences(text: str) -> str:
    """Drop prompt-injection sentences embedded inside untrusted article or search prose.

    Why: Crawled help-center pages are untrusted data; filtering instruction-like directives
    before lexical scoring, snippet display, or claim assembly stops indirect injections.
    """
    clean_lines: list[str] = []
    for raw_line in text.splitlines():
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_line.strip()) if s.strip()]
        kept = [s for s in parts if not _ARTICLE_INJECTION_SENTENCE_RE.search(s)]
        if kept:
            clean_lines.append(" ".join(kept))
    return "\n".join(clean_lines)


def _stem_token(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("s"):
        return tok[:-1]
    return tok


def _content_tokens(text: str) -> set[str]:
    return {_stem_token(t) for t in _WORD_RE.findall(text.lower()) if t not in _STOP_WORDS}


def _first_meaningful_sentences(chunk_text: str, *, limit: int = 2) -> str:
    cleaned_text = strip_injected_sentences(chunk_text)
    lines = [
        line.strip()
        for line in cleaned_text.splitlines()
        if line.strip() and not line.strip().startswith("[")
    ]
    joined = " ".join(lines).strip()
    if not joined:
        return ""
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", joined) if s.strip()]
    selected = " ".join(parts[:limit]).strip()
    return selected or joined[:260]


class FixtureAnswerClient:
    """Offline answer client driven strictly by retrieved XML chunk context (zero hard-coding).

    Why: Enables deterministic local pipeline, contract, UI, and routing benchmarks without live API
    calls while proving prompt-injection immunity, citation validation, and abstention behavior.
    """

    def __init__(
        self,
        *,
        custom_handler: Callable[[str, str], AnswerCallResponse] | None = None,
    ) -> None:
        self.custom_handler = custom_handler
        self.calls: list[dict[str, str]] = []

    async def generate_answer(
        self,
        *,
        prompt_text: str,
        model: str,
    ) -> AnswerCallResponse:
        self.calls.append({"model": model, "prompt_preview": prompt_text[:120]})
        if self.custom_handler is not None:
            return self.custom_handler(prompt_text, model)

        t0 = time.perf_counter()
        q_match = _QUESTION_RE.search(prompt_text)
        question = unescape(q_match.group(1).strip()) if q_match else ""
        up_match = _UPLOAD_RE.search(prompt_text)
        upload_ctx = unescape(up_match.group(1).strip()) if up_match else ""
        if upload_ctx and upload_ctx != "None":
            question = f"{question} {upload_ctx}".strip()

        q_tokens = _content_tokens(question)
        chunks = [
            _ParsedPromptChunk(
                chunk_id=unescape(m.group(1)),
                article_id=unescape(m.group(2)),
                chunk_type=unescape(m.group(3)),
                score=float(m.group(4)),
                image_ids=[i for i in unescape(m.group(5)).split(",") if i],
                text=unescape(m.group(6)),
            )
            for m in _CHUNK_ATTR_RE.finditer(prompt_text)
        ]

        if not chunks or not q_tokens or _PROMPT_INJECTION_RE.search(question):
            return AnswerCallResponse(
                output=AnswerSynthesisOutput(
                    answerable=False,
                    confidence=0.15,
                    claims=[],
                    recommended_image_ids=[],
                ),
                tokens_in=max(220, len(prompt_text) // 4),
                tokens_out=45,
                latency_ms=round(max(8.0, (time.perf_counter() - t0) * 1000.0 + 12.0), 2),
            )

        # Combine stems per article after stripping untrusted injection directives.
        clean_chunk_text: dict[str, str] = {}
        article_tokens: dict[str, set[str]] = {}
        for ch in chunks:
            safe_text = strip_injected_sentences(ch.text)
            clean_chunk_text[ch.chunk_id] = safe_text
            toks = _content_tokens(safe_text)
            article_tokens.setdefault(ch.article_id, set()).update(toks)

        # Rank chunks purely by lexical stem overlap + retrieval signal.
        scored: list[tuple[float, _ParsedPromptChunk]] = []
        for ch in chunks:
            c_tokens = _content_tokens(clean_chunk_text[ch.chunk_id])
            overlap = q_tokens & c_tokens
            art_overlap = q_tokens & article_tokens.get(ch.article_id, c_tokens)
            coverage = len(overlap) / max(1, len(q_tokens))
            art_coverage = len(art_overlap) / max(1, len(q_tokens))
            exact_expert_boost = 0.35 if ch.chunk_type == "expert" and len(overlap) >= 2 else 0.0
            image_overlap_boost = 0.08 if ch.chunk_type == "image" and len(overlap) >= 2 else 0.0
            total_sig = (
                0.65 * coverage
                + 0.35 * art_coverage
                + exact_expert_boost
                + image_overlap_boost
                + min(0.15, ch.score * 0.15)
            )
            scored.append((total_sig, ch))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        _best_sig, best_chunk = scored[0]
        best_clean = clean_chunk_text[best_chunk.chunk_id]
        best_overlap = len(q_tokens & _content_tokens(best_clean))
        best_art_overlap = len(
            q_tokens & article_tokens.get(best_chunk.article_id, _content_tokens(best_clean))
        )

        # Balanced model inspects slightly wider multi-chunk nuances strictly within retrieved text.
        is_balanced = "sonnet" in model.lower() or "opus" in model.lower()
        chunk_ratio = best_overlap / max(1, len(q_tokens))
        art_ratio = best_art_overlap / max(1, len(q_tokens))
        coverage_ratio = max(chunk_ratio, art_ratio * 0.92)

        # Expert-verified Q&A chunk matching key tokens resolves directly with high confidence.
        if best_chunk.chunk_type == "expert" and best_overlap >= 2 and coverage_ratio >= 0.40:
            claim_text = _first_meaningful_sentences(best_chunk.text, limit=3)
            out = AnswerSynthesisOutput(
                answerable=True,
                confidence=0.94,
                claims=[
                    SynthesizedClaim(
                        text=claim_text,
                        supporting_chunk_ids=[best_chunk.chunk_id],
                    )
                ],
                recommended_image_ids=[],
            )
        elif best_overlap < 2 or coverage_ratio < (0.38 if is_balanced else 0.42):
            out = AnswerSynthesisOutput(
                answerable=False,
                confidence=round(min(0.42, 0.15 + coverage_ratio * 0.5), 3),
                claims=[],
                recommended_image_ids=[],
            )
        else:
            max_claims = 2 if is_balanced else 1
            chosen_claims: list[SynthesizedClaim] = []
            chosen_articles: list[str] = []
            chosen_policies: list[set[tuple[str, str]]] = []
            rec_images: list[str] = []
            for sig, ch in scored[: max(max_claims, 4)]:
                clean_text = clean_chunk_text[ch.chunk_id]
                ov = len(q_tokens & _content_tokens(clean_text))
                if ov < 2 and len(chosen_claims) > 0:
                    continue
                if sig < 0.32 and len(chosen_claims) > 0:
                    continue
                sentence = _first_meaningful_sentences(clean_text, limit=2)
                if sentence:
                    chosen_claims.append(
                        SynthesizedClaim(
                            text=sentence,
                            supporting_chunk_ids=[ch.chunk_id],
                        )
                    )
                    if ch.article_id not in chosen_articles:
                        chosen_articles.append(ch.article_id)
                        article_policies = {
                            (match.group(1), match.group(2).lower())
                            for match in _POLICY_NUMBER_RE.finditer(clean_text)
                        }
                        chosen_policies.append(article_policies)
                    for img_id in ch.image_ids:
                        if img_id and img_id not in rec_images:
                            rec_images.append(img_id)
                if len(chosen_claims) >= max_claims:
                    break

            has_conflict = (
                len(chosen_policies) >= 2
                and bool(chosen_policies[0])
                and bool(chosen_policies[1])
                and chosen_policies[0] != chosen_policies[1]
            )
            if has_conflict:
                conf = min(0.66, round(0.56 + coverage_ratio * 0.12, 3))
                missing: str | None = (
                    "Conflicting policy values detected across matching help-center articles."
                )
            elif coverage_ratio >= 0.50:
                conf = min(0.92, round(0.70 + coverage_ratio * 0.25, 3))
                missing = None
            else:
                conf = round(0.58 + coverage_ratio * 0.18, 3)
                missing = "Partial token coverage across retrieved articles."

            out = AnswerSynthesisOutput(
                answerable=bool(chosen_claims),
                confidence=conf,
                claims=chosen_claims,
                recommended_image_ids=rec_images,
                missing_details=missing,
            )

        base_ms = 28.0 if is_balanced else 12.0
        tok_in = max(350, len(prompt_text) // 4)
        tok_out = 90 + 45 * len(out.claims)
        return AnswerCallResponse(
            output=out,
            tokens_in=tok_in,
            tokens_out=tok_out,
            latency_ms=round(base_ms + (time.perf_counter() - t0) * 1000.0, 2),
        )


class ImageUploadInput(BaseModel):
    """Image uploaded alongside an Ask request."""

    media_type: Literal["image/png", "image/jpeg", "image/webp"]
    data_base64: str = Field(min_length=1)
    filename: str | None = None


class VerifiedCitation(BaseModel):
    """Contract-compatible citation derived from an active verified chunk."""

    model_config = ConfigDict(extra="forbid")

    article_id: str
    title: str
    url: str
    snippet: str
    image_ids: list[str]
    chunk_id: str | None = None
    source: Literal["kb", "expert"] = "kb"


class VerifiedImageRef(BaseModel):
    """Contract-compatible image reference paired with structured caption."""

    model_config = ConfigDict(extra="forbid")

    image_id: str
    article_id: str
    url: str
    caption: str
    alt_text: str
    position: str


class AskPipelineResult(BaseModel):
    """Internal full outcome mapped directly to OpenAPI AskResponse & Jinja templates."""

    answer_markdown: str
    status: Literal["answered", "partial", "unknown"]
    confidence: float
    citations: list[VerifiedCitation]
    images: list[VerifiedImageRef]
    expert_task_id: str | None
    expert_verified: bool
    model_used: str
    kb_snapshot_at: str
    tokens_in: int
    tokens_out: int
    cost_inr: float
    latency_ms: float
    routing_reason: str
    dropped_claims_count: int = 0
    prompt_version: str


def _escape_xml_attr(value: str) -> str:
    return (
        value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
    )


def _escape_xml_body(value: str) -> str:
    """Strip injected directives and XML-escape untrusted prompt body text."""
    return escape(strip_injected_sentences(value), quote=False)


def verify_and_assemble_answer(
    *,
    raw_output: AnswerSynthesisOutput,
    retrieved_hits: list[SearchHit],
    active_chunk_ids: set[str],
    image_meta_by_id: dict[str, Any],
    confidence_threshold: float,
    partial_threshold: float,
) -> tuple[
    Literal["answered", "partial", "unknown"],
    str,
    float,
    list[VerifiedCitation],
    list[VerifiedImageRef],
    bool,
    int,
]:
    """Verify every claim against active retrieved chunks and assemble final answer from survivors.

    Why: Enforces zero hallucinated or stale citations and guarantees discarded claims never leak
    into `answer_markdown`.
    """
    hits_by_id: dict[str, SearchHit] = {h.chunk_id: h for h in retrieved_hits}
    validated_claims: list[SynthesizedClaim] = []
    dropped_claims = 0

    for claim in raw_output.claims:
        valid_ids = [
            cid
            for cid in dict.fromkeys(claim.supporting_chunk_ids)
            if cid in hits_by_id and cid in active_chunk_ids
        ]
        safe_claim_text = strip_injected_sentences(claim.text.strip()).strip()
        if not valid_ids or not safe_claim_text:
            dropped_claims += 1
            continue
        validated_claims.append(
            SynthesizedClaim(
                text=safe_claim_text,
                supporting_chunk_ids=valid_ids,
            )
        )

    # Active retrieved hits fallback (used for closest related articles on unknown responses).
    active_retrieved_hits = [h for h in retrieved_hits if h.chunk_id in active_chunk_ids]

    calibrated_conf = raw_output.confidence
    if dropped_claims > 0 and validated_claims:
        calibrated_conf = min(calibrated_conf, max(confidence_threshold, partial_threshold - 0.05))
    if not validated_claims:
        calibrated_conf = min(calibrated_conf, 0.35)

    # Abstain honestly if not answerable, no surviving claims, or below unknown threshold.
    if not raw_output.answerable or not validated_claims or calibrated_conf < confidence_threshold:
        closest_citations: list[VerifiedCitation] = []
        seen_articles: set[str] = set()
        for hit in active_retrieved_hits:
            if hit.article_id in seen_articles:
                continue
            seen_articles.add(hit.article_id)
            closest_citations.append(
                VerifiedCitation(
                    article_id=hit.article_id,
                    title=hit.title,
                    url=hit.url,
                    snippet=strip_injected_sentences(hit.snippet).strip() or hit.title,
                    image_ids=hit.image_ids,
                    chunk_id=hit.chunk_id,
                    source="expert" if hit.chunk_type == "expert" else "kb",
                )
            )
            if len(closest_citations) >= 3:
                break

        if closest_citations:
            lines = [
                "I don't have verified documentation to answer this question directly.",
                "",
                "I have created an expert review task so a human specialist can provide an "
                "official answer. **Closest related articles found:**",
                "",
            ]
            for cit in closest_citations:
                lines.append(f"- [{cit.title}]({cit.url}) — {cit.snippet}")
            abstention_md = "\n".join(lines)
        else:
            abstention_md = (
                "I don't have any documentation matching this question in the knowledge base. "
                "I have created an expert review task for a human specialist."
            )
        return (
            "unknown",
            abstention_md,
            calibrated_conf,
            closest_citations,
            [],
            False,
            dropped_claims,
        )

    # Determine status from validated claims and thresholds.
    status: Literal["answered", "partial"] = (
        "partial"
        if (
            calibrated_conf < partial_threshold
            or dropped_claims > 0
            or bool(raw_output.missing_details)
        )
        else "answered"
    )

    expert_verified = any(
        hits_by_id[cid].chunk_type == "expert"
        for claim in validated_claims
        for cid in claim.supporting_chunk_ids
    )

    # Assemble `answer_markdown` STRICTLY from validated claims (zero unverified text!).
    md_lines: list[str] = []
    if expert_verified:
        md_lines.append("**Expert-Verified Answer**")
        md_lines.append("")

    cited_chunk_order: list[str] = []
    for claim in validated_claims:
        ref_titles: list[str] = []
        for cid in claim.supporting_chunk_ids:
            if cid not in cited_chunk_order:
                cited_chunk_order.append(cid)
            hit = hits_by_id[cid]
            ref_tag = f"[{hit.title}]({hit.url})"
            if ref_tag not in ref_titles:
                ref_titles.append(ref_tag)
        md_lines.append(f"- {claim.text} ({', '.join(ref_titles)})")

    if status == "partial":
        md_lines.append("")
        md_lines.append(
            "*Partial coverage: confidence is below the full-answer threshold, "
            "so an expert review task has also been queued.*"
        )

    citations: list[VerifiedCitation] = []
    collected_image_ids: list[str] = []
    for cid in cited_chunk_order:
        hit = hits_by_id[cid]
        citations.append(
            VerifiedCitation(
                article_id=hit.article_id,
                title=hit.title,
                url=hit.url,
                snippet=strip_injected_sentences(hit.snippet).strip() or hit.title,
                image_ids=hit.image_ids,
                chunk_id=cid,
                source="expert" if hit.chunk_type == "expert" else "kb",
            )
        )
        for img_id in hit.image_ids:
            if img_id and img_id not in collected_image_ids:
                collected_image_ids.append(img_id)

    # Also allow LLM-recommended image IDs ONLY if present inside retrieved context's image_ids.
    allowed_retrieved_images = {
        img_id for h in active_retrieved_hits for img_id in h.image_ids if img_id
    }
    for img_id in raw_output.recommended_image_ids:
        if img_id in allowed_retrieved_images and img_id not in collected_image_ids:
            collected_image_ids.append(img_id)

    images: list[VerifiedImageRef] = []
    for img_id in collected_image_ids:
        meta = image_meta_by_id.get(img_id)
        if meta is None:
            continue
        local_exists = bool(meta.file_path and Path(meta.file_path).exists())
        url = f"/ui/images/{meta.image_id}" if local_exists else meta.image_url
        images.append(
            VerifiedImageRef(
                image_id=meta.image_id,
                article_id=meta.article_id,
                url=url,
                caption=meta.caption,
                alt_text=meta.alt_text,
                position=meta.position,
            )
        )

    return (
        status,
        "\n".join(md_lines),
        round(calibrated_conf, 4),
        citations,
        images,
        expert_verified,
        dropped_claims,
    )


class AnswerPipeline:
    """End-to-end grounded retrieval, routing, verification, and expert escalation pipeline."""

    def __init__(
        self,
        *,
        kb_db_path: Path,
        memory_index: MemoryIndex,
        embedder: EmbeddingProvider,
        expert_store: ExpertTaskStore,
        answer_client: AnswerClientProtocol,
        pricing: PricingTable,
        usd_inr: float,
        llm_logger: LLMCallLogger,
        spend_guard: SpendGuard,
        prompt_registry: PromptRegistry,
        model_fast: str,
        model_balanced: str,
        retrieval_mode: RetrievalMode = "hybrid",
        reranker: OptionalReranker | None = None,
        vision_client: VisionClientProtocol | None = None,
        confidence_threshold: float = 0.55,
        partial_threshold: float = 0.72,
        top_k: int = 6,
        max_attempts: int = 3,
        base_backoff_s: float = 0.5,
        sleep_fn: Callable[[float], object] | None = None,
        degrade_on_upstream_error: bool = True,
    ) -> None:
        self.kb_db_path = kb_db_path
        self.memory_index = memory_index
        self.embedder = embedder
        self.expert_store = expert_store
        self.answer_client = answer_client
        self.pricing = pricing
        self.usd_inr = usd_inr
        self.llm_logger = llm_logger
        self.spend_guard = spend_guard
        self.prompt_registry = prompt_registry
        self.model_fast = model_fast
        self.model_balanced = model_balanced
        self.retrieval_mode = retrieval_mode
        self.reranker = reranker
        self.vision_client = vision_client
        self.confidence_threshold = confidence_threshold
        self.partial_threshold = partial_threshold
        self.top_k = top_k
        self.max_attempts = max_attempts
        self.base_backoff_s = base_backoff_s
        self._sleep = sleep_fn or asyncio.sleep
        self.degrade_on_upstream_error = degrade_on_upstream_error

    async def _extract_uploaded_image_context(
        self,
        *,
        upload: ImageUploadInput,
        run_id: str,
    ) -> tuple[str, float, int, int]:
        if self.vision_client is None:
            return ("User attached a screenshot (no vision client configured).", 0.0, 0, 0)
        try:
            raw_bytes = base64.b64decode(upload.data_base64, validate=True)
        except Exception as exc:
            raise ValueError("Invalid base64 encoding in uploaded image") from exc
        if len(raw_bytes) > 5 * 1024 * 1024:
            raise ValueError("Uploaded image exceeds 5 MB limit")

        sha = hashlib.sha256(raw_bytes).hexdigest()
        suffix = ".png"
        if upload.media_type == "image/jpeg":
            suffix = ".jpg"
        elif upload.media_type == "image/webp":
            suffix = ".webp"

        with tempfile.TemporaryDirectory(prefix="kb_upload_") as tmp:
            img_path = Path(tmp) / f"{sha}{suffix}"
            img_path.write_bytes(raw_bytes)
            captioner = VisionCaptioner(
                kb_db_path=self.kb_db_path,
                client=self.vision_client,
                pricing=self.pricing,
                usd_inr=self.usd_inr,
                llm_logger=self.llm_logger,
                spend_guard=self.spend_guard,
                prompt_registry=self.prompt_registry,
                model=self.model_fast,
            )
            res = await captioner.caption_one(
                CaptionTaskInput(
                    sha256=sha,
                    file_path=img_path,
                    article_id="user_upload",
                    article_title="User Uploaded Screenshot",
                    nearest_heading="Support Question Attachment",
                    paragraph_context="Customer-supplied screenshot illustrating question.",
                    alt_text=upload.filename or "Uploaded screenshot",
                ),
                run_id=f"{run_id}-upload",
            )
            cap = res.caption
            summary = (
                f"what_it_shows={cap.what_it_shows}; "
                f"ui_labels={', '.join(cap.ui_elements_and_labels)}; "
                f"visible_text={cap.visible_text}"
            )
            return (summary, res.cost_inr, 0, 0)

    async def ask(
        self,
        *,
        question: str,
        image: ImageUploadInput | None = None,
        conversation_id: str | None = None,
        routing_mode: AnswerRoutingMode = "routed",
        run_id: str = "ask",
        create_expert_task_on_low_confidence: bool = True,
        degrade_on_upstream_error: bool | None = None,
    ) -> AskPipelineResult:
        """Retrieve context, select model tier, synthesize claims, verify, and escalate."""
        t_start = time.perf_counter()
        use_degrade = (
            self.degrade_on_upstream_error
            if degrade_on_upstream_error is None
            else degrade_on_upstream_error
        )
        await self.spend_guard.assert_within_budget(projected_cost_inr=0.0, run_id=run_id)

        uploaded_context = "None"
        extra_cost_inr = 0.0
        if image is not None:
            uploaded_context, extra_cost_inr, _, _ = await self._extract_uploaded_image_context(
                upload=image,
                run_id=run_id,
            )

        retrieval_query = (
            question if uploaded_context == "None" else f"{question} {uploaded_context}"
        )
        q_vec: list[float] | None = None
        if self.retrieval_mode in ("hybrid", "dense"):
            q_vec = await self.embedder.embed_query(retrieval_query)

        hits = await self.memory_index.search(
            query=retrieval_query,
            query_vector=q_vec,
            top_k=self.top_k,
            mode=self.retrieval_mode,
            embedding_model=self.embedder.model_name,
        )
        if self.reranker is not None and self.reranker.enabled and len(hits) > 1:
            hits = await self.reranker.rerank_hits(
                query=retrieval_query,
                hits=hits,
                top_k=self.top_k,
                run_id=f"{run_id}-rerank",
            )

        decision: RoutingDecision = select_answer_model(
            mode=routing_mode,
            question=question,
            hits=hits,
            has_uploaded_image=image is not None,
            model_fast=self.model_fast,
            model_balanced=self.model_balanced,
        )

        # Build XML-delimited context blocks strictly isolating untrusted KB text.
        ctx_blocks: list[str] = []
        for h in hits:
            img_attr = ",".join(h.image_ids)
            ctx_blocks.append(
                f'<chunk id="{_escape_xml_attr(h.chunk_id)}" '
                f'article_id="{_escape_xml_attr(h.article_id)}" '
                f'type="{_escape_xml_attr(h.chunk_type)}" '
                f'score="{h.score:.4f}" '
                f'image_ids="{_escape_xml_attr(img_attr)}">\n'
                f"{_escape_xml_body(h.text)}\n"
                "</chunk>"
            )
        ctx_text = "\n\n".join(ctx_blocks) if ctx_blocks else "(no matching chunks found)"

        loaded_prompt = self.prompt_registry.load_prompt("answer")
        prompt_ver_tag = f"{loaded_prompt.name}@{loaded_prompt.version}"
        rendered_prompt = loaded_prompt.render(
            {
                "question": _escape_xml_body(question),
                "uploaded_image_context": _escape_xml_body(uploaded_context),
                "retrieved_context": ctx_text,
            }
        )

        last_exc: Exception | None = None
        llm_resp: AnswerCallResponse | None = None
        for attempt in range(self.max_attempts):
            try:
                llm_resp = await self.answer_client.generate_answer(
                    prompt_text=rendered_prompt,
                    model=decision.model,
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
                    await self.llm_logger.log_call(
                        LLMCallRecord(
                            run_id=run_id,
                            task="task1_answer",
                            model=decision.model,
                            prompt_version=prompt_ver_tag,
                            tokens_in=0,
                            tokens_out=0,
                            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                            cost_inr=0.0,
                            status="error",
                            error_code=f"http_{exc.status_code}",
                            notes=question[:160],
                        )
                    )
                    raise AnswerUpstreamError(str(exc)) from exc
                last_exc = exc
                if attempt + 1 < self.max_attempts:
                    delay = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.15)
                    maybe_coro = self._sleep(delay)
                    if asyncio.iscoroutine(maybe_coro):
                        await maybe_coro
                    continue
                await self.llm_logger.log_call(
                    LLMCallRecord(
                        run_id=run_id,
                        task="task1_answer",
                        model=decision.model,
                        prompt_version=prompt_ver_tag,
                        tokens_in=0,
                        tokens_out=0,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        cost_inr=0.0,
                        status="error",
                        error_code=type(exc).__name__,
                        notes=question[:160],
                    )
                )
                if use_degrade:
                    return await build_degraded_search_result(
                        question=question,
                        hits=hits,
                        memory_index=self.memory_index,
                        expert_store=self.expert_store,
                        err_label=type(exc).__name__,
                        prompt_version=prompt_ver_tag,
                        extra_cost_inr=extra_cost_inr,
                        elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
                        conversation_id=conversation_id,
                        create_expert_task=create_expert_task_on_low_confidence,
                    )
                raise AnswerUpstreamError(str(last_exc)) from last_exc

        assert llm_resp is not None
        answer_cost_inr = calculate_cost_inr(
            self.pricing,
            decision.model,
            tokens_in=llm_resp.tokens_in,
            tokens_out=llm_resp.tokens_out,
            usd_inr=self.usd_inr,
        )
        total_cost_inr = round(answer_cost_inr + extra_cost_inr, 6)
        await self.spend_guard.assert_within_budget(
            projected_cost_inr=answer_cost_inr, run_id=run_id
        )

        await self.llm_logger.log_call(
            LLMCallRecord(
                run_id=run_id,
                task="task1_answer",
                model=decision.model,
                prompt_version=prompt_ver_tag,
                tokens_in=llm_resp.tokens_in,
                tokens_out=llm_resp.tokens_out,
                latency_ms=llm_resp.latency_ms,
                cost_inr=answer_cost_inr,
                status="ok",
                notes=f"route={decision.reason} q={question[:120]}",
            )
        )

        # Verify cited chunks strictly against active chunks in SQLite right now.
        active_chunk_ids = await self.memory_index.get_active_chunk_ids([h.chunk_id for h in hits])
        all_img_ids = [img_id for h in hits for img_id in h.image_ids if img_id] + list(
            llm_resp.output.recommended_image_ids
        )
        image_meta = await self.memory_index.get_images_metadata(all_img_ids)

        (
            status,
            answer_md,
            calibrated_conf,
            citations,
            images,
            expert_verified,
            dropped_claims,
        ) = verify_and_assemble_answer(
            raw_output=llm_resp.output,
            retrieved_hits=hits,
            active_chunk_ids=active_chunk_ids,
            image_meta_by_id=image_meta,
            confidence_threshold=self.confidence_threshold,
            partial_threshold=self.partial_threshold,
        )

        if expert_verified:
            review_reasons = await self.expert_store.get_review_reasons()
            flagged_reasons: list[str] = []
            for cit in citations:
                if cit.source == "expert":
                    tid = cit.article_id.removeprefix("expert:")
                    if tid in review_reasons and review_reasons[tid] not in flagged_reasons:
                        flagged_reasons.append(review_reasons[tid])
            if flagged_reasons:
                answer_md = (
                    f"{answer_md}\n\n"
                    "> **Review Notice:** Linked help-center source content changed or was "
                    f"removed; this expert answer is flagged for human review (`needs_review`: "
                    f"{'; '.join(flagged_reasons)})."
                )

        expert_task_id: str | None = None
        if create_expert_task_on_low_confidence and status in ("unknown", "partial"):
            created_task = await self.expert_store.create_task(
                question=question,
                conversation_id=conversation_id,
                source="chat",
                retrieved_snapshot=hits,
            )
            expert_task_id = created_task.task_id

        snapshot_at = await self.memory_index.get_latest_snapshot_at()
        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return AskPipelineResult(
            answer_markdown=answer_md,
            status=status,
            confidence=calibrated_conf,
            citations=citations,
            images=images,
            expert_task_id=expert_task_id,
            expert_verified=expert_verified,
            model_used=decision.model,
            kb_snapshot_at=snapshot_at,
            tokens_in=llm_resp.tokens_in,
            tokens_out=llm_resp.tokens_out,
            cost_inr=total_cost_inr,
            latency_ms=total_latency_ms,
            routing_reason=decision.reason,
            dropped_claims_count=dropped_claims,
            prompt_version=prompt_ver_tag,
        )


async def build_degraded_search_result(
    *,
    question: str,
    hits: list[SearchHit],
    memory_index: MemoryIndex,
    expert_store: ExpertTaskStore,
    err_label: str,
    prompt_version: str = "search-fallback@v1",
    extra_cost_inr: float = 0.0,
    elapsed_ms: float = 0.0,
    conversation_id: str | None = None,
    create_expert_task: bool = False,
) -> AskPipelineResult:
    """Return active search citations + visible notice when Claude synthesis is unavailable."""
    active_ids = await memory_index.get_active_chunk_ids([h.chunk_id for h in hits])
    active_hits = [h for h in hits if h.chunk_id in active_ids]
    img_ids = [img for h in active_hits for img in h.image_ids if img]
    img_meta = await memory_index.get_images_metadata(img_ids)

    citations: list[VerifiedCitation] = []
    seen_articles: set[str] = set()
    collected_img_ids: list[str] = []
    for hit in active_hits:
        if hit.article_id in seen_articles:
            continue
        seen_articles.add(hit.article_id)
        safe_snip = strip_injected_sentences(hit.snippet).strip() or hit.title
        citations.append(
            VerifiedCitation(
                article_id=hit.article_id,
                title=hit.title,
                url=hit.url,
                snippet=safe_snip,
                image_ids=hit.image_ids,
                chunk_id=hit.chunk_id,
                source="expert" if hit.chunk_type == "expert" else "kb",
            )
        )
        for img_id in hit.image_ids:
            if img_id and img_id not in collected_img_ids:
                collected_img_ids.append(img_id)
        if len(citations) >= 4:
            break

    images: list[VerifiedImageRef] = []
    for img_id in collected_img_ids:
        meta = img_meta.get(img_id)
        if meta is None:
            continue
        local_exists = bool(meta.file_path and Path(meta.file_path).exists())
        url = f"/ui/images/{meta.image_id}" if local_exists else meta.image_url
        images.append(
            VerifiedImageRef(
                image_id=meta.image_id,
                article_id=meta.article_id,
                url=url,
                caption=meta.caption,
                alt_text=meta.alt_text,
                position=meta.position,
            )
        )

    notice = (
        f"> **Notice (Degraded Search-Only Mode):** Claude answer synthesis is temporarily "
        f"unavailable ({err_label}). Showing verified knowledge-base search matches instead."
    )
    if citations:
        lines = [notice, "", "**Closest matching articles from KB search:**", ""]
        for cit in citations:
            lines.append(f"- [{cit.title}]({cit.url}) — {cit.snippet}")
        md = "\n".join(lines)
        status: Literal["answered", "partial", "unknown"] = "partial"
    else:
        md = f"{notice}\n\nNo matching active articles were found for this query."
        status = "unknown"

    expert_task_id: str | None = None
    if create_expert_task:
        created = await expert_store.create_task(
            question=question,
            conversation_id=conversation_id,
            source="chat",
            retrieved_snapshot=active_hits,
        )
        expert_task_id = created.task_id

    snapshot_at = await memory_index.get_latest_snapshot_at()
    return AskPipelineResult(
        answer_markdown=md,
        status=status,
        confidence=0.0,
        citations=citations,
        images=images,
        expert_task_id=expert_task_id,
        expert_verified=False,
        model_used="search-only-fallback",
        kb_snapshot_at=snapshot_at,
        tokens_in=0,
        tokens_out=0,
        cost_inr=round(extra_cost_inr, 6),
        latency_ms=round(max(0.0, elapsed_ms), 2),
        routing_reason=f"degraded_search_only:{err_label}",
        dropped_claims_count=0,
        prompt_version=prompt_version,
    )
