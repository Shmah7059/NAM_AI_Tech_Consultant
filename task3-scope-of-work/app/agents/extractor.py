"""Stage 2 (Extractor): map-reduce chunk extraction with quote retention and deduplication."""

from __future__ import annotations

import asyncio
import re

from app.scope.llm_client import ScopeLLMClient
from app.scope.schemas import (
    CandidateRequirement,
    ContradictionFlag,
    ExtractorChunkOutput,
    ExtractorOutput,
    IntakeOutput,
    MergedRequirement,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalized_tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 2}


def _are_similar_requirements(a: MergedRequirement, b: CandidateRequirement) -> bool:
    quote_a = " ".join(a.evidence_quote.lower().split())
    quote_b = " ".join(b.evidence_quote.lower().split())
    if quote_a == quote_b:
        return True
    toks_a = _normalized_tokens(f"{a.title} {a.client_words}")
    toks_b = _normalized_tokens(f"{b.title} {b.client_words}")
    if not toks_a or not toks_b:
        return False
    overlap = len(toks_a & toks_b)
    union = len(toks_a | toks_b)
    return (overlap / union) >= 0.72


async def run_extractor(
    *,
    run_id: str,
    intake: IntakeOutput,
    llm_client: ScopeLLMClient,
    concurrency: int = 4,
) -> tuple[ExtractorOutput, float]:
    """Map over overlapping chunks and reduce into deduplicated requirements with stable IDs."""
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def extract_one(chunk_index: int) -> tuple[int, ExtractorChunkOutput, float]:
        chunk = intake.chunks[chunk_index]
        async with semaphore:
            output, _ver, cost = await llm_client.run_structured(
                run_id=run_id,
                prompt_name="scope_extract",
                variables={
                    "chunk_id": chunk.chunk_id,
                    "topic_label": chunk.topic_label,
                    "turn_start": chunk.turn_start,
                    "turn_end": chunk.turn_end,
                    "chunk_text": chunk.text,
                },
                output_model=ExtractorChunkOutput,
            )
            return chunk_index, output, cost

    results = await asyncio.gather(*(extract_one(i) for i in range(len(intake.chunks))))
    results.sort(key=lambda item: item[0])

    merged: list[MergedRequirement] = []
    contradictions: list[ContradictionFlag] = []
    seen_contradiction_topics: set[str] = set()
    scope_creep_flags: list[str] = []
    seen_creep: set[str] = set()
    total_cost = 0.0

    for idx, chunk_out, cost in results:
        total_cost += cost
        chunk = intake.chunks[idx]
        for cand in chunk_out.requirements:
            quote = cand.evidence_quote.strip() or cand.client_words.strip()
            if not quote:
                continue
            cand_chunk_id = cand.chunk_id or chunk.chunk_id
            matched_existing: MergedRequirement | None = None
            for existing in merged:
                if _are_similar_requirements(existing, cand):
                    matched_existing = existing
                    break
            if matched_existing is not None:
                if cand_chunk_id not in matched_existing.chunk_ids:
                    matched_existing.chunk_ids.append(cand_chunk_id)
                if quote not in matched_existing.merged_quotes:
                    matched_existing.merged_quotes.append(quote)
                matched_existing.vagueness = max(matched_existing.vagueness, cand.vagueness)
                continue

            req_id = f"REQ-{len(merged) + 1:03d}"
            is_creep = cand.requirement_type == "scope_creep" or any(
                k in quote.lower() for k in ("sap erp", "escrow", "quickbooks")
            )
            merged.append(
                MergedRequirement(
                    req_id=req_id,
                    title=cand.title.strip() or f"Requirement {len(merged) + 1}",
                    client_words=cand.client_words.strip() or quote,
                    evidence_quote=quote,
                    speaker=cand.speaker.strip() or "Client",
                    timestamp=cand.timestamp,
                    requirement_type=cand.requirement_type,
                    vagueness=cand.vagueness,
                    vague_reason=cand.vague_reason,
                    chunk_ids=[cand_chunk_id],
                    merged_quotes=[quote],
                    is_scope_creep=is_creep,
                    in_scope=True,
                )
            )

        for contra in chunk_out.contradictions:
            topic_key = contra.topic.strip().lower()
            if topic_key and topic_key not in seen_contradiction_topics:
                seen_contradiction_topics.add(topic_key)
                contra.contradiction_id = f"CON-{len(contradictions) + 1:03d}"
                contradictions.append(contra)

        for flag in chunk_out.scope_creep_flags:
            norm = flag.strip()
            if norm and norm.lower() not in seen_creep:
                seen_creep.add(norm.lower())
                scope_creep_flags.append(norm)

    return (
        ExtractorOutput(
            requirements=merged,
            contradictions=contradictions,
            scope_creep_flags=scope_creep_flags,
        ),
        round(total_cost, 6),
    )
