from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.memory.index import SearchHit

RoutingTier = Literal["fast", "balanced"]
AnswerRoutingMode = Literal["routed", "fast", "balanced"]

_COMPLEX_MARKERS = (
    "compare",
    "difference",
    "versus",
    " vs ",
    "and also",
    "step by step",
    "step-by-step",
    "workflow",
    "troubleshooting",
    "diagnose",
    "exception",
    "extra mile",
    "policy",
    "contradict",
    "proration",
)


@dataclass(frozen=True)
class RoutingDecision:
    """Recorded model routing choice with transparent deterministic signals."""

    model: str
    tier: RoutingTier
    reason: str
    signals: dict[str, object]


def select_answer_model(
    *,
    mode: AnswerRoutingMode,
    question: str,
    hits: list[SearchHit],
    has_uploaded_image: bool,
    model_fast: str,
    model_balanced: str,
) -> RoutingDecision:
    """Choose fast vs balanced model explicitly based on query complexity and retrieval signals.

    Why: Single-topic lookups and verified expert Q&A hits resolve cleanly on `model_fast`,
    while uploaded screenshots, multi-article comparisons, or ambiguous low-spread retrieval
    escalate to `model_balanced` for stricter reasoning and abstention judgment.
    """
    top_score = float(hits[0].score) if hits else 0.0
    has_expert_top = bool(hits and hits[0].chunk_type == "expert")
    word_count = len(question.split())
    lowered = f" {question.lower()} "
    matched_markers = [m.strip() for m in _COMPLEX_MARKERS if m in lowered]
    multi_question = question.count("?") > 1

    signals: dict[str, object] = {
        "mode": mode,
        "word_count": word_count,
        "top_rrf_score": round(top_score, 4),
        "has_uploaded_image": has_uploaded_image,
        "has_expert_top": has_expert_top,
        "matched_markers": matched_markers,
        "multi_question": multi_question,
    }

    if mode == "fast":
        return RoutingDecision(
            model=model_fast,
            tier="fast",
            reason="forced_fast_mode",
            signals=signals,
        )
    if mode == "balanced":
        return RoutingDecision(
            model=model_balanced,
            tier="balanced",
            reason="forced_balanced_mode",
            signals=signals,
        )

    reasons: list[str] = []
    if has_uploaded_image:
        reasons.append("uploaded_image")
    if word_count > 16:
        reasons.append("long_question")
    if multi_question:
        reasons.append("multi_question")
    if matched_markers:
        reasons.append(f"complex_markers:{','.join(matched_markers)}")
    if not has_expert_top and top_score < 0.032:
        reasons.append("low_rrf_consensus")
    if not hits:
        reasons.append("empty_retrieval")

    if reasons and not (has_expert_top and not has_uploaded_image and not multi_question):
        return RoutingDecision(
            model=model_balanced,
            tier="balanced",
            reason="+".join(reasons),
            signals=signals,
        )

    return RoutingDecision(
        model=model_fast,
        tier="fast",
        reason="expert_hit_fast" if has_expert_top else "simple_focused_query",
        signals=signals,
    )
