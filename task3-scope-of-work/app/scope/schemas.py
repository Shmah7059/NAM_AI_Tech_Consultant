"""Typed Pydantic v2 schemas for the Task 3 Meeting-to-Scope pipeline and API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TranscriptFormat = Literal["txt", "vtt", "srt"]
Provenance = Literal["real_recording", "synthetic"]
DeliveryMode = Literal[
    "native_setting",
    "configuration",
    "ai_assisted_custom",
    "manual_custom",
    "unknown",
]
RequirementType = Literal[
    "functional",
    "integration",
    "configuration",
    "design",
    "policy",
    "compliance",
    "reporting",
    "scope_creep",
    "other",
]
ApprovalStatus = Literal["draft", "in_review", "approved"]
PipelineStage = Literal[
    "intake",
    "extractor",
    "interrogator",
    "solution_checker",
    "estimator",
    "proposal_writer",
    "reviewer",
    "complete",
]
RunLifecycleStatus = Literal["pending", "running", "interrupted", "completed", "failed"]


class SpeakerTurn(BaseModel):
    """Normalized speaker turn extracted by Stage 1 Intake."""

    index: int
    speaker: str
    timestamp: str | None = None
    text: str


class TranscriptChunk(BaseModel):
    """Topic-grouped overlapping transcript chunk for map-reduce extraction."""

    chunk_id: str
    topic_label: str
    turn_start: int
    turn_end: int
    word_count: int
    text: str


class IntakeOutput(BaseModel):
    """Stage 1 structured output."""

    transcript_format: TranscriptFormat
    provenance: Provenance
    total_words: int
    speakers: list[str]
    turns: list[SpeakerTurn]
    chunks: list[TranscriptChunk]
    budget_hints: list[str] = Field(default_factory=list)
    injection_alerts: list[str] = Field(default_factory=list)


class CandidateRequirement(BaseModel):
    """Per-chunk extracted requirement before map-reduce deduplication."""

    req_id: str = ""
    title: str
    client_words: str
    evidence_quote: str
    speaker: str
    timestamp: str | None = None
    requirement_type: RequirementType = "functional"
    vagueness: float = Field(ge=0.0, le=1.0)
    vague_reason: str | None = None
    chunk_id: str = ""


class ContradictionFlag(BaseModel):
    """Conflicting client statements detected in the transcript."""

    contradiction_id: str = ""
    topic: str
    quote_a: str
    speaker_a: str = ""
    quote_b: str
    speaker_b: str = ""
    resolution_needed: str


class ExtractorChunkOutput(BaseModel):
    """JSON-schema validated output from `scope_extract` prompt per chunk."""

    requirements: list[CandidateRequirement] = Field(default_factory=list)
    contradictions: list[ContradictionFlag] = Field(default_factory=list)
    scope_creep_flags: list[str] = Field(default_factory=list)


class MergedRequirement(BaseModel):
    """Deduplicated canonical requirement produced by Stage 2 map-reduce merge."""

    req_id: str
    title: str
    client_words: str
    evidence_quote: str
    speaker: str
    timestamp: str | None = None
    requirement_type: RequirementType = "functional"
    vagueness: float = Field(ge=0.0, le=1.0)
    vague_reason: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    merged_quotes: list[str] = Field(default_factory=list)
    is_scope_creep: bool = False
    in_scope: bool = True


class ChangeOrderLine(BaseModel):
    """Priced extra work kept outside the approved base estimate."""

    req_id: str
    title: str
    evidence_quote: str
    hours_low: float = Field(ge=0.0)
    hours_likely: float = Field(ge=0.0)
    hours_high: float = Field(ge=0.0)
    price_low_usd: float = Field(ge=0.0)
    price_likely_usd: float = Field(ge=0.0)
    price_high_usd: float = Field(ge=0.0)


class ExtractorOutput(BaseModel):
    """Stage 2 deduplicated output."""

    change_parent: str = ""
    change_decisions: dict[str, str] = Field(default_factory=dict)
    change_order_items: list[ChangeOrderLine] = Field(default_factory=list)

    requirements: list[MergedRequirement] = Field(default_factory=list)
    contradictions: list[ContradictionFlag] = Field(default_factory=list)
    scope_creep_flags: list[str] = Field(default_factory=list)


class ClarificationQuestion(BaseModel):
    """Ranked senior consultant clarification question with fallback assumption."""

    question_id: str
    requirement_id: str
    rank: int = Field(ge=1)
    priority: Literal["blocking", "optional"]
    question: str
    why_it_matters: str
    assumption_if_unanswered: str
    client_answer: str | None = None


class InterrogatorOutput(BaseModel):
    """Stage 3 output."""

    questions: list[ClarificationQuestion] = Field(default_factory=list)


class KBCitation(BaseModel):
    """Verified Task 1 Knowledge Brain article citation."""

    article_id: str
    title: str
    url: str
    snippet: str
    image_ids: list[str] = Field(default_factory=list)


class SolutionAssessment(BaseModel):
    """Stage 4 feasibility classification anchored to Task 1 evidence."""

    requirement_id: str
    delivery_mode: DeliveryMode
    citations: list[KBCitation] = Field(default_factory=list)
    implementation_steps: list[str] = Field(default_factory=list)
    notes: str = ""
    needs_clarification: bool = False
    kb_available: bool = True
    degraded_notice: str | None = None


class SolutionCheckerOutput(BaseModel):
    """Stage 4 aggregate output."""

    assessments: list[SolutionAssessment] = Field(default_factory=list)
    task1_available: bool = True
    degraded_notice: str | None = None


class EstimatorDraftLine(BaseModel):
    """Raw estimator sizing returned by the LLM before deterministic math."""

    req_id: str
    hours_low: float = Field(ge=0.0)
    hours_likely: float = Field(ge=0.0)
    hours_high: float = Field(ge=0.0)
    assumptions: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)


class EstimatorDraftOutput(BaseModel):
    """Structured LLM output for `scope_estimate`."""

    items: list[EstimatorDraftLine] = Field(default_factory=list)


class EstimateLineItem(BaseModel):
    """Inspectable line item in Stage 5 estimate table."""

    req_id: str
    title: str
    delivery_mode: DeliveryMode
    in_scope: bool = True
    included: bool = True
    hours_low: float = Field(ge=0.0)
    hours_likely: float = Field(ge=0.0)
    hours_high: float = Field(ge=0.0)
    ai_assisted_applied: bool = False
    adjusted_hours_low: float = Field(default=0.0, ge=0.0)
    adjusted_hours_likely: float = Field(default=0.0, ge=0.0)
    adjusted_hours_high: float = Field(default=0.0, ge=0.0)
    price_low_usd: float = Field(default=0.0, ge=0.0)
    price_likely_usd: float = Field(default=0.0, ge=0.0)
    price_high_usd: float = Field(default=0.0, ge=0.0)
    assumptions: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)


class EstimateTotals(BaseModel):
    """Deterministic arithmetic summary for totals & UI rate editing."""

    hourly_rate_usd: float = Field(gt=0.0)
    ai_assisted_factor: float = Field(gt=0.1, le=1.0)
    risk_buffer_pct: float = Field(ge=0.0, le=0.5)
    base_hours_low: float
    base_hours_likely: float
    base_hours_high: float
    buffer_hours_low: float
    buffer_hours_likely: float
    buffer_hours_high: float
    total_hours_low: float
    total_hours_likely: float
    total_hours_high: float
    total_price_low_usd: float
    total_price_likely_usd: float
    total_price_high_usd: float
    total_price_likely_inr: float
    formula_summary: str


class EstimatorOutput(BaseModel):
    """Stage 5 complete estimate table and totals."""

    items: list[EstimateLineItem] = Field(default_factory=list)
    totals: EstimateTotals


class ProposalDraftText(BaseModel):
    """Structured narrative sections returned by `scope_proposal`."""

    executive_summary: str
    what_we_heard: list[str]
    deliverables: list[str]
    exclusions: list[str]
    timeline_weeks: str
    assumptions: list[str]
    next_steps: list[str]


class ProposalLineRef(BaseModel):
    """Explicit traceability link from proposal line back to requirement and quote."""

    req_id: str
    title: str
    delivery_mode: DeliveryMode
    evidence_quote: str
    hours_likely: float
    price_likely_usd: float


class ProposalOutput(BaseModel):
    """Stage 6 client-ready proposal output."""

    executive_summary: str
    what_we_heard: list[str]
    deliverables: list[str]
    exclusions: list[str]
    timeline_weeks: str
    price_summary: str
    assumptions: list[str]
    next_steps: list[str]
    line_refs: list[ProposalLineRef] = Field(default_factory=list)
    proposal_markdown: str
    revision_number: int = Field(default=1, ge=1)


class ReviewIssue(BaseModel):
    """Single defect or ambiguity surfaced by Stage 7 Reviewer."""

    severity: Literal["blocking", "warning"]
    code: str
    message: str
    requirement_id: str | None = None


class ReviewerOutput(BaseModel):
    """Stage 7 quality & safety gate output."""

    passed: bool
    revision_requested: bool
    missing_requirement_ids: list[str] = Field(default_factory=list)
    untraced_lines: list[str] = Field(default_factory=list)
    invalid_native_claims: list[str] = Field(default_factory=list)
    math_verified: bool
    injection_clean: bool
    issues: list[ReviewIssue] = Field(default_factory=list)
    needs_human_review: bool
    summary: str


class ScopeAuditEvent(BaseModel):
    """Audit trail row for state changes, human edits, interrupts, and approvals."""

    event_id: int | None = None
    run_id: str
    actor: str
    action: str
    details: str
    created_at: str


class ScopeRunRecord(BaseModel):
    """Full persisted Task 3 run state supporting resume, edit, and approval gates."""

    run_id: str
    project_name: str
    source_filename: str
    transcript_format: TranscriptFormat
    provenance: Provenance
    raw_transcript: str
    lifecycle_status: RunLifecycleStatus
    approval_status: ApprovalStatus
    current_stage: PipelineStage
    completed_stages: list[PipelineStage] = Field(default_factory=list)
    revision_count: int = 0
    hourly_rate_usd: float
    ai_assisted_factor: float
    risk_buffer_pct: float
    usd_inr: float
    cost_inr: float = 0.0
    latency_ms: float = 0.0
    error_message: str | None = None
    approved_by: str | None = None
    approved_at: str | None = None
    created_at: str
    updated_at: str
    intake: IntakeOutput | None = None
    extractor: ExtractorOutput | None = None
    interrogator: InterrogatorOutput | None = None
    solutions: SolutionCheckerOutput | None = None
    estimate: EstimatorOutput | None = None
    proposal: ProposalOutput | None = None
    review: ReviewerOutput | None = None
