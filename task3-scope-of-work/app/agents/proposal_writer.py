"""Stage 6 (Proposal Writer): plain-language client proposal traced to quotes and math."""

from __future__ import annotations

import json

from app.scope.llm_client import ScopeLLMClient
from app.scope.schemas import (
    EstimatorOutput,
    ExtractorOutput,
    IntakeOutput,
    InterrogatorOutput,
    ProposalDraftText,
    ProposalLineRef,
    ProposalOutput,
    SolutionCheckerOutput,
)


def _render_markdown(
    *,
    project_name: str,
    draft: ProposalDraftText,
    price_summary: str,
    line_refs: list[ProposalLineRef],
    questions: InterrogatorOutput,
) -> str:
    lines = [
        f"# Scope of Work & Proposal: {project_name}",
        "",
        "## Executive Summary",
        draft.executive_summary,
        "",
        "## What We Heard",
    ]
    for item in draft.what_we_heard:
        lines.append(f"- {item}")
    lines.extend(["", "## In-Scope Deliverables"])
    for item in draft.deliverables:
        lines.append(f"- {item}")
    lines.extend(["", "## Traceability & Estimates"])
    for ref in line_refs:
        lines.append(
            f"- **{ref.req_id} — {ref.title}** ({ref.delivery_mode}, {ref.hours_likely:.2f}h est., "
            f'${ref.price_likely_usd:,.2f}): "{ref.evidence_quote}"'
        )
    lines.extend(["", "## Out of Scope / Exclusions"])
    for item in draft.exclusions:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Timeline & Price",
            f"- **Estimated Timeline:** {draft.timeline_weeks}",
            f"- **Investment Breakdown:** {price_summary}",
            "",
            "## Assumptions",
        ]
    )
    for item in draft.assumptions:
        lines.append(f"- {item}")
    if questions.questions:
        lines.extend(["", "## Clarification Questions"])
        for q in questions.questions:
            ans = (
                q.client_answer
                or f"Pending (Assumption if unanswered: {q.assumption_if_unanswered})"
            )
            lines.append(
                f"- **[{q.priority.upper()}] {q.question_id} "
                f"({q.requirement_id}):** {q.question} — _{ans}_"
            )
    lines.extend(["", "## Next Steps"])
    for item in draft.next_steps:
        lines.append(f"- {item}")
    return "\n".join(lines).strip() + "\n"


async def run_proposal_writer(
    *,
    run_id: str,
    project_name: str,
    intake: IntakeOutput,
    extractor: ExtractorOutput,
    interrogator: InterrogatorOutput,
    solutions: SolutionCheckerOutput,
    estimate: EstimatorOutput,
    llm_client: ScopeLLMClient,
    revision_number: int = 1,
    reviewer_feedback: str = "",
) -> tuple[ProposalOutput, float]:
    """Generate a traceable, plain-language proposal synchronized to verified scope & math."""
    req_map = {r.req_id: r for r in extractor.requirements}
    sol_map = {s.requirement_id: s for s in solutions.assessments}

    scope_items_payload: list[dict[str, object]] = []
    excluded_items: list[str] = []
    line_refs: list[ProposalLineRef] = []

    for est_item in estimate.items:
        req = req_map.get(est_item.req_id)
        if req is None:
            continue
        sol = sol_map.get(est_item.req_id)
        if est_item.included:
            scope_items_payload.append(
                {
                    "req_id": est_item.req_id,
                    "title": est_item.title,
                    "delivery_mode": est_item.delivery_mode,
                    "speaker": req.speaker,
                    "timestamp": req.timestamp,
                    "evidence_quote": req.evidence_quote,
                    "adjusted_hours_likely": est_item.adjusted_hours_likely,
                    "price_likely_usd": est_item.price_likely_usd,
                    "citations": [c.article_id for c in (sol.citations if sol else [])],
                }
            )
            line_refs.append(
                ProposalLineRef(
                    req_id=est_item.req_id,
                    title=est_item.title,
                    delivery_mode=est_item.delivery_mode,
                    evidence_quote=req.evidence_quote,
                    hours_likely=est_item.adjusted_hours_likely,
                    price_likely_usd=est_item.price_likely_usd,
                )
            )
        else:
            excluded_items.append(
                f"[{est_item.req_id}] {est_item.title} — "
                f'Excluded from Phase 1 scope (Quote: "{req.evidence_quote}")'
            )

    for flag in extractor.scope_creep_flags:
        if flag not in excluded_items:
            excluded_items.append(flag)
    for contra in extractor.contradictions:
        excluded_items.append(
            f"Policy conflict pending sign-off ({contra.topic}): {contra.resolution_needed}"
        )

    out_payload = {
        "exclusions": excluded_items,
        "contradictions": [c.model_dump() for c in extractor.contradictions],
    }
    questions_payload = [q.model_dump() for q in interrogator.questions]
    totals_payload = estimate.totals.model_dump()

    draft, _ver, cost = await llm_client.run_structured(
        run_id=run_id,
        prompt_name="scope_proposal",
        variables={
            "project_name": project_name,
            "budget_hints_json": json.dumps(intake.budget_hints, ensure_ascii=False),
            "questions_json": json.dumps(questions_payload, ensure_ascii=False),
            "scope_items_json": json.dumps(scope_items_payload, ensure_ascii=False),
            "out_of_scope_json": json.dumps(out_payload, ensure_ascii=False),
            "totals_summary_json": json.dumps(totals_payload, ensure_ascii=False),
            "reviewer_feedback": reviewer_feedback or "None",
        },
        output_model=ProposalDraftText,
    )

    # Guarantee every excluded req_id and scope item remains represented.
    joined_excl = "\n".join(draft.exclusions)
    exclusions = list(draft.exclusions)
    for ex_line in excluded_items:
        req_prefix = ex_line.split("]")[0] if ex_line.startswith("[REQ-") else ex_line[:32]
        if req_prefix not in joined_excl:
            exclusions.append(ex_line)

    merged_draft = draft.model_copy(update={"exclusions": exclusions})
    markdown = _render_markdown(
        project_name=project_name,
        draft=merged_draft,
        price_summary=estimate.totals.formula_summary,
        line_refs=line_refs,
        questions=interrogator,
    )
    return (
        ProposalOutput(
            executive_summary=merged_draft.executive_summary,
            what_we_heard=merged_draft.what_we_heard,
            deliverables=merged_draft.deliverables,
            exclusions=exclusions,
            timeline_weeks=merged_draft.timeline_weeks,
            price_summary=estimate.totals.formula_summary,
            assumptions=merged_draft.assumptions,
            next_steps=merged_draft.next_steps,
            line_refs=line_refs,
            proposal_markdown=markdown,
            revision_number=revision_number,
        ),
        round(cost, 6),
    )
