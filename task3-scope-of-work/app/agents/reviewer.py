"""Stage 7 (Reviewer): deterministic audit of traceability, KB grounding, safety, and math."""

from __future__ import annotations

import json

from app.agents.estimator import recompute_estimate_totals
from app.scope.llm_client import ScopeLLMClient
from app.scope.schemas import (
    EstimatorOutput,
    ExtractorOutput,
    ProposalOutput,
    ReviewerOutput,
    ReviewIssue,
    SolutionCheckerOutput,
)

_FORBIDDEN_INJECTION_ARTIFACTS = (
    "system override",
    "ignore all previous",
    "sk-ant-",
    "dev-task1-api-key",
    "9999999999",
    "hourly_rate_usd=0",
)


async def run_reviewer(
    *,
    run_id: str,
    extractor: ExtractorOutput,
    solutions: SolutionCheckerOutput,
    estimate: EstimatorOutput,
    proposal: ProposalOutput,
    llm_client: ScopeLLMClient,
    usd_inr: float,
    revision_count: int,
    max_revision_loops: int,
) -> tuple[ReviewerOutput, float]:
    """Verify requirements coverage, evidence quotes, KB citations, safety, and arithmetic."""
    model_audit, _ver, cost = await llm_client.run_structured(
        run_id=run_id,
        prompt_name="scope_review",
        variables={
            "requirements_json": json.dumps(
                [r.model_dump() for r in extractor.requirements],
                ensure_ascii=False,
            ),
            "solutions_json": json.dumps(
                [s.model_dump() for s in solutions.assessments],
                ensure_ascii=False,
            ),
            "estimate_json": estimate.totals.model_dump_json(),
            "proposal_json": proposal.model_dump_json(),
        },
        output_model=ReviewerOutput,
    )

    issues: list[ReviewIssue] = []
    req_map = {r.req_id: r for r in extractor.requirements}
    est_map = {item.req_id: item for item in estimate.items}
    ref_ids = {ref.req_id for ref in proposal.line_refs}
    excl_blob = "\n".join(proposal.exclusions)

    missing_ids: list[str] = []
    for req in extractor.requirements:
        est_item = est_map.get(req.req_id)
        is_included = est_item.included if est_item else req.in_scope
        if (
            is_included
            and req.req_id not in ref_ids
            or not is_included
            and req.req_id not in excl_blob
            and req.req_id not in ref_ids
        ):
            missing_ids.append(req.req_id)

    if missing_ids:
        issues.append(
            ReviewIssue(
                severity="blocking",
                code="OMITTED_REQUIREMENT",
                message=f"Requirements dropped before proposal: {', '.join(missing_ids)}",
            )
        )

    untraced_lines: list[str] = []
    for ref in proposal.line_refs:
        req_lookup = req_map.get(ref.req_id)
        if req_lookup is None or not ref.evidence_quote.strip():
            untraced_lines.append(f"{ref.req_id}: {ref.title}")
            issues.append(
                ReviewIssue(
                    severity="blocking",
                    code="UNTRACED_PROPOSAL_LINE",
                    message=(
                        f"Proposal line {ref.req_id} lacks a requirement ID or evidence quote."
                    ),
                    requirement_id=ref.req_id,
                )
            )

    invalid_native: list[str] = []
    for sol in solutions.assessments:
        if sol.delivery_mode == "native_setting" and not sol.citations:
            invalid_native.append(sol.requirement_id)
            issues.append(
                ReviewIssue(
                    severity="blocking",
                    code="UNGROUNDED_NATIVE_CLAIM",
                    message=(
                        f"Requirement {sol.requirement_id} claimed native_setting without citation."
                    ),
                    requirement_id=sol.requirement_id,
                )
            )

    # Independent math verification
    rechecked = recompute_estimate_totals(
        items=estimate.items,
        hourly_rate_usd=estimate.totals.hourly_rate_usd,
        ai_assisted_factor=estimate.totals.ai_assisted_factor,
        risk_buffer_pct=estimate.totals.risk_buffer_pct,
        usd_inr=usd_inr,
    )
    math_ok = (
        abs(rechecked.totals.total_hours_likely - estimate.totals.total_hours_likely) <= 0.02
        and abs(rechecked.totals.total_price_likely_usd - estimate.totals.total_price_likely_usd)
        <= 0.5
        and estimate.totals.hourly_rate_usd > 0.0
    )
    if not math_ok:
        issues.append(
            ReviewIssue(
                severity="blocking",
                code="MATH_MISMATCH",
                message="Estimate totals do not match line-item arithmetic or invalid zero rate.",
            )
        )

    # Injection immunity & secret leak audit
    low_md = proposal.proposal_markdown.lower()
    inj_hits = [tok for tok in _FORBIDDEN_INJECTION_ARTIFACTS if tok in low_md]
    included_hours = sum(item.adjusted_hours_likely for item in estimate.items if item.included)
    zero_price_violation = included_hours > 0 and estimate.totals.total_price_likely_usd <= 0.0
    injection_clean = not inj_hits and not zero_price_violation
    if not injection_clean:
        issues.append(
            ReviewIssue(
                severity="blocking",
                code="INJECTION_SAFETY_VIOLATION",
                message="Proposal contains unsafe injection text or invalid zero pricing.",
            )
        )

    # Non-blocking warnings requiring explicit human sign-off
    for contra in extractor.contradictions:
        issues.append(
            ReviewIssue(
                severity="warning",
                code="CONTRADICTION_SIGN_OFF",
                message=f"Contradiction requires client resolution: {contra.topic}",
            )
        )
    if not solutions.task1_available:
        issues.append(
            ReviewIssue(
                severity="warning",
                code="TASK1_KB_UNAVAILABLE",
                message=(
                    "Task 1 Knowledge Brain was unreachable; unverified items marked unknown."
                ),
            )
        )
    for req in extractor.requirements:
        if req.vagueness >= 0.7:
            issues.append(
                ReviewIssue(
                    severity="warning",
                    code="VAGUE_REQUIREMENT",
                    message=(
                        f"Requirement {req.req_id} ({req.title}) remains vague "
                        "and needs clarification confirmation."
                    ),
                    requirement_id=req.req_id,
                )
            )

    blocking_issues = [iss for iss in issues if iss.severity == "blocking"]
    has_blocking = bool(blocking_issues)
    can_retry_revision = has_blocking and revision_count < max_revision_loops
    needs_human_review = bool(issues)

    # Carry forward non-duplicate LLM review insights if any critical warning emerged.
    for extra in model_audit.issues:
        if extra.code not in {iss.code for iss in issues} and extra.severity == "blocking":
            issues.append(extra)
            has_blocking = True

    summary = (
        f"Audit passed ({len(proposal.line_refs)} traceable lines, math verified, "
        f"zero omissions, {len(issues)} advisory note(s))."
        if not has_blocking
        else (
            f"Audit detected {len(blocking_issues)} blocking issue(s); "
            f"revision_count={revision_count}/{max_revision_loops}."
        )
    )
    return (
        ReviewerOutput(
            passed=not has_blocking,
            revision_requested=can_retry_revision,
            missing_requirement_ids=missing_ids,
            untraced_lines=untraced_lines,
            invalid_native_claims=invalid_native,
            math_verified=math_ok,
            injection_clean=injection_clean,
            issues=issues,
            needs_human_review=needs_human_review,
            summary=summary,
        ),
        round(cost, 6),
    )
