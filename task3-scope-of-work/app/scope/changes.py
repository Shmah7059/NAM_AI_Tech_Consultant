"""Review a meeting's explicit decisions before applying them to an approved scope."""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import BaseModel

from app.agents.estimator import recompute_estimate_totals, run_estimator
from app.agents.intake import run_intake
from app.agents.interrogator import run_interrogator
from app.agents.proposal_writer import run_proposal_writer
from app.agents.reviewer import run_reviewer
from app.agents.solution_checker import run_solution_checker
from app.scope.schemas import (
    ChangeOrderLine,
    ExtractorOutput,
    MergedRequirement,
    ScopeRunRecord,
)

if TYPE_CHECKING:
    from app.scope.service import ScopeService

Kind = Literal["unchanged", "modified", "new", "removed", "out of scope", "conflicting"]


class Decision(BaseModel):
    kind: Kind
    target: str = ""
    quote: str
    needs_confirmation: bool = False


class MatchPlan(BaseModel):
    decisions: list[Decision]


async def suggest(svc: ScopeService, base: ScopeRunRecord, meeting: str) -> MatchPlan:
    assert base.extractor
    intake = run_intake(filename="meeting2.txt", raw_text=meeting, provenance=base.provenance)
    rows: list[Decision] = []
    for turn in intake.turns:
        quote = turn.text.strip()
        if not quote:
            continue
        scores = [
            (SequenceMatcher(None, quote.lower(), r.client_words.lower()).ratio(), r.req_id)
            for r in base.extractor.requirements
        ]
        score, target = max(scores, default=(0.0, ""))
        low = quote.lower()
        kind: Kind = "modified" if score >= 0.5 else "new"
        if "remove" in low or "drop" in low:
            kind = "removed"
        elif "extra" in low or "out of scope" in low:
            kind = "out of scope"
        elif "conflict" in low or "undecided" in low:
            kind = "conflicting"
        elif score == 1:
            kind = "unchanged"
        rows.append(
            Decision(
                kind=kind,
                target=target if kind not in {"new", "out of scope"} else "",
                quote=quote,
                needs_confirmation=0.35 < score < 0.75,
            )
        )
    plan, _, _ = await svc.llm_client.run_structured(
        run_id=base.run_id,
        prompt_name="scope_match",
        variables={
            "meeting": meeting,
            "prior": base.extractor.model_dump_json(),
            "suggestions": MatchPlan(decisions=rows).model_dump_json(),
        },
        output_model=MatchPlan,
    )
    if any(not row.quote.strip() or row.quote not in meeting for row in plan.decisions):
        raise ValueError("A suggested quote was absent from Meeting 2.")
    return plan


async def revise(
    svc: ScopeService,
    base: ScopeRunRecord,
    meeting: str,
    plan: MatchPlan,
    actor: str,
    *,
    full: bool = False,
) -> ScopeRunRecord:
    if base.approval_status != "approved":
        raise ValueError("Approve the baseline before recording follow-up decisions.")
    assert base.extractor and base.estimate and base.solutions and base.proposal
    record = svc.draft_from(base)
    record.raw_transcript += "\n\nMeeting 2\n" + meeting
    record.source_filename = "meetings.txt"
    record.intake = run_intake(
        filename="meetings.txt", raw_text=record.raw_transcript, provenance=record.provenance
    )
    reqs = {r.req_id: r.model_copy(deep=True) for r in base.extractor.requirements}
    old_lines = {line.req_id: line for line in base.estimate.items}
    affected: set[str] = set()
    reviewed: set[str] = set()
    changes: dict[str, Decision] = {}
    for row in plan.decisions:
        if not row.quote.strip() or row.quote not in meeting:
            raise ValueError("Each decision needs an exact quote from Meeting 2.")
        if row.needs_confirmation:
            raise ValueError(
                "Confirm or correct uncertain matches before applying the change plan."
            )
        key = row.target
        if row.kind in {"new", "out of scope"} and not key:
            key = "REQ-" + uuid4().hex[:8]
            reqs[key] = MergedRequirement(
                req_id=key,
                title=row.quote,
                client_words=row.quote,
                evidence_quote=row.quote,
                speaker="Meeting 2",
                vagueness=0.0,
            )
        elif key not in reqs or key in reviewed or row.kind == "new":
            raise ValueError("Select a distinct, valid existing item or choose new.")
        reviewed.add(key)
        changes[key] = row
        if row.kind in {"conflicting", "unchanged"}:
            continue
        affected.add(key)
        if row.kind == "removed":
            del reqs[key]
            continue
        req = reqs[key]
        req.merged_quotes = list(dict.fromkeys([*req.merged_quotes, req.evidence_quote, row.quote]))
        req.title = req.client_words = req.evidence_quote = row.quote
        req.in_scope = row.kind != "out of scope"
        req.is_scope_creep = not req.in_scope
    # Revisit transitive dependents when a prerequisite changes, including a removed item.
    while True:
        impacted = {
            k
            for k, line in old_lines.items()
            if any(
                d in affected
                or any(
                    old_lines[a].title.casefold() in d.casefold()
                    for a in affected
                    if a in old_lines
                )
                for d in line.dependencies
            )
        }
        if impacted <= affected:
            break
        affected.update(impacted)
    if full:
        affected.update(reqs)
    subset = ExtractorOutput(requirements=[r for k, r in reqs.items() if k in affected])
    sols, c1 = await run_solution_checker(
        run_id=record.run_id,
        extractor=subset,
        task1_client=svc.task1_client,
        llm_client=svc.llm_client,
    )
    rates = dict(
        hourly_rate_usd=base.hourly_rate_usd,
        ai_assisted_factor=base.ai_assisted_factor,
        risk_buffer_pct=base.risk_buffer_pct,
        usd_inr=base.usd_inr,
    )
    est, c2 = await run_estimator(
        run_id=record.run_id, extractor=subset, solutions=sols, llm_client=svc.llm_client, **rates
    )
    extras = [req for req in reqs.values() if not req.in_scope and req.req_id in affected]
    change_order_lines: list[ChangeOrderLine] = []
    c_extra = 0.0
    if extras:
        priced_extras, c_extra = await run_estimator(
            run_id=record.run_id,
            extractor=ExtractorOutput(
                requirements=[req.model_copy(update={"in_scope": True}) for req in extras]
            ),
            solutions=sols,
            llm_client=svc.llm_client,
            **rates,
        )
        req_by_id = {req.req_id: req for req in extras}
        change_order_lines = [
            ChangeOrderLine(
                req_id=line.req_id,
                title=line.title,
                evidence_quote=req_by_id[line.req_id].evidence_quote,
                hours_low=line.adjusted_hours_low,
                hours_likely=line.adjusted_hours_likely,
                hours_high=line.adjusted_hours_high,
                price_low_usd=line.price_low_usd,
                price_likely_usd=line.price_likely_usd,
                price_high_usd=line.price_high_usd,
            )
            for line in priced_extras.items
        ]
    sols.assessments.extend(
        a
        for a in base.solutions.assessments
        if a.requirement_id in reqs and a.requirement_id not in affected
    )
    record.solutions = sols
    lines = old_lines | {line.req_id: line for line in est.items}
    record.estimate = recompute_estimate_totals(items=[lines[k] for k in reqs], **rates)
    record.extractor = ExtractorOutput(requirements=list(reqs.values()))
    record.interrogator, c3 = await run_interrogator(
        run_id=record.run_id, extractor=record.extractor, llm_client=svc.llm_client
    )
    record.proposal, c4 = await run_proposal_writer(
        run_id=record.run_id,
        project_name=record.project_name,
        intake=record.intake,
        extractor=record.extractor,
        interrogator=record.interrogator,
        solutions=sols,
        estimate=record.estimate,
        llm_client=svc.llm_client,
        revision_number=base.proposal.revision_number + 1,
    )
    record.review, c5 = await run_reviewer(
        run_id=record.run_id,
        extractor=record.extractor,
        solutions=sols,
        estimate=record.estimate,
        proposal=record.proposal,
        llm_client=svc.llm_client,
        usd_inr=base.usd_inr,
        revision_count=0,
        max_revision_loops=svc.settings.max_revision_loops,
    )
    record.cost_inr = round(c1 + c2 + c_extra + c3 + c4 + c5, 6)
    record.extractor.change_parent = base.run_id
    record.extractor.change_decisions = {k: v.model_dump_json() for k, v in changes.items()}
    record.extractor.change_order_items = change_order_lines
    await svc.store.save_run(record)
    await svc.store.append_event(
        run_id=record.run_id,
        actor=actor,
        action="meeting_reviewed",
        details=json.dumps({"parent": base.run_id, "affected": sorted(affected)}),
    )
    return record
