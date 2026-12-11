"""Stage 5 (Estimator): transparent, inspectable effort & price sizing with live recomputation."""

from __future__ import annotations

import json

from app.scope.llm_client import ScopeLLMClient
from app.scope.schemas import (
    EstimateLineItem,
    EstimateTotals,
    EstimatorDraftOutput,
    EstimatorOutput,
    ExtractorOutput,
    SolutionCheckerOutput,
)


def recompute_estimate_totals(
    *,
    items: list[EstimateLineItem],
    hourly_rate_usd: float,
    ai_assisted_factor: float,
    risk_buffer_pct: float,
    usd_inr: float,
) -> EstimatorOutput:
    """Recompute line-item prices and overall totals deterministically."""
    rebuilt: list[EstimateLineItem] = []
    base_low = 0.0
    base_likely = 0.0
    base_high = 0.0

    for item in items:
        factor = ai_assisted_factor if item.delivery_mode == "ai_assisted_custom" else 1.0
        ai_applied = item.delivery_mode == "ai_assisted_custom"
        adj_low = round(item.hours_low * factor, 2)
        adj_likely = round(item.hours_likely * factor, 2)
        adj_high = round(item.hours_high * factor, 2)

        if item.included:
            price_low = round(adj_low * hourly_rate_usd, 2)
            price_likely = round(adj_likely * hourly_rate_usd, 2)
            price_high = round(adj_high * hourly_rate_usd, 2)
            base_low += adj_low
            base_likely += adj_likely
            base_high += adj_high
        else:
            price_low = 0.0
            price_likely = 0.0
            price_high = 0.0

        rebuilt.append(
            item.model_copy(
                update={
                    "ai_assisted_applied": ai_applied,
                    "adjusted_hours_low": adj_low,
                    "adjusted_hours_likely": adj_likely,
                    "adjusted_hours_high": adj_high,
                    "price_low_usd": price_low,
                    "price_likely_usd": price_likely,
                    "price_high_usd": price_high,
                }
            )
        )

    base_low = round(base_low, 2)
    base_likely = round(base_likely, 2)
    base_high = round(base_high, 2)

    buf_low = round(base_low * risk_buffer_pct, 2)
    buf_likely = round(base_likely * risk_buffer_pct, 2)
    buf_high = round(base_high * risk_buffer_pct, 2)

    tot_low = round(base_low + buf_low, 2)
    tot_likely = round(base_likely + buf_likely, 2)
    tot_high = round(base_high + buf_high, 2)

    usd_low = round(tot_low * hourly_rate_usd, 2)
    usd_likely = round(tot_likely * hourly_rate_usd, 2)
    usd_high = round(tot_high * hourly_rate_usd, 2)
    inr_likely = round(usd_likely * usd_inr, 2)

    formula = (
        f"Base {base_likely:.2f}h + {risk_buffer_pct * 100:.0f}% risk buffer "
        f"({buf_likely:.2f}h) = {tot_likely:.2f}h * ${hourly_rate_usd:.2f}/hr = "
        f"${usd_likely:,.2f} USD (INR {inr_likely:,.2f} at {usd_inr:.2f}/USD)"
    )

    return EstimatorOutput(
        items=rebuilt,
        totals=EstimateTotals(
            hourly_rate_usd=round(hourly_rate_usd, 2),
            ai_assisted_factor=round(ai_assisted_factor, 4),
            risk_buffer_pct=round(risk_buffer_pct, 4),
            base_hours_low=base_low,
            base_hours_likely=base_likely,
            base_hours_high=base_high,
            buffer_hours_low=buf_low,
            buffer_hours_likely=buf_likely,
            buffer_hours_high=buf_high,
            total_hours_low=tot_low,
            total_hours_likely=tot_likely,
            total_hours_high=tot_high,
            total_price_low_usd=usd_low,
            total_price_likely_usd=usd_likely,
            total_price_high_usd=usd_high,
            total_price_likely_inr=inr_likely,
            formula_summary=formula,
        ),
    )


async def run_estimator(
    *,
    run_id: str,
    extractor: ExtractorOutput,
    solutions: SolutionCheckerOutput,
    llm_client: ScopeLLMClient,
    hourly_rate_usd: float,
    ai_assisted_factor: float,
    risk_buffer_pct: float,
    usd_inr: float,
) -> tuple[EstimatorOutput, float]:
    """Generate effort bounds per requirement and compute transparent pricing."""
    sol_map = {a.requirement_id: a for a in solutions.assessments}
    assessed_payload = []
    for req in extractor.requirements:
        sol = sol_map.get(req.req_id)
        assessed_payload.append(
            {
                "req_id": req.req_id,
                "title": req.title,
                "requirement_type": req.requirement_type,
                "delivery_mode": sol.delivery_mode if sol else "unknown",
                "citations_count": len(sol.citations) if sol else 0,
            }
        )

    draft, _ver, cost = await llm_client.run_structured(
        run_id=run_id,
        prompt_name="scope_estimate",
        variables={
            "hourly_rate_usd": hourly_rate_usd,
            "ai_assisted_factor": ai_assisted_factor,
            "risk_buffer_pct": risk_buffer_pct,
            "assessed_requirements_json": json.dumps(assessed_payload, ensure_ascii=False),
        },
        output_model=EstimatorDraftOutput,
    )
    draft_map = {line.req_id: line for line in draft.items}

    raw_items: list[EstimateLineItem] = []
    for req in extractor.requirements:
        sol = sol_map.get(req.req_id)
        mode = sol.delivery_mode if sol else "unknown"
        line = draft_map.get(req.req_id)
        low = line.hours_low if line else 2.0
        likely = line.hours_likely if line else 4.0
        high = line.hours_high if line else 8.0
        # Enforce low <= likely <= high invariant.
        likely = max(low, likely)
        high = max(likely, high)
        if mode == "native_setting":
            low = min(low, 0.5)
            likely = min(likely, 0.75)
            high = min(high, 1.0)

        raw_items.append(
            EstimateLineItem(
                req_id=req.req_id,
                title=req.title,
                delivery_mode=mode,
                in_scope=req.in_scope,
                included=req.in_scope,
                hours_low=round(low, 2),
                hours_likely=round(likely, 2),
                hours_high=round(high, 2),
                assumptions=line.assumptions if line else [],
                dependencies=line.dependencies if line else [],
            )
        )

    estimate = recompute_estimate_totals(
        items=raw_items,
        hourly_rate_usd=hourly_rate_usd,
        ai_assisted_factor=ai_assisted_factor,
        risk_buffer_pct=risk_buffer_pct,
        usd_inr=usd_inr,
    )
    return estimate, round(cost, 6)
