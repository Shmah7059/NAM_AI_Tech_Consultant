"""Stage 4 (Solution Checker): query Task 1 over HTTP and classify delivery mode."""

from __future__ import annotations

import asyncio
import json

from app.scope.llm_client import ScopeLLMClient
from app.scope.schemas import (
    ExtractorOutput,
    MergedRequirement,
    SolutionAssessment,
    SolutionCheckerOutput,
)
from app.scope.task1_client import Task1Client


async def run_solution_checker(
    *,
    run_id: str,
    extractor: ExtractorOutput,
    task1_client: Task1Client,
    llm_client: ScopeLLMClient,
    concurrency: int = 3,
) -> tuple[SolutionCheckerOutput, float]:
    """Classify every requirement against live Task 1 Knowledge Brain citations."""
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def check_one(idx: int, req: MergedRequirement) -> tuple[int, SolutionAssessment, float]:
        async with semaphore:
            kb_res = await task1_client.lookup_requirement(
                requirement_title=req.title,
                client_words=req.client_words,
                conversation_id=f"{run_id}-{req.req_id}",
            )
            allowed_citations = {c.article_id: c for c in kb_res.citations}
            evidence_payload = {
                "answer_status": kb_res.answer_status,
                "confidence": kb_res.confidence,
                "citations": [c.model_dump() for c in kb_res.citations],
                "steps": kb_res.steps,
                "degraded_notice": kb_res.degraded_notice,
            }
            assessment, _ver, cost = await llm_client.run_structured(
                run_id=run_id,
                prompt_name="scope_solution_check",
                variables={
                    "requirement_json": req.model_dump_json(),
                    "task1_available": str(kb_res.available),
                    "task1_evidence_json": json.dumps(evidence_payload, ensure_ascii=False),
                },
                output_model=SolutionAssessment,
            )

            # Enforce strict anti-hallucination guard: citations must exist in Task 1 HTTP output.
            assessment.requirement_id = req.req_id
            assessment.citations = [
                allowed_citations[c.article_id]
                for c in assessment.citations
                if c.article_id in allowed_citations
            ]
            assessment.kb_available = kb_res.available
            assessment.degraded_notice = kb_res.degraded_notice

            if assessment.delivery_mode == "native_setting" and (
                not assessment.citations or not kb_res.available
            ):
                assessment.delivery_mode = "unknown"
                assessment.needs_clarification = True
                assessment.notes = (
                    f"{assessment.notes} "
                    "[Guardrail: native_setting rejected without verified Task 1 KB citation.]"
                ).strip()

            return idx, assessment, cost

    results = await asyncio.gather(
        *(check_one(i, req) for i, req in enumerate(extractor.requirements))
    )
    results.sort(key=lambda item: item[0])

    assessments = [row[1] for row in results]
    total_cost = sum(row[2] for row in results)
    any_unavailable = any(not a.kb_available for a in assessments)
    first_notice = next((a.degraded_notice for a in assessments if a.degraded_notice), None)

    return (
        SolutionCheckerOutput(
            assessments=assessments,
            task1_available=not any_unavailable,
            degraded_notice=first_notice,
        ),
        round(total_cost, 6),
    )
