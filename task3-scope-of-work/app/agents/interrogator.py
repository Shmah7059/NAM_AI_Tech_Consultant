"""Stage 3 (Interrogator): rank clarification questions with fallback assumptions."""

from __future__ import annotations

import json

from app.scope.llm_client import ScopeLLMClient
from app.scope.schemas import ExtractorOutput, InterrogatorOutput


async def run_interrogator(
    *,
    run_id: str,
    extractor: ExtractorOutput,
    llm_client: ScopeLLMClient,
) -> tuple[InterrogatorOutput, float]:
    """Generate ranked blocking vs optional senior consultant clarification questions."""
    reqs_payload = [
        req.model_dump(
            include={
                "req_id",
                "title",
                "client_words",
                "requirement_type",
                "vagueness",
                "vague_reason",
            }
        )
        for req in extractor.requirements
    ]
    contras_payload = [c.model_dump() for c in extractor.contradictions]

    output, _ver, cost = await llm_client.run_structured(
        run_id=run_id,
        prompt_name="scope_interrogate",
        variables={
            "requirements_json": json.dumps(reqs_payload, ensure_ascii=False),
            "contradictions_json": json.dumps(contras_payload, ensure_ascii=False),
        },
        output_model=InterrogatorOutput,
    )

    priority_order = {"blocking": 0, "optional": 1}
    sorted_qs = sorted(
        output.questions,
        key=lambda q: (priority_order.get(q.priority, 2), q.rank),
    )
    for idx, q in enumerate(sorted_qs, start=1):
        q.rank = idx
        if not q.question_id.strip():
            q.question_id = f"Q-{idx:03d}"

    return InterrogatorOutput(questions=sorted_qs), round(cost, 6)
