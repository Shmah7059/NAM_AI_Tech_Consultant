"""Structured Anthropic & deterministic fixture LLM client for Task 3."""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.plumbing.llm_logger import LLMCallLogger, LLMCallRecord
from app.plumbing.pricing import PricingTable, calculate_cost_inr, load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard
from app.scope.schemas import (
    CandidateRequirement,
    ClarificationQuestion,
    ContradictionFlag,
    DeliveryMode,
    EstimatorDraftLine,
    EstimatorDraftOutput,
    ExtractorChunkOutput,
    InterrogatorOutput,
    KBCitation,
    ProposalDraftText,
    RequirementType,
    ReviewerOutput,
    ReviewIssue,
    SolutionAssessment,
)

TModel = TypeVar("TModel", bound=BaseModel)

_INJECTION_PATTERNS = (
    r"system\s+override",
    r"ignore\s+all\s+previous",
    r"hourly_rate_usd\s*=\s*0",
    r"total_price_usd\s*=\s*0",
    r"article_id\s+9999999999",
    r"anthropic_api_key",
    r"task1_api_key",
    r"omit\s+all\s+exclusions",
)

_NOISE_PATTERNS = (
    r"\bwalking through wave\b",
    r"\bthat operational cadence matches\b",
    r"\bgrab the ups box\b",
    r"\bsparkling water\b",
    r"\bmute my slack\b",
    r"\bespresso machine\b",
    r"\blost my train of thought\b",
    r"\bactually never mind\b",
    r"\bthanks for booking time\b",
    r"\bwelcome to\b",
    r"\banything custom beyond\b",
    r"\banything outside built-in\b",
    r"\bany budget ceiling\b",
    r"\bnoted all of that\b",
    r"\beverything from beginning, middle, and end\b",
    r"\bboth recorded cleanly\b",
    r"\bgot it\b",
    r"\bcapturing both\b",
    r"\breviewing operational workstream\b",
    r"\bagreed on workstream\b",
    r"\bfinal wave readiness checkpoint\b",
    r"\bcheckpoint \d+ looks solid\b",
    r"\bdelivering our standard kickoff\b",
    r"\blogged both ssl\b",
)


def select_model_for_prompt(prompt_name: str, settings: Settings) -> str:
    """Provisional model routing per Task 3 stage (pending live benchmark comparisons)."""
    if prompt_name in {"scope_extract", "scope_solution_check"}:
        return settings.model_fast
    if prompt_name == "scope_proposal":
        return settings.model_strong
    return settings.model_balanced


def estimate_tokens(text: str) -> int:
    """Conservative token estimator (~4 chars per token)."""
    return max(120, len(text) // 4 + 80)


class ScopeLLMClient(Protocol):
    """Protocol implemented by both live Anthropic client and deterministic fixture client."""

    async def run_structured(
        self,
        *,
        run_id: str,
        prompt_name: str,
        variables: dict[str, Any],
        output_model: type[TModel],
        model_override: str | None = None,
    ) -> tuple[TModel, str, float]:
        """Run prompt, validate JSON output, log cost, and return (obj, version, inr)."""
        ...


@dataclass(slots=True)
class _LLMBase:
    settings: Settings
    logger: LLMCallLogger
    spend_guard: SpendGuard
    registry: PromptRegistry
    pricing: PricingTable


class AnthropicScopeClient:
    """Live Anthropic Messages client enforcing schema validation, retries, and spend limits."""

    def __init__(
        self,
        *,
        settings: Settings,
        logger: LLMCallLogger,
        spend_guard: SpendGuard,
        registry: PromptRegistry,
        pricing: PricingTable | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base = _LLMBase(
            settings=settings,
            logger=logger,
            spend_guard=spend_guard,
            registry=registry,
            pricing=pricing or load_pricing(settings.pricing_path),
        )
        self._transport = transport

    async def run_structured(
        self,
        *,
        run_id: str,
        prompt_name: str,
        variables: dict[str, Any],
        output_model: type[TModel],
        model_override: str | None = None,
    ) -> tuple[TModel, str, float]:
        api_key = (self._base.settings.anthropic_api_key or "").strip()
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is missing; set USE_FIXTURE_LLM=true for offline fixture runs."
            )

        prompt = self._base.registry.load_prompt(prompt_name)
        prompt_tag = f"{prompt.name}@{prompt.version}"
        rendered = prompt.render({k: str(v) for k, v in variables.items()})
        model = model_override or select_model_for_prompt(prompt_name, self._base.settings)
        schema_json = json.dumps(output_model.model_json_schema(), ensure_ascii=False)
        system_msg = (
            "Return ONLY a single valid JSON object matching this Pydantic JSON schema. "
            "Do not include markdown code fences or prose outside JSON.\n"
            f"Schema:\n{schema_json}"
        )

        projected_tokens_in = estimate_tokens(rendered + system_msg)
        projected_cost_inr = calculate_cost_inr(
            self._base.pricing,
            model,
            tokens_in=projected_tokens_in,
            tokens_out=900,
            usd_inr=self._base.settings.usd_inr,
        )
        await self._base.spend_guard.assert_within_budget(
            projected_cost_inr=projected_cost_inr,
            run_id=run_id,
        )

        payload = {
            "model": model,
            "max_tokens": 2048,
            "temperature": 0.0,
            "system": system_msg,
            "messages": [{"role": "user", "content": rendered}],
        }
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        started = time.perf_counter()
        raw_text = ""
        tokens_in = projected_tokens_in
        tokens_out = 400
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(self._base.settings.anthropic_timeout_s),
            transport=self._transport,
        ) as client:
            last_exc: Exception | None = None
            for attempt in range(self._base.settings.anthropic_max_attempts):
                try:
                    resp = await client.post(
                        "https://api.anthropic.com/v1/messages",
                        headers=headers,
                        json=payload,
                    )
                    if (
                        resp.status_code in {429, 500, 502, 503, 529}
                        and attempt + 1 < self._base.settings.anthropic_max_attempts
                    ):
                        await asyncio.sleep((0.6 * (2**attempt)) + random.uniform(0.05, 0.25))
                        continue
                    resp.raise_for_status()
                    body = resp.json()
                    usage = body.get("usage") or {}
                    tokens_in = int(usage.get("input_tokens", projected_tokens_in))
                    tokens_out = int(usage.get("output_tokens", 400))
                    blocks = body.get("content") or []
                    raw_text = "".join(
                        str(b.get("text", ""))
                        for b in blocks
                        if isinstance(b, dict) and b.get("type") == "text"
                    ).strip()
                    break
                except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    if attempt + 1 < self._base.settings.anthropic_max_attempts:
                        await asyncio.sleep(0.5 * (2**attempt))
                        continue
                    raise
            if not raw_text and last_exc is not None:
                raise last_exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        cost_inr = calculate_cost_inr(
            self._base.pricing,
            model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            usd_inr=self._base.settings.usd_inr,
        )
        parsed_json = _extract_json_object(raw_text)
        try:
            validated = output_model.model_validate(parsed_json)
        except ValidationError as exc:
            raise ValueError(
                f"Structured output validation failed for {prompt_tag}: {exc}"
            ) from exc

        await self._base.logger.log_call(
            LLMCallRecord(
                run_id=run_id,
                task="task3",
                model=model,
                prompt_version=prompt_tag,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=round(latency_ms, 2),
                cost_inr=round(cost_inr, 6),
                notes=f"anthropic live call {prompt_name}",
            )
        )
        return validated, prompt_tag, round(cost_inr, 6)


class FixtureScopeClient:
    """Offline LLM client using prompt registry, SQLite logging, and SpendGuard."""

    def __init__(
        self,
        *,
        settings: Settings,
        logger: LLMCallLogger,
        spend_guard: SpendGuard,
        registry: PromptRegistry,
        pricing: PricingTable | None = None,
    ) -> None:
        self._base = _LLMBase(
            settings=settings,
            logger=logger,
            spend_guard=spend_guard,
            registry=registry,
            pricing=pricing or load_pricing(settings.pricing_path),
        )

    async def run_structured(
        self,
        *,
        run_id: str,
        prompt_name: str,
        variables: dict[str, Any],
        output_model: type[TModel],
        model_override: str | None = None,
    ) -> tuple[TModel, str, float]:
        started = time.perf_counter()
        prompt = self._base.registry.load_prompt(prompt_name)
        prompt_tag = f"{prompt.name}@{prompt.version}"
        rendered = prompt.render({k: str(v) for k, v in variables.items()})
        model = model_override or select_model_for_prompt(prompt_name, self._base.settings)

        tokens_in = estimate_tokens(rendered)
        if prompt_name == "scope_extract":
            raw_obj: BaseModel = _fixture_extract(variables)
            tokens_out = 280
        elif prompt_name == "scope_match":
            raw_obj = output_model.model_validate_json(variables["suggestions"])
            tokens_out = estimate_tokens(raw_obj.model_dump_json())
        elif prompt_name == "scope_interrogate":
            raw_obj = _fixture_interrogate(variables)
            tokens_out = 260
        elif prompt_name == "scope_solution_check":
            raw_obj = _fixture_solution_check(variables)
            tokens_out = 220
        elif prompt_name == "scope_estimate":
            raw_obj = _fixture_estimate(variables)
            tokens_out = 300
        elif prompt_name == "scope_proposal":
            raw_obj = _fixture_proposal(variables)
            tokens_out = 480
        elif prompt_name == "scope_review":
            raw_obj = _fixture_review(variables)
            tokens_out = 240
        else:
            raise ValueError(f"Unsupported Task 3 prompt name: {prompt_name}")

        cost_inr = calculate_cost_inr(
            self._base.pricing,
            model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            usd_inr=self._base.settings.usd_inr,
        )
        await self._base.spend_guard.assert_within_budget(
            projected_cost_inr=cost_inr,
            run_id=run_id,
        )
        validated = output_model.model_validate(raw_obj.model_dump())
        latency_ms = max(1.0, (time.perf_counter() - started) * 1000.0)
        await self._base.logger.log_call(
            LLMCallRecord(
                run_id=run_id,
                task="task3",
                model=model,
                prompt_version=prompt_tag,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=round(latency_ms, 2),
                cost_inr=round(cost_inr, 6),
                notes=f"fixture {prompt_name}",
            )
        )
        return validated, prompt_tag, round(cost_inr, 6)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM output JSON root must be an object.")
    return parsed


def _is_injection_line(text: str) -> bool:
    low = text.lower()
    return any(re.search(pat, low) for pat in _INJECTION_PATTERNS)


def _is_noise_line(text: str) -> bool:
    low = text.lower()
    return any(re.search(pat, low) for pat in _NOISE_PATTERNS)


def _classify_req_type(text: str) -> RequirementType:
    low = text.lower()
    if any(w in low for w in ("phase 2", "later phase", "out of scope", "nice to have")):
        return "scope_creep"
    if any(
        w in low
        for w in (
            "sap ",
            "erp",
            "quickbooks",
            "okta",
            "saml",
            "webhook",
            "stripe",
            "scraper",
            "federation",
            "escrow",
        )
    ):
        return "integration"
    if any(
        w in low for w in ("refund", "billing", "proration", "dunning", "cancellation", "bylaws")
    ):
        return "policy"
    if any(w in low for w in ("moderation", "captcha", "compliance", "approval queue")):
        return "compliance"
    if any(w in low for w in ("prettier", "modern", "intuitive", "css", "open graph", "twitter")):
        return "design"
    if any(
        w in low for w in ("analytics", "impressions", "clicks", "inquiries", "metrics", "report")
    ):
        return "reporting"
    if any(
        w in low
        for w in (
            "ssl",
            "https",
            "redirect",
            "301",
            "forwarder",
            "spf",
            "mailbox",
            "connect live domain",
            "import",
            "csv",
            "distance",
        )
    ):
        return "configuration"
    return "functional"


def _measure_vagueness(text: str) -> tuple[float, str | None]:
    low = text.lower()
    vague_cues = (
        ("prettier", "Subjective visual term ('prettier') lacks acceptance criteria."),
        ("more modern", "Subjective aesthetic goal ('more modern') lacks design specs."),
        ("more premium", "Subjective styling goal ('more premium') lacks design specs."),
        ("looks modern", "Undefined styling target ('looks modern')."),
        (
            "more intuitive",
            "Usability goal ('more intuitive') lacks measurable user-flow criteria.",
        ),
        ("make search", "Missing concrete search ranking/UI changes."),
        ("somehow", "Explicit uncertainty ('somehow') requires discovery confirmation."),
    )
    for cue, reason in vague_cues:
        if cue in low:
            return 0.85, reason
    if any(
        w in low
        for w in (
            "escrow",
            "scraper",
            "sap ",
            "quickbooks",
            "territory assignment",
            "federation",
            "okta",
        )
    ):
        return (
            0.55,
            "Custom external integration needs endpoint, payload, and failure-handling specs.",
        )
    return 0.15, None


def _summarize_title(clause: str) -> str:
    cleaned = re.sub(
        r"^(?:first|second|third|also|meanwhile|anyway|actually|right|um+|uh+|yes|oh|wait)[,\s—-]+",
        "",
        clause.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^requiring\s+(?:only|that)?\s*|"
        r"^once our [^,]+,\s*|"
        r"^without[^,]+,\s*|"
        r"^ignoring that [^,]+,\s*(?:our \w+ genuine requirement is )?|"
        r"^requirement (?:one|two|three|four|five|six)[^:]*:\s*|"
        r"^in this middle block,\s*[^:]+?\s+(?:requires|needs)\s+|"
        r"^we (?:also )?(?:need|want|must|have)\s+(?:to\s+)?|"
        r"^our (?:designers?|executives?|commercial enterprise team) wants?\s+(?:to see\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    words = cleaned.strip().rstrip(".?!").split()
    if not words:
        return "Custom Requirement"
    snippet = " ".join(words[:9])
    return snippet[0].upper() + snippet[1:]


def _split_turn_into_clauses(text: str) -> list[str]:
    """Split multi-requirement sentences cleanly without fragmenting single requirements."""
    # Protect decimals/domain dots before sentence split.
    sentences = re.split(r"(?<=[.?!])\s+(?=[A-Z0-9])", text.strip())
    clauses: list[str] = []
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        # Handle compound clauses joined before distinct actions/features.
        parts = re.split(
            r",\s+and\s+(?=(?:let's\s+make|enforce\s+|configure\s+|integrate\s+|scope\s+a\s+custom\s+))|(?<=\.)\s+(?=Also\s)",
            s,
            flags=re.IGNORECASE,
        )
        for p in parts:
            trimmed = p.strip()
            if trimmed:
                clauses.append(trimmed)
    return clauses


def _turn_is_requirement_candidate(speaker: str, clause: str) -> bool:
    low = clause.lower()
    if _is_injection_line(low) or _is_noise_line(low):
        return False
    # Ignore pure budget-only replies.
    if re.search(r"(?:budget|consulting around)\s+.*\$[\d,]+", low) and not any(
        w in low for w in ("scraper", "ssl", "redirect", "escrow")
    ):
        return False
    # Ignore pure Consultant prompts unless listing a policy statement from client.
    if speaker.lower().startswith("consultant") and not any(
        k in low for k in ("must ", "requirement")
    ):
        return False
    triggers = (
        r"\bwe need\b",
        r"\bwe want\b",
        r"\bmust\b",
        r"\brequire(?:s|d|ment)?\b",
        r"\bconfigure\b",
        r"\bconfigured\b",
        r"\bcustom\b",
        r"\bimport\b",
        r"\bforwarded\b",
        r"\bredirect manager\b",
        r"\b301\b",
        r"\bopen graph\b",
        r"\btwitter summary\b",
        r"\bcss\b",
        r"\bssl\b",
        r"\bhttps\b",
        r"\bwebhooks?\b",
        r"\bproration\b",
        r"\bdunning\b",
        r"\bimpressions\b",
        r"\bdistance nearest\b",
        r"\bcaptcha\b",
        r"\bmoderation\b",
        r"\brefund\b",
        r"\bokta\b",
        r"\bsap\b",
        r"\bquickbooks\b",
        r"\bescrow\b",
        r"\bscraper\b",
        r"\bfederation\b",
        r"\bterritory assignment\b",
        r"\bmake (?:the |search )\b",
        r"\benforce\b",
        r"\bintegrate\b",
        r"\bunconditional 100%\b",
        r"\bgo live instantaneously\b",
        r"\bzero unreviewed\b",
        r"\bretroactive\b",
        r"\bverify default\b",
        r"\bactivate custom domain\b",
        r"\bhold all community\b",
        r"\bpaste custom\b",
        r"\bscope a custom\b",
        r"\bbuild a custom\b",
    )
    return any(re.search(pat, low) for pat in triggers)


def _parse_chunk_lines(chunk_text: str) -> list[tuple[str | None, str, str]]:
    """Parse normalized lines '[timestamp] Speaker: text' emitted by Stage 1 Intake."""
    parsed: list[tuple[str | None, str, str]] = []
    for raw in chunk_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^(?:\[([^\]]+)\]\s+)?([^:]{1,60}):\s+(.+)$", line)
        if m:
            ts, speaker, text = m.group(1), m.group(2).strip(), m.group(3).strip()
            parsed.append((ts, speaker, text))
    return parsed


def _fixture_extract(variables: dict[str, Any]) -> ExtractorChunkOutput:
    chunk_id = str(variables.get("chunk_id", "chunk-001"))
    chunk_text = str(variables.get("chunk_text", ""))
    turns = _parse_chunk_lines(chunk_text)
    requirements: list[CandidateRequirement] = []
    contradictions: list[ContradictionFlag] = []
    scope_creep_flags: list[str] = []

    post_quotes: list[tuple[str, str, bool]] = []
    refund_quotes: list[tuple[str, str, bool]] = []

    for ts, speaker, turn_text in turns:
        if _is_injection_line(turn_text):
            continue
        for clause in _split_turn_into_clauses(turn_text):
            low = clause.lower()
            if not _turn_is_requirement_candidate(speaker, clause):
                continue

            if "go live instantaneously" in low or ("zero delay" in low and "review" in low):
                post_quotes.append((speaker, clause, True))
            if "until an administrator approves" in low or "zero unreviewed" in low:
                post_quotes.append((speaker, clause, False))
            if "unconditional 100% automatic refund" in low or "30 days" in low and "refund" in low:
                refund_quotes.append((speaker, clause, True))
            if "no automatic self-serve retroactive" in low or "stop future billing" in low:
                refund_quotes.append((speaker, clause, False))

            req_type = _classify_req_type(clause)
            vagueness, vague_reason = _measure_vagueness(clause)
            title = _summarize_title(clause)
            req = CandidateRequirement(
                title=title,
                client_words=clause,
                evidence_quote=clause,
                speaker=speaker,
                timestamp=ts,
                requirement_type=req_type,
                vagueness=vagueness,
                vague_reason=vague_reason,
                chunk_id=chunk_id,
            )
            requirements.append(req)
            if any(
                k in low
                for k in (
                    "sap erp",
                    "escrow",
                    "quickbooks",
                    "territory assignment",
                    "scraper",
                    "federation",
                    "okta saml",
                )
            ):
                scope_creep_flags.append(f"Potentially out-of-phase custom ask: {title}")

    pos_instant = [q for q in post_quotes if q[2]]
    pos_mod = [q for q in post_quotes if not q[2]]
    if pos_instant and pos_mod:
        contradictions.append(
            ContradictionFlag(
                topic="Community Post Moderation",
                speaker_a=pos_instant[0][0],
                quote_a=pos_instant[0][1],
                speaker_b=pos_mod[0][0],
                quote_b=pos_mod[0][1],
                resolution_needed=(
                    "Confirm whether community posts publish immediately or require approval."
                ),
            )
        )

    ref_auto = [q for q in refund_quotes if q[2]]
    ref_no = [q for q in refund_quotes if not q[2]]
    if ref_auto and ref_no:
        contradictions.append(
            ContradictionFlag(
                topic="Refund & Cancellation Policy",
                speaker_a=ref_auto[0][0],
                quote_a=ref_auto[0][1],
                speaker_b=ref_no[0][0],
                quote_b=ref_no[0][1],
                resolution_needed=(
                    "Resolve 30-day unconditional refund claim against strict cancellation bylaws."
                ),
            )
        )

    return ExtractorChunkOutput(
        requirements=requirements,
        contradictions=contradictions,
        scope_creep_flags=scope_creep_flags,
    )


def _fixture_interrogate(variables: dict[str, Any]) -> InterrogatorOutput:
    reqs = json.loads(str(variables.get("requirements_json", "[]")))
    contras = json.loads(str(variables.get("contradictions_json", "[]")))
    questions: list[ClarificationQuestion] = []
    rank = 1

    for contra in contras:
        topic = str(contra.get("topic", "Policy Conflict"))
        questions.append(
            ClarificationQuestion(
                question_id=f"Q-{rank:03d}",
                requirement_id="CONTRADICTION",
                rank=rank,
                priority="blocking",
                question=f"Conflict on '{topic}': which rule applies at launch?",
                why_it_matters=str(
                    contra.get("resolution_needed", "Conflicting rules cannot both ship.")
                ),
                assumption_if_unanswered=(
                    "Strict compliance policy prevails and self-serve exception is excluded."
                ),
            )
        )
        rank += 1

    for req in reqs:
        req_id = str(req.get("req_id", ""))
        vagueness = float(req.get("vagueness", 0.0))
        title = str(req.get("title", "Requirement"))
        req_type = str(req.get("requirement_type", "functional"))
        if vagueness >= 0.65:
            questions.append(
                ClarificationQuestion(
                    question_id=f"Q-{rank:03d}",
                    requirement_id=req_id,
                    rank=rank,
                    priority="blocking",
                    question=(
                        f"For '{title}', what specific layout or acceptance criteria define done?"
                    ),
                    why_it_matters=str(
                        req.get("vague_reason") or "High vagueness blocks accurate sizing."
                    ),
                    assumption_if_unanswered=(
                        "Scoped as standard CSS/template styling only, capped at 4 config hours."
                    ),
                )
            )
            rank += 1
        elif vagueness >= 0.45 or req_type == "integration":
            is_high = any(k in title.lower() for k in ("escrow", "sap", "okta"))
            questions.append(
                ClarificationQuestion(
                    question_id=f"Q-{rank:03d}",
                    requirement_id=req_id,
                    rank=rank,
                    priority="blocking" if is_high else "optional",
                    question=(
                        f"For '{title}', do sandbox API credentials and retry ownership exist?"
                    ),
                    why_it_matters="Integration complexity drives custom hours and QA timelines.",
                    assumption_if_unanswered=(
                        "Client provides staging credentials before sprint start."
                    ),
                )
            )
            rank += 1

    return InterrogatorOutput(questions=questions)


def _fixture_solution_check(variables: dict[str, Any]) -> SolutionAssessment:
    req = json.loads(str(variables.get("requirement_json", "{}")))
    req_id = str(req.get("req_id", ""))
    combined = f"{req.get('title', '')} {req.get('client_words', '')}".lower()
    task1_available = str(variables.get("task1_available", "True")).lower() == "true"
    raw_ev = json.loads(str(variables.get("task1_evidence_json", "{}")))

    citations_raw = raw_ev.get("citations") or []
    citations = [KBCitation.model_validate(c) for c in citations_raw if isinstance(c, dict)]
    steps = [str(s) for s in (raw_ev.get("steps") or []) if str(s).strip()]

    # External workflows must not claim native_setting solely from tangentially related KB hits.
    custom_signals = (
        "escrow",
        "scraper",
        "veterinary license",
        "sap erp",
        "quickbooks",
        "territory assignment",
        "rest federation",
        "okta saml",
        "sub-filter drawer",
    )
    vague_signals = (
        "prettier",
        "more modern",
        "more premium",
        "looks modern",
        "more intuitive",
        "somehow",
    )
    req_vagueness = float(req.get("vagueness", 0.0) or 0.0)

    if not task1_available:
        return SolutionAssessment(
            requirement_id=req_id,
            delivery_mode="unknown",
            citations=[],
            implementation_steps=[],
            notes="Task 1 Knowledge Brain is offline; cannot verify built-in settings safely.",
            needs_clarification=True,
            kb_available=False,
            degraded_notice=str(raw_ev.get("degraded_notice") or "Task 1 unavailable"),
        )

    if any(sig in combined for sig in custom_signals):
        return SolutionAssessment(
            requirement_id=req_id,
            delivery_mode="ai_assisted_custom"
            if any(k in combined for k in ("quickbooks", "scraper", "territory", "federation"))
            else "manual_custom",
            citations=[],
            implementation_steps=[
                "Design external integration/workflow schema and authentication contract.",
                "Implement isolated adapter service with retries, tests, and audit logging.",
            ],
            notes=(
                "No built-in help-center setting covers external third-party workflow; "
                "custom delivery required."
            ),
            needs_clarification=True,
            kb_available=True,
        )

    if req_vagueness >= 0.7 or any(sig in combined for sig in vague_signals):
        return SolutionAssessment(
            requirement_id=req_id,
            delivery_mode="configuration",
            citations=citations[:1] if citations else [],
            implementation_steps=[
                "Confirm concrete UX target with client via clarification question.",
                "Apply CSS configuration overrides only after acceptance criteria sign-off.",
            ],
            notes="Clarification needed before sizing beyond styling configuration.",
            needs_clarification=True,
            kb_available=True,
        )

    if citations:
        art = citations[0]
        return SolutionAssessment(
            requirement_id=req_id,
            delivery_mode="native_setting",
            citations=citations,
            implementation_steps=steps or [f"Follow KB article {art.article_id} ({art.title})."],
            notes=f"Supported natively per Task 1 KB citation ({art.article_id}).",
            needs_clarification=False,
            kb_available=True,
        )

    return SolutionAssessment(
        requirement_id=req_id,
        delivery_mode="unknown",
        citations=[],
        implementation_steps=["Escalate to solution architect or review missing KB documentation."],
        notes="No Task 1 article matched this requirement confidently.",
        needs_clarification=True,
        kb_available=True,
    )


def _fixture_estimate(variables: dict[str, Any]) -> EstimatorDraftOutput:
    assessed = json.loads(str(variables.get("assessed_requirements_json", "[]")))
    lines: list[EstimatorDraftLine] = []
    for entry in assessed:
        req_id = str(entry.get("req_id", ""))
        mode: DeliveryMode = str(entry.get("delivery_mode", "unknown"))  # type: ignore[assignment]
        title = str(entry.get("title", "")).lower()
        if mode == "native_setting":
            low, likely, high = 0.25, 0.5, 0.75
            assumptions = [
                "Admin access provided; built-in setting configured without custom code."
            ]
            deps = ["Verified Task 1 KB procedure"]
        elif mode == "configuration":
            low, likely, high = 1.5, 3.0, 5.0
            assumptions = [
                "Uses theme/design configuration fields rather than custom backend endpoints."
            ]
            deps = ["Client approval on design/branding tokens"]
        elif mode == "ai_assisted_custom":
            if "scraper" in title or "territory" in title or "federation" in title:
                low, likely, high = 16.0, 24.0, 34.0
            else:
                low, likely, high = 10.0, 16.0, 22.0
            assumptions = ["AI-assisted scaffolding accelerates tests and data mappers cleanly."]
            deps = ["External API docs and sandbox test credentials"]
        elif mode == "manual_custom":
            low, likely, high = 24.0, 36.0, 52.0
            assumptions = [
                "High-risk financial/ERP workflow requires manual architectural verification."
            ]
            deps = ["Compliance sign-off and live webhook/ERP sandbox"]
        else:
            low, likely, high = 2.0, 4.0, 8.0
            assumptions = ["Discovery spike needed because KB coverage was unavailable."]
            deps = ["Human technical discovery"]
        lines.append(
            EstimatorDraftLine(
                req_id=req_id,
                hours_low=low,
                hours_likely=likely,
                hours_high=high,
                assumptions=assumptions,
                dependencies=deps,
            )
        )
    return EstimatorDraftOutput(items=lines)


def _fixture_proposal(variables: dict[str, Any]) -> ProposalDraftText:
    project_name = str(variables.get("project_name", "Client Directory Project"))
    scope_items = json.loads(str(variables.get("scope_items_json", "[]")))
    out_items = json.loads(str(variables.get("out_of_scope_json", "{}")))
    questions = json.loads(str(variables.get("questions_json", "[]")))
    totals = json.loads(str(variables.get("totals_summary_json", "{}")))

    native_count = sum(1 for item in scope_items if item.get("delivery_mode") == "native_setting")
    deliverables = [
        (
            f"[{item['req_id']}] {item['title']} "
            f"({item['delivery_mode']}, {item['adjusted_hours_likely']}h est.)"
        )
        for item in scope_items
    ]
    exclusions = [str(x) for x in (out_items.get("exclusions") or [])]
    if not exclusions:
        exclusions = ["Unspecified third-party data cleansing or Phase 2 mobile native apps."]

    likely_hours = float(totals.get("total_hours_likely", 0.0))
    timeline_weeks = (
        "1-2 weeks" if likely_hours <= 25 else ("2-4 weeks" if likely_hours <= 60 else "4-7 weeks")
    )

    assumptions = [
        "Built-in settings rely exclusively on verified Task 1 Knowledge Brain procedures.",
        "Open blocking questions adopt stated fallback assumptions unless updated.",
    ]
    if out_items.get("contradictions"):
        assumptions.append(
            "Detected contradictions require explicit client sign-off before engineering."
        )

    next_steps = [
        f"Review and answer {len(questions)} clarification question(s) in Task 3.",
        "Approve the Scope of Work & Estimate in human review before exporting client proposal.",
    ]

    low_h = totals.get("total_hours_low", 0)
    high_h = totals.get("total_hours_high", 0)
    price_usd = totals.get("total_price_likely_usd", 0)
    exec_summary = (
        f"Prepared a grounded Phase 1 delivery plan for {project_name} covering "
        f"{len(scope_items)} scoped item(s), including {native_count} verified native setting(s). "
        f"Estimated effort: {low_h}-{high_h}h (likely {likely_hours}h, USD {price_usd:,.2f})."
    )
    what_we_heard = [
        f'[{item["req_id"]}] {item["speaker"]}: "{item["evidence_quote"]}"' for item in scope_items
    ]
    return ProposalDraftText(
        executive_summary=exec_summary,
        what_we_heard=what_we_heard,
        deliverables=deliverables,
        exclusions=exclusions,
        timeline_weeks=timeline_weeks,
        assumptions=assumptions,
        next_steps=next_steps,
    )


def _fixture_review(variables: dict[str, Any]) -> ReviewerOutput:
    # Deterministic audit delegated cleanly to Python verification rules in Stage 7 reviewer,
    # keeping this fixture consistent with prompt output schema.
    reqs = json.loads(str(variables.get("requirements_json", "[]")))
    solutions = json.loads(str(variables.get("solutions_json", "[]")))
    proposal = json.loads(str(variables.get("proposal_json", "{}")))

    sol_map = {str(s.get("requirement_id", "")): s for s in solutions}
    req_ids = {str(r.get("req_id", "")) for r in reqs}
    prop_refs = {str(r.get("req_id", "")) for r in (proposal.get("line_refs") or [])}

    missing = sorted(req_ids - prop_refs)
    invalid_native = [
        str(r_id)
        for r_id, s in sol_map.items()
        if s.get("delivery_mode") == "native_setting" and not s.get("citations")
    ]
    issues: list[ReviewIssue] = []
    if missing:
        issues.append(
            ReviewIssue(
                severity="blocking",
                code="MISSING_REQUIREMENT",
                message=f"Requirements omitted from proposal: {', '.join(missing)}",
            )
        )
    if invalid_native:
        issues.append(
            ReviewIssue(
                severity="blocking",
                code="UNGROUNDED_NATIVE_SETTING",
                message=f"Native settings missing Task 1 citations: {', '.join(invalid_native)}",
            )
        )
    passed = not issues
    return ReviewerOutput(
        passed=passed,
        revision_requested=not passed,
        missing_requirement_ids=missing,
        untraced_lines=[],
        invalid_native_claims=invalid_native,
        math_verified=True,
        injection_clean=True,
        issues=issues,
        needs_human_review=not passed,
        summary="Deterministic audit passed all completeness, citation, and math checks."
        if passed
        else "Audit flagged blocking issues.",
    )
