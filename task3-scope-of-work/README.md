# Task 3 — Meeting-to-Scope (`task3-scope-of-work`)

Async Python + FastAPI + Pydantic v2 + Jinja2 + HTMX service (default port `8003`). Communicates with Task 1 exclusively over its HTTP REST API (`contracts/task1.openapi.yaml`).

## Architecture: Seven-Stage Typed Pipeline

1. **Intake (`app/agents/intake.py`)**: Parses `.txt`, `.vtt`, and `.srt` transcripts, normalizes speakers & timestamps, separates `real_recording` from `synthetic` provenance, flags embedded prompt-injection text as untrusted data, extracts budget hints, and chunks long transcripts into overlapping windows (`CHUNK_TARGET_WORDS=900`, `CHUNK_OVERLAP_TURNS=2`) so beginning, middle, and end requirements remain intact beyond 10,000+ words.
2. **Extractor (`app/agents/extractor.py`)**: Map-reduce chunk extraction using `scope_extract@v1` with bounded concurrency, deduplicating overlaps while keeping stable `REQ-XXX` IDs, verbatim `evidence_quote`, speakers, timestamps, contradictions, and scope-creep flags.
3. **Interrogator (`app/agents/interrogator.py`)**: Uses `scope_interrogate@v1` to produce ranked `blocking` vs `optional` clarification questions with fallback assumptions.
4. **Solution Checker (`app/agents/solution_checker.py`)**: Queries Task 1 `/v1/ask` (with `/v1/search` fallback) over HTTP per requirement, classifying delivery mode into `{native_setting, configuration, ai_assisted_custom, manual_custom, unknown}`. Server rules block any `native_setting` claim lacking a verified Task 1 article citation and degrade gracefully to `unknown` if Task 1 is unreachable.
5. **Estimator (`app/agents/estimator.py`)**: Produces low/likely/high hours, assumptions, dependencies, AI-assisted multiplier (`0.65x`), near-zero effort (`0.25-0.75h`) for verified native settings, configurable hourly rate & risk buffer, and deterministic USD/INR math (`recompute_estimate_totals`).
6. **Proposal Writer (`app/agents/proposal_writer.py`)**: Generates plain-language client proposals with verbatim evidence trace links (`ProposalLineRef`), deliverables, exclusions, timeline, pricing breakdown, assumptions, and next steps.
7. **Reviewer (`app/agents/reviewer.py`)**: Audits zero omitted requirements, valid transcript quotes, verified KB citations for native settings, exact arithmetic, and injection immunity. Triggers at most `MAX_REVISION_LOOPS=2` revisions before escalating unresolved items to human review.

## Long-Context & Provisional Model Routing Strategy

- **Long-context handling**: Transcripts exceeding ~900 words are split by speaker turn with 2-turn overlap and mapped in bounded concurrency (`4` workers), then merged via token similarity and verbatim quote preservation rather than truncating middle sections.
- **Provisional model routing** (pending live Prompt 9 benchmark comparisons):
  - `MODEL_FAST` (`claude-haiku-5-5`): `scope_extract`, `scope_solution_check`
  - `MODEL_BALANCED` (`claude-sonnet-5-5`): `scope_interrogate`, `scope_estimate`, `scope_review`
  - `MODEL_STRONG` (`claude-opus-5-5`): `scope_proposal`

## Approval Gate

All runs start in `draft` and enforce `draft -> in_review -> approved` on the server (`POST /api/runs/{id}/status` and UI controls). Direct export (`GET /api/runs/{id}/export`, `GET /runs/{id}/export`) returns **HTTP 403 Forbidden** until `approved`.

## Local Setup & Commands

```powershell
cd task3-scope-of-work
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"

.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8003
.\.venv\Scripts\ruff check .
.\.venv\Scripts\mypy app tests
.\.venv\Scripts\pytest -v
.\.venv\Scripts\python -m app.scope.eval_synthetic --task1-url http://127.0.0.1:8001
```
