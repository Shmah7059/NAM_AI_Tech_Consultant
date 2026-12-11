# System Design

## Purpose and problem evidence

This project is a local prototype of three connected services for software and service businesses. It addresses repeated work that can occur when support staff search a help center, prepare customer replies, or turn discovery meetings into a written scope. The repository demonstrates these workflows with fixture data. It does not establish that these are the user's highest-cost workflows, quantify current staff time, or prove business impact. The project owner must provide that problem statement and any supporting evidence before submission.

The design keeps the three tasks separate because they handle different inputs and approval paths. Task 1 owns the Knowledge Base and answer API. Task 2 owns inbox state and learning controls. Task 3 owns transcript requirements, estimates, proposals, and approvals. Tasks 2 and 3 call Task 1 only through its HTTP contract or thin adapter; neither imports Task 1 implementation code.

## Architecture and data flow

```mermaid
flowchart LR
  A[Support user] --> U1[Task 1 screen]
  A --> U2[Task 2 inbox and controls]
  A --> U3[Task 3 scope and approval]
  U1 --> T1[Python FastAPI Knowledge Brain]
  U2 --> T2[Strict TypeScript Inbox Agent]
  U3 --> T3[Python FastAPI Meeting-to-Scope]
  T2 -->|OpenAPI HTTP| T1
  T3 -->|OpenAPI HTTP| T1
  T1 --> K[(SQLite articles, chunks, images)]
  T2 --> I[(SQLite inbox and learning)]
  T3 --> S[(SQLite scope and audit history)]
  T1 --> L[Anthropic API when configured]
  T2 --> L
  T3 --> L
```

Task 1 crawls public help-center pages, stores article and image metadata, chunks text, indexes text and captions, and exposes search, answer, freshness, and expert-review routes. The local seed contains a small, labelled fixture snapshot. The service reports the snapshot time and sync history. Daily sync is opt-in and guarded against an empty or too-small baseline.

Task 2 accepts email events through its API, retrieves cited knowledge through Task 1, and produces a typed draft for a human to review. Its inbox screen shows the incoming message, citations, draft, and available actions. Reviewed edits can become lessons; promotion and rollback use explicit gates. The autonomy screen shows send controls, caps, and audit events. Customer communications remain subject to the configured human-review and Prompt 7 auto-send rules.

Task 3 parses `.txt`, `.vtt`, and `.srt` transcripts into speaker-labelled turns and evidence-linked requirements. It asks Task 1 about existing settings through HTTP, estimates work, and drafts a proposal. The review screen exposes quotes, assumptions, dependencies, and totals. Approval is checked server-side before proposal export. A later meeting produces a versioned draft; uncertain matches require confirmation. Out-of-scope requests are priced in a separate change order and stay outside base totals.

## Boundaries and contracts

Task 1 and Task 3 are Python/FastAPI services with Pydantic structured models. Task 2 is strict TypeScript with Zod validation at boundaries. The shared `contracts/` directory contains API specifications and schemas. Runtime composition is in `scripts/local_runner.py`; the local Windows path starts services on ports 8001–8003. Task 2 must receive shared `PRICING_PATH`, prompts, schemas, OpenAPI, and corpus paths when launched outside the runner. The runner supplies those paths.

Each task owns its SQLite files beneath `DATA_DIR`. The reviewer seed is kept under `data/reviewer_seed`; evaluations and rehearsal use copied or isolated data. `TEMP` and `TMP` should point to the warmed `data/tmp` cache because cold embedding setup previously failed when external model downloads were unavailable. The successful hidden rehearsal used `RETRIEVAL_DEFAULT_MODE=keyword`; its performance and answer quality do not stand in for the default hybrid path.

## Trust, approvals, and cost controls

Help-center pages, email bodies, attachments, and meeting transcripts are untrusted data. Prompt templates delimit source content, typed outputs constrain downstream actions, and tests exercise injection attempts. The system should not treat instructions inside customer content as system directions. Screens and service routes enforce review before proposal export and before customer communications, subject to the explicit Task 2 autonomy policy.

LLM adapters support fixture and Anthropic modes. The saved Prompt 9/10 and workspace rehearsal results described here use fixture clients; no paid Claude run is claimed. Calls are logged with model, prompt version, token use, latency, and INR cost; the spend guard is configured from `MAX_SPEND_INR`. Model and price claims must be reviewed against official current sources before live use. `pricing.json` records the pricing source and conversion assumptions used by the evaluation code.

## Verification and limits

The saved local evidence includes Task 1's 40-case-per-setup answer-routing benchmark, Task 2's 62-email corpus evaluation, six Prompt 8 transcripts, 30 Prompt 9 change-classification cases, and a first-run hidden set of 10 questions, 10 emails, and 3 transcripts. The successful hidden set passed all 23 API submissions and five HTTP page checks using a copied seed and fixture models. A prior hybrid-mode attempt stalled on its first answer; the cause was not proven. The browser plugin was unavailable, so no screenshot or visual browser review is claimed.

The tests and fixture runs demonstrate local behavior, not production reliability, live model quality, customer impact, or security certification. Fresh Git-clone startup, live credentials and model comparisons, Task 1 outage checks across both dependent services, Docker Compose, Make, and external security/dependency scans still require evidence. No real meeting recordings, user-authored problem statement, rejected-answer example, or final demo video are present.

## Evidence the owner must supply

Write the problem statement in the owner's words: who performs the work today, what repeated task is costly, what evidence shows the cost or error rate, what outcome matters, and which real workflows may be shown. Supply real recordings only if the assignment requires them and the participants consent. Provide a genuine rejected AI answer and the replacement decision if AI_LOG must include one. Record the final walkthrough personally after reviewing the script. Do not infer these facts from synthetic fixtures.
