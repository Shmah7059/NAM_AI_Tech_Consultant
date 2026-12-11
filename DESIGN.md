# Design notes

## Problem

This repository combines three small services for a software services consultant. The Knowledge Brain answers questions using a help-center index and citations. The Inbox Agent prepares customer replies and can learn from reviewed edits. Meeting-to-Scope extracts requirements from meeting text, checks existing settings through Task 1, estimates work, and produces an approval-gated proposal.

Before final submission, write the problem section in your own words. What repeated customer task costs you the most time? Who performs it today? What evidence shows the current process is slow or error-prone? What would a successful first version save or improve? Which real workflows and data may be shown to evaluators?

## Architecture

```mermaid
flowchart LR
  UI1[Knowledge Brain screen] --> T1[Task 1 Python API and KB]
  UI2[Inbox screen] --> T2[Task 2 strict TypeScript service]
  UI3[Meeting scope screen] --> T3[Task 3 Python service]
  T2 -->|HTTP contract| T1
  T3 -->|HTTP contract| T1
  T1 --> KB[(SQLite and indexed help center)]
  T2 --> DB2[(Inbox SQLite)]
  T3 --> DB3[(Scope and approval SQLite)]
  T1 --> Anthropic[Anthropic API]
  T2 --> Anthropic
  T3 --> Anthropic
```

The runtime boundaries follow the shared OpenAPI contract. Tasks 2 and 3 call Task 1 over HTTP. They do not import its application modules. Each service has its own screen and local persistence. LLM outputs pass through typed schemas. The transcript, email, and help-center text is treated as untrusted input. Proposal export checks approval on the server.

## Choices and limitations

Python/FastAPI is used for Tasks 1 and 3. Task 2 uses strict TypeScript. SQLite keeps the local demo self-contained. Claude model routing is configured in environment settings. Fixture runs currently use simulated responses, so model quality and price comparisons are provisional. The embedding index uses FastEmbed and local model files, which must already be cached or reachable during setup. Docker/Make behavior has not been verified on this Windows machine. Synthetic task results cannot establish performance on real customer records.

## Next steps

Obtain the real problem statement from the project owner. Run authorized live model comparisons, review the security/dependency reports, and verify Compose on a Docker host. Add Task 3 follow-up evals before claiming Prompt 9 acceptance. Rehearse the screens with a clean checkout and preserve the first run outputs.
