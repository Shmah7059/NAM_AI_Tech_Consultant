# Task 2 — Inbox Agent (`task2-inbox-agent`)

Strict TypeScript + Fastify + Zod + built-in `node:sqlite` service (default port `8002`). Communicates with Task 1 exclusively over HTTP (or thin MCP stdio adapter) using a client generated directly from [`contracts/task1.openapi.yaml`](../contracts/task1.openapi.yaml).

## Architecture

- **Generated Client:** `scripts/generate_task1_client.ts` parses `contracts/task1.openapi.yaml` into `src/clients/task1.generated.ts` (`Task1GeneratedClient` + runtime Zod schemas).
- **Typed Pipeline (`src/pipeline/`):** `normalize` -> `classify` (`inbox_classify@v1`) -> `retrieve` (Task 1 HTTP/MCP tool loop with degraded fallback) -> `draft` (`voice_guide` + `inbox_draft` injecting token-capped active lessons & human examples) -> `guard` (`inbox_guard@v1` + deterministic boundary checks).
- **Learning & Promotion (`src/learning/`):** `EditAnalyzer` (`inbox_edit_analyze@v1`) records diffs/categories/severity idempotently (`event_id`), activates lessons after 2 independent supporting edits, tunes on dev, freezes candidate before scoring holdout (`inbox_judge@v1`), promotes strictly when quality improves without cost/latency/safety regression, and supports one-click rollback.
- **Autonomy Ledger & Outbox Controls (`src/autonomy/`):** Tracks `kind = (intent, sub_intent, risk_tier)` streaks (20 qualifying sends -> `eligible`, manual activation -> `active`), enforces 5-minute undo window, daily cap, global kill switch, audit trail, and automatic demotion on factual/policy edits, post-auto-send complaints, rolling quality drops, KB hash changes, and prompt changes.
- **Screens (`src/server/`):** Three-pane Inbox Review (`/`), Learning & Rollback (`/learning`), and Autonomy Ledger & Outbox (`/autonomy`).

## Local Setup & Commands

```powershell
cd task2-inbox-agent
npm install
npm run gen:client     # Regenerate typed Task 1 client from OpenAPI
npm run build          # Build dist/ for local_runner & production
npm run start          # Run service on port 8002 (set USE_FIXTURE_LLM=true offline)
npm run typecheck      # tsc --noEmit
npm run lint           # eslint src tests scripts
npm test               # Vitest unit + contract + E2E suite
npm run eval:corpus    # Run 62-email corpus eval (splits train/dev vs holdout)
npm run eval:prompt7   # Run Prompt 7 learning, promotion/rollback & classifier/drafter comparisons
```
