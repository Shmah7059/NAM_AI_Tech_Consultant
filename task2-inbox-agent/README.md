# Task 2 — Inbox Agent (`task2-inbox-agent`)

Strict TypeScript + Fastify + Zod + built-in `node:sqlite` service (default port `8002`). Communicates with Task 1 exclusively over HTTP (or thin MCP stdio adapter) using a client generated directly from [`contracts/task1.openapi.yaml`](../contracts/task1.openapi.yaml).

## Architecture

- **Generated Client:** `scripts/generate_task1_client.ts` parses `contracts/task1.openapi.yaml` into `src/clients/task1.generated.ts` (`Task1GeneratedClient` + runtime Zod schemas).
- **Typed Pipeline (`src/pipeline/`):** `normalize` -> `classify` (`inbox_classify@v1`) -> `retrieve` (Task 1 HTTP/MCP tool loop with degraded fallback) -> `draft` (`voice_guide@v1` + `inbox_draft@v1`) -> `guard` (`inbox_guard@v1` + deterministic boundary checks).
- **Three-Pane UI (`GET /`, `GET /inbox`):** Left inbox/follow-ups/outbox list with intent + risk chips, middle selected email + attachments + thread/follow-up metadata, right draft + review reason + citations/screenshots + `Send as is`, `Edit and send`, `Write my own`, `Escalate to expert`, and `Snooze`.
- **Persistence (`node:sqlite`):** `emails`, `drafts`, `outcomes` (Prompt 7 edit-learning signal), `outbox` (local safe test outbox), `followups` (`we_owe_reply` / `waiting_on_customer`).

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
```
