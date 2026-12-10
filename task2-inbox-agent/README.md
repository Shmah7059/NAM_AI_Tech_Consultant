# Task 2 — Inbox Agent (`task2-inbox-agent`)

Strict TypeScript + Fastify + Zod + built-in `node:sqlite` service (default port `8002`). Communicates with Task 1 exclusively over HTTP (or thin MCP adapter) using `contracts/task1.openapi.yaml`.

## Local Setup & Commands

```powershell
cd task2-inbox-agent
npm install
npm run start
npm run typecheck
npm run lint
npm test
```
