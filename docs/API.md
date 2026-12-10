# Task 1 — Knowledge Brain REST API & MCP Reference

OpenAPI Specification: [`contracts/task1.openapi.yaml`](../contracts/task1.openapi.yaml)
Interactive Swagger UI: `http://127.0.0.1:8001/docs` (ReDoc at `/redoc`)

All endpoints under `/v1/*` except `/v1/health` require:
- Header: `X-API-Key: <TASK1_API_KEY>` (default dev key in `.env.example`: `dev-task1-api-key`)
- Optional correlation header: `X-Request-ID: <id>` (auto-generated UUID if omitted; always echoed back)

---

## 10-Line PowerShell Quick Start (Verified Against Local Service)

Run from the repository root (`d:\Anti gravity\NAM TASK 1`):

```powershell
$env:USE_FIXTURE_LLM = "true"
$proc = Start-Process -FilePath ".\task1-knowledge-brain\.venv\Scripts\python.exe" -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8001" -WorkingDirectory ".\task1-knowledge-brain" -PassThru
Start-Sleep -Seconds 5
$h = @{"X-API-Key"="dev-task1-api-key"}
Invoke-RestMethod -Uri "http://127.0.0.1:8001/v1/health"
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8001/v1/search" -Headers $h -ContentType "application/json" -Body '{"query":"Stripe webhook","top_k":3}' | ConvertTo-Json -Depth 4
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8001/v1/ask" -Headers $h -ContentType "application/json" -Body '{"question":"How do I cancel a subscription?"}' | ConvertTo-Json -Depth 4
Invoke-RestMethod -Uri "http://127.0.0.1:8001/v1/freshness" -Headers $h | ConvertTo-Json -Depth 4
Stop-Process -Id $proc.Id -Force
```

*(Need sample indexed data first? Populate the isolated fixture pack or run `.\task1-knowledge-brain\.venv\Scripts\kb.exe index --offline-fixture` after crawling.)*

---

## Endpoints & `curl` Examples

### 1. `GET /health` & `GET /v1/health` (Unauthenticated)

```bash
curl -s http://127.0.0.1:8001/v1/health
```

### 2. `POST /v1/ask` (Grounded Answer + Expert Escalation)

```bash
curl -s -X POST http://127.0.0.1:8001/v1/ask \
  -H "X-API-Key: dev-task1-api-key" \
  -H "X-Request-ID: demo-ask-01" \
  -H "Content-Type: application/json" \
  -d '{"question":"Which Stripe webhook event name and secret prefix appear on the setup screen?"}'
```

Optional base64 screenshot attachment (`image`):

```json
{
  "question": "Which button here connects my domain?",
  "image": {
    "media_type": "image/png",
    "data_base64": "<base64-bytes>",
    "filename": "screen.png"
  },
  "conversation_id": "conv-001"
}
```

### 3. `POST /v1/search` (Hybrid RRF Retrieval)

```bash
curl -s -X POST http://127.0.0.1:8001/v1/search \
  -H "X-API-Key: dev-task1-api-key" \
  -H "Content-Type: application/json" \
  -d '{"query":"Force HTTPS Redirect","top_k":5,"filters":{"type":"image","category":"Domains & DNS"}}'
```

### 4. `GET /v1/articles/{id}`

```bash
curl -s http://127.0.0.1:8001/v1/articles/5000665570 \
  -H "X-API-Key: dev-task1-api-key"
```

### 5. `GET /v1/freshness`

```bash
curl -s http://127.0.0.1:8001/v1/freshness \
  -H "X-API-Key: dev-task1-api-key"
```

### 6. Expert Review Tasks (`GET/POST /v1/expert-tasks`, `GET /{id}`, `POST /{id}/answer`)

```bash
# List open expert tasks
curl -s "http://127.0.0.1:8001/v1/expert-tasks?status=open" -H "X-API-Key: dev-task1-api-key"

# Create expert task manually
curl -s -X POST http://127.0.0.1:8001/v1/expert-tasks \
  -H "X-API-Key: dev-task1-api-key" \
  -H "Content-Type: application/json" \
  -d '{"question":"Does enterprise tier include native quantum sync?","source":"api"}'

# Submit expert answer and publish to search memory immediately
curl -s -X POST http://127.0.0.1:8001/v1/expert-tasks/exp-1234abcd/answer \
  -H "X-API-Key: dev-task1-api-key" \
  -H "Content-Type: application/json" \
  -d '{"answer_markdown":"No, custom webhooks are handled via Stripe listeners.","author":"Lead Support","publish_to_memory":true}'
```

---

## Error Codes (`ErrorResponse`)

Every error returns JSON conforming to `contracts/task1.openapi.yaml` (`error.code`, `error.message`, `error.request_id`, `error.details`):

| HTTP Status | `error.code` | Cause |
|---:|---|---|
| `401` | `unauthorized` | Missing or invalid `X-API-Key` header |
| `404` | `not_found` | Article ID or Expert Task ID does not exist |
| `422` | `validation_error` | Request body/query failed Pydantic/OpenAPI schema or base64 upload invalid |
| `429` | `rate_limited` | Client exceeded `API_RATE_LIMIT_PER_MIN` (`Retry-After` header returned) |
| `429` | `budget_exceeded` | Accumulated LLM INR spend exceeds `MAX_SPEND_INR` |
| `503` | `upstream_unavailable` | `ANTHROPIC_API_KEY` missing (when `USE_FIXTURE_LLM=false`) or Claude API failed after retries |
| `500` | `internal_error` | Unexpected server error |

---

## Web Screens (Jinja2 + HTMX, Zero Custom JS)

- `GET /` or `GET /chat` — Grounded Q&A screen with optional screenshot upload, model tier selector, cited source cards, screenshot thumbnails, helpful/not-helpful feedback, and expert-verified badges.
- `GET /expert` — Expert Queue showing open/answered/needs-review tasks, retrieved snapshot evidence with version hashes, and immediate **Publish to Memory** publishing.

---

## Thin MCP Adapter (`app/mcp/server.py`)

`task1-knowledge-brain` ships an MCP stdio server (`kb-mcp`) that delegates exclusively to Task 1 REST endpoints over `httpx` (no internal module imports):

- `search_kb(query, top_k=5, category=None, folder=None, chunk_type=None)` -> `POST /v1/search`
- `ask_kb(question, conversation_id=None)` -> `POST /v1/ask`
- `get_article(article_id)` -> `GET /v1/articles/{article_id}`
- `create_expert_task(question, conversation_id=None, source="mcp")` -> `POST /v1/expert-tasks`

Run via stdio:

```powershell
$env:TASK1_BASE_URL = "http://127.0.0.1:8001"
$env:TASK1_API_KEY = "dev-task1-api-key"
.\task1-knowledge-brain\.venv\Scripts\kb-mcp.exe
```
