# Task 1 — Knowledge Brain (`task1-knowledge-brain`)

Async Python + FastAPI service exposing the Knowledge Brain API under `/v1` (default port `8001`), Jinja2 + HTMX web UI (`/chat`, `/expert` — using vendored official `htmx.min.js` v2.0.4 with zero custom JavaScript files), a thin REST-backed MCP adapter (`kb-mcp`), a deterministic OpenAPI-validated mock server (`mock/server.py`, default port `8011`), and the `kb` CLI.

API reference & quick start: see [`docs/API.md`](../docs/API.md) and `http://127.0.0.1:8001/docs`.

## Local Setup & Commands

```powershell
# Create venv and install dev dependencies (already prepared if using scripts/local_runner.py)
cd task1-knowledge-brain
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"

# Run Task 1 service (port 8001; set USE_FIXTURE_LLM=true for fixture mode without API key)
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8001
.\.venv\Scripts\uvicorn mock.server:app --host 127.0.0.1 --port 8011

# Thin MCP server (stdio -> calls Task 1 REST API only)
.\.venv\Scripts\kb-mcp.exe

# Polite crawl, memory index, freshness sync & eval CLI
.\.venv\Scripts\kb.exe crawl --limit 20 --dry-run
.\.venv\Scripts\kb.exe crawl --limit 20
.\.venv\Scripts\kb.exe status
.\.venv\Scripts\kb.exe index --offline-fixture
.\.venv\Scripts\kb.exe sync
.\.venv\Scripts\kb.exe eval
.\.venv\Scripts\python.exe -m app.answer.eval_answer --cases ..\evals\task1\answer_cases_v0.jsonl

# Lint, strict type check, and tests
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\mypy.exe app mock tests
.\.venv\Scripts\pytest.exe -v
```
