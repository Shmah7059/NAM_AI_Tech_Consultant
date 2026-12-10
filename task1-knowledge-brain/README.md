# Task 1 — Knowledge Brain (`task1-knowledge-brain`)

Async Python + FastAPI service exposing the Knowledge Brain API under `/v1` (default port `8001`), plus a deterministic OpenAPI-validated mock server (`mock/server.py`, default port `8011`) and the `kb` crawl CLI.

## Local Setup & Commands

```powershell
# Create venv and install dev dependencies (already prepared if using scripts/local_runner.py)
cd task1-knowledge-brain
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"

# Run live Task 1 scaffold (port 8001) or Mock KB server (port 8011)
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8001
.\.venv\Scripts\uvicorn mock.server:app --host 127.0.0.1 --port 8011

# Polite crawl CLI (requires real CRAWL_CONTACT_EMAIL in root .env for live crawl)
.\.venv\Scripts\kb.exe crawl --limit 20 --dry-run
.\.venv\Scripts\kb.exe crawl --limit 20
.\.venv\Scripts\kb.exe crawl --resume
.\.venv\Scripts\kb.exe status

# Lint, strict type check, and tests
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\mypy.exe app mock tests
.\.venv\Scripts\pytest.exe -v
```
