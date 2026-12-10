# Task 1 — Knowledge Brain (`task1-knowledge-brain`)

Async Python + FastAPI service exposing the Knowledge Brain API under `/v1` (default port `8001`), plus a deterministic OpenAPI-validated mock server (`mock/server.py`, default port `8011`).

## Local Setup & Commands

```powershell
# Create venv and install dev dependencies (already prepared if using scripts/local_runner.py)
cd task1-knowledge-brain
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"

# Run live Task 1 scaffold (port 8001)
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8001

# Run deterministic Mock KB server (port 8011)
.\.venv\Scripts\uvicorn mock.server:app --host 127.0.0.1 --port 8011

# Lint, strict type check, and tests
.\.venv\Scripts\ruff check .
.\.venv\Scripts\mypy app mock tests
.\.venv\Scripts\pytest
```
