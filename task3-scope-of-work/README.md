# Task 3 — Meeting-to-Scope (`task3-scope-of-work`)

Async Python + FastAPI + Pydantic v2 service (default port `8003`). Communicates with Task 1 exclusively via its HTTP API (`contracts/task1.openapi.yaml`) or thin MCP adapter.

## Local Setup & Commands

```powershell
cd task3-scope-of-work
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"

.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8003
.\.venv\Scripts\ruff check .
.\.venv\Scripts\mypy app tests
.\.venv\Scripts\pytest
```
