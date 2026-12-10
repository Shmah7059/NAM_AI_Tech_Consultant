from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
from pydantic import BaseModel

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_RE = re.compile(r"\b(sk-ant-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]{8,})\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)")

_DDL = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    run_id TEXT NOT NULL,
    task TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    cost_inr REAL NOT NULL,
    status TEXT NOT NULL,
    error_code TEXT,
    notes_redacted TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_run_id ON llm_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_llm_calls_task ON llm_calls(task);
"""


def redact_pii(text: str) -> str:
    """Mask personal data and API credentials before persisting diagnostic notes."""
    masked = _SECRET_RE.sub("[REDACTED_SECRET]", text)
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", masked)
    masked = _PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return masked


class LLMCallRecord(BaseModel):
    """Structured record persisted to SQLite for every LLM invocation."""

    run_id: str
    task: str
    model: str
    prompt_version: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cost_inr: float
    status: str = "ok"
    error_code: str | None = None
    notes: str = ""


class LLMCallLogger:
    """Async SQLite logger tracking token usage, latency, and INR spend."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    async def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(_DDL)
            await db.commit()

    async def log_call(self, record: LLMCallRecord) -> int:
        await self.init_schema()
        created_at = datetime.now(tz=UTC).isoformat()
        notes_redacted = redact_pii(record.notes)
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT INTO llm_calls (
                    created_at, run_id, task, model, prompt_version,
                    tokens_in, tokens_out, latency_ms, cost_inr,
                    status, error_code, notes_redacted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    record.run_id,
                    record.task,
                    record.model,
                    record.prompt_version,
                    record.tokens_in,
                    record.tokens_out,
                    record.latency_ms,
                    record.cost_inr,
                    record.status,
                    record.error_code,
                    notes_redacted,
                ),
            )
            await db.commit()
            row_id = cursor.lastrowid
            return int(row_id) if row_id is not None else 0

    async def get_total_spend_inr(self, run_id: str | None = None) -> float:
        if not self.db_path.exists():
            return 0.0
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            if run_id is None:
                query = "SELECT COALESCE(SUM(cost_inr), 0.0) FROM llm_calls"
                params: tuple[str, ...] = ()
            else:
                query = "SELECT COALESCE(SUM(cost_inr), 0.0) FROM llm_calls WHERE run_id = ?"
                params = (run_id,)
            async with db.execute(query, params) as cursor:
                row = await cursor.fetchone()
                return float(row[0]) if row is not None else 0.0
