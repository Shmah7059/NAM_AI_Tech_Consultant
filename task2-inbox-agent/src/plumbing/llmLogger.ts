import { mkdirSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { z } from "zod";

const EMAIL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
const SECRET_RE = /\b(sk-ant-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]{8,})\b/g;
const PHONE_RE = /(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)/g;

const DDL = `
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
`;

export function redactPii(text: string): string {
  return text
    .replace(SECRET_RE, "[REDACTED_SECRET]")
    .replace(EMAIL_RE, "[REDACTED_EMAIL]")
    .replace(PHONE_RE, "[REDACTED_PHONE]");
}

export const LLMCallRecordSchema = z.object({
  runId: z.string().min(1),
  task: z.string().min(1),
  model: z.string().min(1),
  promptVersion: z.string().min(1),
  tokensIn: z.number().int().nonnegative(),
  tokensOut: z.number().int().nonnegative(),
  latencyMs: z.number().nonnegative(),
  costInr: z.number().nonnegative(),
  status: z.string().min(1).default("ok"),
  errorCode: z.string().nullable().default(null),
  notes: z.string().default(""),
});

export type LLMCallRecord = z.input<typeof LLMCallRecordSchema>;

export class LLMCallLogger {
  private readonly dbPath: string;

  constructor(dbPath: string) {
    this.dbPath = dbPath;
  }

  private openDb(): DatabaseSync {
    mkdirSync(path.dirname(this.dbPath), { recursive: true });
    const db = new DatabaseSync(this.dbPath);
    db.exec(DDL);
    return db;
  }

  initSchema(): void {
    const db = this.openDb();
    db.close();
  }

  logCall(input: LLMCallRecord): number {
    const record = LLMCallRecordSchema.parse(input);
    const db = this.openDb();
    try {
      const stmt = db.prepare(`
        INSERT INTO llm_calls (
          created_at, run_id, task, model, prompt_version,
          tokens_in, tokens_out, latency_ms, cost_inr,
          status, error_code, notes_redacted
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);
      const info = stmt.run(
        new Date().toISOString(),
        record.runId,
        record.task,
        record.model,
        record.promptVersion,
        record.tokensIn,
        record.tokensOut,
        record.latencyMs,
        record.costInr,
        record.status,
        record.errorCode,
        redactPii(record.notes)
      );
      return Number(info.lastInsertRowid);
    } finally {
      db.close();
    }
  }

  getTotalSpendInr(runId?: string): number {
    const db = this.openDb();
    try {
      const stmt =
        runId === undefined
          ? db.prepare("SELECT COALESCE(SUM(cost_inr), 0.0) AS total FROM llm_calls")
          : db.prepare("SELECT COALESCE(SUM(cost_inr), 0.0) AS total FROM llm_calls WHERE run_id = ?");
      const row = (runId === undefined ? stmt.get() : stmt.get(runId)) as
        | { total: number }
        | undefined;
      return row?.total ?? 0.0;
    } finally {
      db.close();
    }
  }
}
