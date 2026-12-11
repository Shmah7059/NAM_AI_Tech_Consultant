import { randomUUID } from "node:crypto";
import { mkdirSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { redactPii } from "../plumbing/llmLogger.js";
import {
  EmailQueueStatusSchema,
  FollowupItemSchema,
  InboxClassificationSchema,
  InboxDraftOutputSchema,
  InboxGuardOutputSchema,
  NormalizedEmailSchema,
  OutboxMessageSchema,
  OutcomeEventSchema,
  RetrievedEvidenceSchema,
  type EmailQueueStatus,
  type FollowupBucket,
  type FollowupItem,
  type HumanActionType,
  type InboxClassification,
  type InboxDraftOutput,
  type InboxGuardOutput,
  type NormalizedEmail,
  type OutboxMessage,
  type OutcomeEvent,
  type RetrievedEvidence,
} from "../schemas/inbox.js";

const INBOX_DDL = `
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS emails (
  email_id TEXT PRIMARY KEY,
  message_id TEXT NOT NULL UNIQUE,
  thread_id TEXT NOT NULL,
  in_reply_to TEXT,
  split TEXT,
  scenario_type TEXT,
  source TEXT NOT NULL,
  from_email TEXT NOT NULL,
  from_name TEXT NOT NULL,
  to_email TEXT NOT NULL,
  subject TEXT NOT NULL,
  raw_body_redacted TEXT NOT NULL,
  normalized_body TEXT NOT NULL,
  attachments_json TEXT NOT NULL,
  language TEXT NOT NULL,
  injection_signals_json TEXT NOT NULL,
  pii_signals_json TEXT NOT NULL,
  received_at TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_emails_thread_id ON emails(thread_id);
CREATE INDEX IF NOT EXISTS idx_emails_received_at ON emails(received_at DESC);

CREATE TABLE IF NOT EXISTS drafts (
  email_id TEXT PRIMARY KEY REFERENCES emails(email_id) ON DELETE CASCADE,
  status TEXT NOT NULL,
  classification_json TEXT NOT NULL,
  retrieved_json TEXT NOT NULL,
  draft_json TEXT NOT NULL,
  guard_json TEXT NOT NULL,
  review_reason TEXT,
  auto_send_allowed INTEGER NOT NULL DEFAULT 0,
  expert_task_id TEXT,
  cost_inr REAL NOT NULL DEFAULT 0,
  latency_ms REAL NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outcomes (
  event_id TEXT PRIMARY KEY,
  email_id TEXT NOT NULL REFERENCES emails(email_id) ON DELETE CASCADE,
  action TEXT NOT NULL,
  original_subject TEXT NOT NULL,
  original_body TEXT NOT NULL,
  final_subject TEXT NOT NULL,
  final_body TEXT NOT NULL,
  actor TEXT NOT NULL,
  notes TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outcomes_email_id ON outcomes(email_id);

CREATE TABLE IF NOT EXISTS outbox (
  outbox_id TEXT PRIMARY KEY,
  email_id TEXT NOT NULL REFERENCES emails(email_id) ON DELETE CASCADE,
  thread_id TEXT NOT NULL,
  to_email TEXT NOT NULL,
  subject TEXT NOT NULL,
  body TEXT NOT NULL,
  actor TEXT NOT NULL,
  outcome_action TEXT NOT NULL,
  sent_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outbox_sent_at ON outbox(sent_at DESC);

CREATE TABLE IF NOT EXISTS followups (
  followup_id TEXT PRIMARY KEY,
  email_id TEXT NOT NULL UNIQUE REFERENCES emails(email_id) ON DELETE CASCADE,
  thread_id TEXT NOT NULL,
  from_email TEXT NOT NULL,
  subject TEXT NOT NULL,
  bucket TEXT NOT NULL CHECK(bucket IN ('we_owe_reply', 'waiting_on_customer', 'closed')),
  due_at TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('open', 'done')),
  reason TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_followups_bucket ON followups(bucket, due_at);
`;

export interface InboxQueueItem {
  email: NormalizedEmail;
  status: EmailQueueStatus;
  classification: InboxClassification;
  retrieved: RetrievedEvidence;
  draft: InboxDraftOutput;
  guard: InboxGuardOutput;
  review_reason: string | null;
  auto_send_allowed: boolean;
  expert_task_id: string | null;
  cost_inr: number;
  latency_ms: number;
  updated_at: string;
  followup: FollowupItem | null;
}

export interface InboxEmailDetail extends InboxQueueItem {
  outcomes: OutcomeEvent[];
  outbox_messages: OutboxMessage[];
}

export interface InboxDashboardCounts {
  total_emails: number;
  pending_review: number;
  sent_count: number;
  escalated_count: number;
  snoozed_count: number;
  ignored_count: number;
  we_owe_reply: number;
  waiting_on_customer: number;
  outbox_count: number;
}

function addDaysIso(days: number): string {
  const ms = Math.max(0, days) * 86_400_000;
  return new Date(Date.now() + ms).toISOString();
}

export class InboxStore {
  private readonly dbPath: string;

  constructor(dbPath: string) {
    this.dbPath = dbPath;
  }

  private openDb(): DatabaseSync {
    mkdirSync(path.dirname(this.dbPath), { recursive: true });
    const db = new DatabaseSync(this.dbPath);
    db.exec(INBOX_DDL);
    return db;
  }

  initSchema(): void {
    const db = this.openDb();
    db.close();
  }

  findByMessageId(messageId: string): { email_id: string; thread_id: string; status: EmailQueueStatus } | null {
    const db = this.openDb();
    try {
      const row = db
        .prepare(
          `SELECT e.email_id, e.thread_id, COALESCE(d.status, 'pending_review') AS status
           FROM emails e
           LEFT JOIN drafts d ON d.email_id = e.email_id
           WHERE e.message_id = ?
           LIMIT 1`
        )
        .get(messageId) as { email_id: string; thread_id: string; status: string } | undefined;
      if (!row) return null;
      return {
        email_id: row.email_id,
        thread_id: row.thread_id,
        status: EmailQueueStatusSchema.parse(row.status),
      };
    } finally {
      db.close();
    }
  }

  saveProcessedEmail(input: {
    email: NormalizedEmail;
    classification: InboxClassification;
    retrieved: RetrievedEvidence;
    draft: InboxDraftOutput;
    guard: InboxGuardOutput;
    costInr: number;
    latencyMs: number;
  }): InboxQueueItem {
    const db = this.openDb();
    const now = new Date().toISOString();
    const isIgnored = input.classification.intent === "spam" || input.classification.intent === "auto_reply";
    const status: EmailQueueStatus = isIgnored ? "ignored" : "pending_review";
    const bucket: FollowupBucket = isIgnored
      ? "closed"
      : input.draft.suggested_followup_bucket === "closed"
        ? "closed"
        : "we_owe_reply";
    const followupStatus: "open" | "done" = bucket === "closed" ? "done" : "open";
    const dueDays =
      input.classification.urgency === "high"
        ? 1
        : Math.max(1, input.draft.suggested_followup_days || 2);
    const dueAt = addDaysIso(dueDays);
    const reviewReason = input.guard.review_reason ?? input.draft.needs_human_reason;
    const followupReason = isIgnored
      ? `Closed automatically (${input.classification.intent})`
      : reviewReason ?? "Pending human review before reply";

    try {
      db.exec("BEGIN IMMEDIATE");
      db.prepare(
        `INSERT INTO emails (
          email_id, message_id, thread_id, in_reply_to, split, scenario_type, source,
          from_email, from_name, to_email, subject, raw_body_redacted, normalized_body,
          attachments_json, language, injection_signals_json, pii_signals_json, received_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      ).run(
        input.email.email_id,
        input.email.message_id,
        input.email.thread_id,
        input.email.in_reply_to,
        input.email.split,
        input.email.scenario_type,
        input.email.source,
        input.email.from_email,
        input.email.from_name,
        input.email.to_email,
        input.email.subject,
        redactPii(input.email.raw_body_text),
        input.email.normalized_body,
        JSON.stringify(input.email.attachments),
        input.email.language,
        JSON.stringify(input.email.injection_signals),
        JSON.stringify(input.email.pii_signals),
        input.email.received_at,
        now
      );

      db.prepare(
        `INSERT INTO drafts (
          email_id, status, classification_json, retrieved_json, draft_json, guard_json,
          review_reason, auto_send_allowed, expert_task_id, cost_inr, latency_ms, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)`
      ).run(
        input.email.email_id,
        status,
        JSON.stringify(input.classification),
        JSON.stringify(input.retrieved),
        JSON.stringify(input.draft),
        JSON.stringify(input.guard),
        reviewReason,
        input.guard.safe_to_auto_send ? 1 : 0,
        input.costInr,
        input.latencyMs,
        now
      );

      const followupId = `fu-${randomUUID().slice(0, 10)}`;
      db.prepare(
        `INSERT INTO followups (
          followup_id, email_id, thread_id, from_email, subject, bucket, due_at, status, reason, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      ).run(
        followupId,
        input.email.email_id,
        input.email.thread_id,
        input.email.from_email,
        input.email.subject,
        bucket,
        dueAt,
        followupStatus,
        followupReason,
        now
      );
      db.exec("COMMIT");

      return {
        email: input.email,
        status,
        classification: input.classification,
        retrieved: input.retrieved,
        draft: input.draft,
        guard: input.guard,
        review_reason: reviewReason,
        auto_send_allowed: input.guard.safe_to_auto_send,
        expert_task_id: null,
        cost_inr: input.costInr,
        latency_ms: input.latencyMs,
        updated_at: now,
        followup: FollowupItemSchema.parse({
          followup_id: followupId,
          email_id: input.email.email_id,
          thread_id: input.email.thread_id,
          from_email: input.email.from_email,
          subject: input.email.subject,
          bucket,
          due_at: dueAt,
          status: followupStatus,
          reason: followupReason,
          updated_at: now,
        }),
      };
    } catch (err) {
      db.exec("ROLLBACK");
      throw err;
    } finally {
      db.close();
    }
  }

  private hydrateRow(row: Record<string, unknown>, followupRow?: Record<string, unknown> | null): InboxQueueItem {
    const attachments: unknown = JSON.parse(String(row["attachments_json"]));
    const injectionSignals: unknown = JSON.parse(String(row["injection_signals_json"]));
    const piiSignals: unknown = JSON.parse(String(row["pii_signals_json"]));
    const rawCls: unknown = JSON.parse(String(row["classification_json"]));
    const rawRet: unknown = JSON.parse(String(row["retrieved_json"]));
    const rawDraft: unknown = JSON.parse(String(row["draft_json"]));
    const rawGuard: unknown = JSON.parse(String(row["guard_json"]));

    const email = NormalizedEmailSchema.parse({
      email_id: row["email_id"],
      message_id: row["message_id"],
      thread_id: row["thread_id"],
      in_reply_to: row["in_reply_to"] ?? null,
      split: row["split"] ?? null,
      scenario_type: row["scenario_type"] ?? null,
      source: row["source"],
      from_email: row["from_email"],
      from_name: row["from_name"],
      to_email: row["to_email"],
      subject: row["subject"],
      raw_body_text: row["raw_body_redacted"],
      normalized_body: row["normalized_body"],
      attachments_summary: "",
      attachments,
      language: row["language"],
      injection_signals: injectionSignals,
      pii_signals: piiSignals,
      received_at: row["received_at"],
    });
    const followup = followupRow ? FollowupItemSchema.parse(followupRow) : null;
    return {
      email,
      status: EmailQueueStatusSchema.parse(row["status"]),
      classification: InboxClassificationSchema.parse(rawCls),
      retrieved: RetrievedEvidenceSchema.parse(rawRet),
      draft: InboxDraftOutputSchema.parse(rawDraft),
      guard: InboxGuardOutputSchema.parse(rawGuard),
      review_reason: typeof row["review_reason"] === "string" ? row["review_reason"] : null,
      auto_send_allowed: Number(row["auto_send_allowed"] ?? 0) === 1,
      expert_task_id: typeof row["expert_task_id"] === "string" ? row["expert_task_id"] : null,
      cost_inr: Number(row["cost_inr"] ?? 0),
      latency_ms: Number(row["latency_ms"] ?? 0),
      updated_at: String(row["updated_at"]),
      followup,
    };
  }

  listEmails(filters?: { status?: string; followupBucket?: string }): InboxQueueItem[] {
    const db = this.openDb();
    try {
      const clauses: string[] = [];
      const params: string[] = [];
      if (filters?.status) {
        clauses.push("d.status = ?");
        params.push(filters.status);
      }
      if (filters?.followupBucket) {
        clauses.push("f.bucket = ?");
        params.push(filters.followupBucket);
      }
      const where = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
      const rows = db
        .prepare(
          `SELECT e.*, d.status, d.classification_json, d.retrieved_json, d.draft_json, d.guard_json,
                  d.review_reason, d.auto_send_allowed, d.expert_task_id, d.cost_inr, d.latency_ms, d.updated_at,
                  f.followup_id, f.bucket, f.due_at, f.status AS followup_status, f.reason AS followup_reason,
                  f.updated_at AS followup_updated_at
           FROM emails e
           JOIN drafts d ON d.email_id = e.email_id
           LEFT JOIN followups f ON f.email_id = e.email_id
           ${where}
           ORDER BY e.received_at DESC, e.rowid DESC`
        )
        .all(...params) as Array<Record<string, unknown>>;

      return rows.map((r) => {
        const fu =
          r["followup_id"] !== null && r["followup_id"] !== undefined
            ? {
                followup_id: r["followup_id"],
                email_id: r["email_id"],
                thread_id: r["thread_id"],
                from_email: r["from_email"],
                subject: r["subject"],
                bucket: r["bucket"],
                due_at: r["due_at"],
                status: r["followup_status"],
                reason: r["followup_reason"] ?? "",
                updated_at: r["followup_updated_at"],
              }
            : null;
        return this.hydrateRow(r, fu);
      });
    } finally {
      db.close();
    }
  }

  getEmailDetail(emailId: string): InboxEmailDetail | null {
    const db = this.openDb();
    try {
      const row = db
        .prepare(
          `SELECT e.*, d.status, d.classification_json, d.retrieved_json, d.draft_json, d.guard_json,
                  d.review_reason, d.auto_send_allowed, d.expert_task_id, d.cost_inr, d.latency_ms, d.updated_at
           FROM emails e
           JOIN drafts d ON d.email_id = e.email_id
           WHERE e.email_id = ?`
        )
        .get(emailId) as Record<string, unknown> | undefined;
      if (!row) return null;

      const fuRow = db.prepare("SELECT * FROM followups WHERE email_id = ?").get(emailId) as
        | Record<string, unknown>
        | undefined;
      const base = this.hydrateRow(row, fuRow ?? null);

      const outcomeRows = db
        .prepare("SELECT * FROM outcomes WHERE email_id = ? ORDER BY created_at DESC")
        .all(emailId) as Array<Record<string, unknown>>;
      const outboxRows = db
        .prepare("SELECT * FROM outbox WHERE email_id = ? ORDER BY sent_at DESC")
        .all(emailId) as Array<Record<string, unknown>>;

      return {
        ...base,
        outcomes: outcomeRows.map((o) => OutcomeEventSchema.parse(o)),
        outbox_messages: outboxRows.map((m) => OutboxMessageSchema.parse(m)),
      };
    } finally {
      db.close();
    }
  }

  recordAction(input: {
    emailId: string;
    action: HumanActionType;
    finalSubject?: string;
    finalBody?: string;
    actor: string;
    notes?: string;
    followupDueAt?: string;
    followupDays?: number;
    expertTaskId?: string | null;
  }): InboxEmailDetail {
    const detail = this.getEmailDetail(input.emailId);
    if (!detail) {
      throw new Error(`Email '${input.emailId}' not found`);
    }

    const now = new Date().toISOString();
    const originalSubject = detail.draft.subject;
    const originalBody = detail.draft.body;
    const finalSubject = (input.finalSubject?.trim() || originalSubject).trim();
    const finalBody = (input.finalBody?.trim() || originalBody).trim();

    let nextStatus: EmailQueueStatus = detail.status;
    let bucket: FollowupBucket = "waiting_on_customer";
    let fuReason = "";
    const dueAt =
      input.followupDueAt?.trim() ||
      addDaysIso(input.followupDays ?? Math.max(2, detail.draft.suggested_followup_days || 3));
    const writesOutbox =
      input.action === "send_as_is" ||
      input.action === "edit_and_send" ||
      input.action === "write_my_own";

    if (input.action === "send_as_is") {
      nextStatus = "approved_sent";
      bucket = "waiting_on_customer";
      fuReason = "Reply sent to test outbox; waiting on customer confirmation";
    } else if (input.action === "edit_and_send") {
      nextStatus = "edited_sent";
      bucket = "waiting_on_customer";
      fuReason = "Edited reply sent to test outbox; waiting on customer";
    } else if (input.action === "write_my_own") {
      nextStatus = "manual_sent";
      bucket = "waiting_on_customer";
      fuReason = "Human-written reply sent to test outbox; waiting on customer";
    } else if (input.action === "escalate_to_expert") {
      nextStatus = "escalated";
      bucket = "we_owe_reply";
      fuReason = input.expertTaskId
        ? `Escalated to Task 1 expert queue (${input.expertTaskId}); we owe reply`
        : "Escalated to specialist review; we owe reply";
    } else {
      nextStatus = "snoozed";
      bucket = "we_owe_reply";
      fuReason = `Snoozed for follow-up until ${dueAt.slice(0, 10)}`;
    }

    const db = this.openDb();
    try {
      db.exec("BEGIN IMMEDIATE");
      db.prepare(
        `UPDATE drafts
         SET status = ?, expert_task_id = COALESCE(?, expert_task_id), updated_at = ?
         WHERE email_id = ?`
      ).run(nextStatus, input.expertTaskId ?? null, now, input.emailId);

      const eventId = `evt-${randomUUID().slice(0, 12)}`;
      db.prepare(
        `INSERT INTO outcomes (
          event_id, email_id, action, original_subject, original_body,
          final_subject, final_body, actor, notes, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      ).run(
        eventId,
        input.emailId,
        input.action,
        originalSubject,
        originalBody,
        finalSubject,
        finalBody,
        input.actor,
        input.notes ?? "",
        now
      );

      if (writesOutbox) {
        db.prepare(
          `INSERT INTO outbox (
            outbox_id, email_id, thread_id, to_email, subject, body, actor, outcome_action, sent_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          `out-${randomUUID().slice(0, 10)}`,
          input.emailId,
          detail.email.thread_id,
          detail.email.from_email,
          finalSubject,
          finalBody,
          input.actor,
          input.action,
          now
        );
      }

      db.prepare(
        `INSERT INTO followups (
          followup_id, email_id, thread_id, from_email, subject, bucket, due_at, status, reason, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)
        ON CONFLICT(email_id) DO UPDATE SET
          bucket = excluded.bucket,
          due_at = excluded.due_at,
          status = 'open',
          reason = excluded.reason,
          updated_at = excluded.updated_at`
      ).run(
        `fu-${randomUUID().slice(0, 10)}`,
        input.emailId,
        detail.email.thread_id,
        detail.email.from_email,
        finalSubject,
        bucket,
        dueAt,
        fuReason,
        now
      );
      db.exec("COMMIT");
    } catch (err) {
      db.exec("ROLLBACK");
      throw err;
    } finally {
      db.close();
    }

    const updated = this.getEmailDetail(input.emailId);
    if (!updated) throw new Error(`Failed reloading email '${input.emailId}'`);
    return updated;
  }

  listOutbox(): OutboxMessage[] {
    const db = this.openDb();
    try {
      const rows = db.prepare("SELECT * FROM outbox ORDER BY sent_at DESC").all() as Array<
        Record<string, unknown>
      >;
      return rows.map((r) => OutboxMessageSchema.parse(r));
    } finally {
      db.close();
    }
  }

  listFollowups(bucket?: FollowupBucket): FollowupItem[] {
    const db = this.openDb();
    try {
      const rows = (
        bucket
          ? db
              .prepare("SELECT * FROM followups WHERE bucket = ? ORDER BY due_at ASC")
              .all(bucket)
          : db.prepare("SELECT * FROM followups ORDER BY bucket ASC, due_at ASC").all()
      ) as Array<Record<string, unknown>>;
      return rows.map((r) => FollowupItemSchema.parse(r));
    } finally {
      db.close();
    }
  }

  getSummaryCounts(): InboxDashboardCounts {
    const db = this.openDb();
    try {
      const countsRow = db
        .prepare(
          `SELECT
            COUNT(*) AS total_emails,
            SUM(CASE WHEN status = 'pending_review' THEN 1 ELSE 0 END) AS pending_review,
            SUM(CASE WHEN status IN ('approved_sent', 'edited_sent', 'manual_sent') THEN 1 ELSE 0 END) AS sent_count,
            SUM(CASE WHEN status = 'escalated' THEN 1 ELSE 0 END) AS escalated_count,
            SUM(CASE WHEN status = 'snoozed' THEN 1 ELSE 0 END) AS snoozed_count,
            SUM(CASE WHEN status = 'ignored' THEN 1 ELSE 0 END) AS ignored_count
           FROM drafts`
        )
        .get() as Record<string, number | null>;
      const fuRow = db
        .prepare(
          `SELECT
            SUM(CASE WHEN bucket = 'we_owe_reply' AND status = 'open' THEN 1 ELSE 0 END) AS we_owe_reply,
            SUM(CASE WHEN bucket = 'waiting_on_customer' AND status = 'open' THEN 1 ELSE 0 END) AS waiting_on_customer
           FROM followups`
        )
        .get() as Record<string, number | null>;
      const outRow = db.prepare("SELECT COUNT(*) AS cnt FROM outbox").get() as { cnt: number };

      return {
        total_emails: countsRow["total_emails"] ?? 0,
        pending_review: countsRow["pending_review"] ?? 0,
        sent_count: countsRow["sent_count"] ?? 0,
        escalated_count: countsRow["escalated_count"] ?? 0,
        snoozed_count: countsRow["snoozed_count"] ?? 0,
        ignored_count: countsRow["ignored_count"] ?? 0,
        we_owe_reply: fuRow["we_owe_reply"] ?? 0,
        waiting_on_customer: fuRow["waiting_on_customer"] ?? 0,
        outbox_count: outRow.cnt,
      };
    } finally {
      db.close();
    }
  }
}
