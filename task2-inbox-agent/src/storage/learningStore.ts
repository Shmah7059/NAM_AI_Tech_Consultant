import { randomUUID } from "node:crypto";
import {
  EditAnalysisOutputSchema,
  EditCategorySchema,
  EditSeveritySchema,
  EvalMetricsSnapshotSchema,
  FewShotExampleSchema,
  InboxIntentSchema,
  LessonRecordSchema,
  LessonStatusSchema,
  PromptPromotionSchema,
  RiskTierSchema,
  StoredEditAnalysisSchema,
  StructuredDiffSchema,
  HumanActionTypeSchema,
  type EditAnalysisOutput,
  type FewShotExample,
  type HumanActionType,
  type InboxIntent,
  type LessonRecord,
  type LessonStatus,
  type PromptPromotion,
  type RiskTier,
  type StoredEditAnalysis,
  type StructuredDiff,
} from "../schemas/inbox.js";
import { InboxStore } from "./inboxStore.js";

function estimateTokens(text: string): number {
  return Math.max(12, Math.ceil(text.trim().length / 4));
}

export class LearningStore {
  private readonly inboxStore: InboxStore;

  constructor(inboxStoreOrDbPath: InboxStore | string) {
    this.inboxStore =
      typeof inboxStoreOrDbPath === "string"
        ? new InboxStore(inboxStoreOrDbPath)
        : inboxStoreOrDbPath;
  }

  hasEditAnalysis(eventId: string): boolean {
    const db = this.inboxStore.openRawDb();
    try {
      const row = db
        .prepare("SELECT 1 FROM edit_analyses WHERE event_id = ? LIMIT 1")
        .get(eventId);
      return Boolean(row);
    } finally {
      db.close();
    }
  }

  saveEditAnalysisAndUpdateLessons(input: {
    eventId: string;
    emailId: string;
    intent: InboxIntent;
    subIntent: string;
    riskTier: RiskTier;
    action: HumanActionType;
    originalSubject: string;
    originalBody: string;
    finalSubject: string;
    finalBody: string;
    structuredDiff: StructuredDiff;
    analysis: EditAnalysisOutput;
    customerSubject: string;
    customerSnippet: string;
    captureFewShot?: boolean;
  }): {
    deduplicated: boolean;
    storedAnalysis: StoredEditAnalysis;
    updatedLesson: LessonRecord | null;
    lessonActivatedNow: boolean;
    storedFewShot: FewShotExample | null;
  } {
    const db = this.inboxStore.openRawDb();
    const now = new Date().toISOString();

    try {
      const existing = db
        .prepare("SELECT * FROM edit_analyses WHERE event_id = ? LIMIT 1")
        .get(input.eventId) as Record<string, unknown> | undefined;
      if (existing) {
        const storedAnalysis = this.hydrateEditAnalysis(existing);
        return {
          deduplicated: true,
          storedAnalysis,
          updatedLesson: null,
          lessonActivatedNow: false,
          storedFewShot: null,
        };
      }

      const analysisId = `eda-${randomUUID().slice(0, 12)}`;
      db.exec("BEGIN IMMEDIATE");

      db.prepare(
        `INSERT INTO edit_analyses (
          analysis_id, event_id, email_id, intent, sub_intent, risk_tier, action,
          original_subject, original_body, final_subject, final_body,
          structured_diff_json, analysis_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      ).run(
        analysisId,
        input.eventId,
        input.emailId,
        input.intent,
        input.subIntent,
        input.riskTier,
        input.action,
        input.originalSubject,
        input.originalBody,
        input.finalSubject,
        input.finalBody,
        JSON.stringify(input.structuredDiff),
        JSON.stringify(input.analysis),
        now
      );

      let updatedLesson: LessonRecord | null = null;
      let lessonActivatedNow = false;
      const nonNoneCategories = input.analysis.categories.filter((c) => c !== "none");

      if (nonNoneCategories.length > 0 && input.analysis.severity !== "none") {
        const scopeIntent = input.analysis.lesson_scope === "global" ? "*" : input.intent;
        const lessonRow = db
          .prepare(
            `SELECT * FROM lessons
             WHERE scope = ? AND intent = ? AND normalized_key = ?
             LIMIT 1`
          )
          .get(input.analysis.lesson_scope, scopeIntent, input.analysis.lesson_key) as
          | Record<string, unknown>
          | undefined;

        if (!lessonRow) {
          const lessonId = `lsn-${randomUUID().slice(0, 10)}`;
          db.prepare(
            `INSERT INTO lessons (
              lesson_id, scope, intent, normalized_key, lesson_text, categories_json, severity,
              status, evidence_count, supporting_event_ids_json, source_email_ids_json,
              last_seen_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'candidate', 1, ?, ?, ?, ?, ?)`
          ).run(
            lessonId,
            input.analysis.lesson_scope,
            scopeIntent,
            input.analysis.lesson_key,
            input.analysis.one_sentence_lesson,
            JSON.stringify(nonNoneCategories),
            input.analysis.severity,
            JSON.stringify([input.eventId]),
            JSON.stringify([input.emailId]),
            now,
            now,
            now
          );
          const created = db.prepare("SELECT * FROM lessons WHERE lesson_id = ?").get(lessonId) as Record<
            string,
            unknown
          >;
          updatedLesson = this.hydrateLesson(created);
        } else {
          const prev = this.hydrateLesson(lessonRow);
          const eventIds = Array.from(new Set([...prev.supporting_event_ids, input.eventId]));
          const emailIds = Array.from(new Set([...prev.source_email_ids, input.emailId]));
          const evidenceCount = eventIds.length;
          // Require 2 independent supporting edits (preferring distinct emails/events; distinct events already deduplicated).
          const independentSupport = Math.min(eventIds.length, emailIds.length);
          const shouldBeActive =
            prev.status === "retired"
              ? "retired"
              : independentSupport >= 2 || evidenceCount >= 2 && emailIds.length >= 2
                ? "active"
                : prev.status;
          lessonActivatedNow = prev.status !== "active" && shouldBeActive === "active";
          const mergedCats = Array.from(new Set([...prev.categories, ...nonNoneCategories]));
          db.prepare(
            `UPDATE lessons
             SET lesson_text = ?, categories_json = ?, severity = ?, status = ?,
                 evidence_count = ?, supporting_event_ids_json = ?, source_email_ids_json = ?,
                 last_seen_at = ?, updated_at = ?
             WHERE lesson_id = ?`
          ).run(
            input.analysis.one_sentence_lesson,
            JSON.stringify(mergedCats),
            input.analysis.severity,
            shouldBeActive,
            evidenceCount,
            JSON.stringify(eventIds),
            JSON.stringify(emailIds),
            now,
            now,
            prev.lesson_id
          );
          const reloaded = db
            .prepare("SELECT * FROM lessons WHERE lesson_id = ?")
            .get(prev.lesson_id) as Record<string, unknown>;
          updatedLesson = this.hydrateLesson(reloaded);
        }
      }

      let storedFewShot: FewShotExample | null = null;
      const shouldCaptureExample =
        input.captureFewShot ??
        (input.action === "write_my_own" ||
          (input.action === "edit_and_send" &&
            input.structuredDiff.normalized_edit_distance >= 0.05));
      if (shouldCaptureExample && input.finalBody.trim().length > 0) {
        const exampleId = `fsh-${randomUUID().slice(0, 10)}`;
        const snippet = input.customerSnippet.slice(0, 240);
        const replyTruncated = input.finalBody.slice(0, 900);
        const tokens = estimateTokens(`${input.customerSubject} ${snippet} ${replyTruncated}`);
        db.prepare(
          `INSERT OR IGNORE INTO few_shot_examples (
            example_id, intent, sub_intent, source_event_id, email_id,
            customer_subject, customer_snippet, human_reply, token_estimate, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        ).run(
          exampleId,
          input.intent,
          input.subIntent,
          input.eventId,
          input.emailId,
          input.customerSubject.slice(0, 140),
          snippet,
          replyTruncated,
          tokens,
          now
        );
        const fsRow = db
          .prepare("SELECT * FROM few_shot_examples WHERE source_event_id = ?")
          .get(input.eventId) as Record<string, unknown> | undefined;
        if (fsRow) storedFewShot = FewShotExampleSchema.parse(fsRow);
      }

      db.exec("COMMIT");

      const insertedRow = db
        .prepare("SELECT * FROM edit_analyses WHERE analysis_id = ?")
        .get(analysisId) as Record<string, unknown>;
      return {
        deduplicated: false,
        storedAnalysis: this.hydrateEditAnalysis(insertedRow),
        updatedLesson,
        lessonActivatedNow,
        storedFewShot,
      };
    } catch (err) {
      try {
        db.exec("ROLLBACK");
      } catch {
        // ignore if not active
      }
      throw err;
    } finally {
      db.close();
    }
  }

  getActiveLessonsForDraft(intent: InboxIntent, tokenCap: number): LessonRecord[] {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = db
        .prepare(
          `SELECT * FROM lessons
           WHERE status = 'active' AND (intent = ? OR scope = 'global')
           ORDER BY CASE WHEN intent = ? THEN 0 ELSE 1 END ASC, evidence_count DESC, last_seen_at DESC`
        )
        .all(intent, intent) as Array<Record<string, unknown>>;
      const selected: LessonRecord[] = [];
      let usedTokens = 0;
      for (const r of rows) {
        const lesson = this.hydrateLesson(r);
        const cost = estimateTokens(lesson.lesson_text);
        if (usedTokens + cost > tokenCap) continue;
        selected.push(lesson);
        usedTokens += cost;
      }
      return selected;
    } finally {
      db.close();
    }
  }

  getFewShotExamplesForDraft(intent: InboxIntent, tokenCap: number): FewShotExample[] {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = db
        .prepare(
          `SELECT * FROM few_shot_examples
           WHERE intent = ?
           ORDER BY created_at DESC
           LIMIT 10`
        )
        .all(intent) as Array<Record<string, unknown>>;
      const selected: FewShotExample[] = [];
      let usedTokens = 0;
      for (const r of rows) {
        const ex = FewShotExampleSchema.parse(r);
        if (usedTokens + ex.token_estimate > tokenCap) continue;
        selected.push(ex);
        usedTokens += ex.token_estimate;
      }
      return selected;
    } finally {
      db.close();
    }
  }

  listLessons(status?: LessonStatus): LessonRecord[] {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = (
        status
          ? db
              .prepare("SELECT * FROM lessons WHERE status = ? ORDER BY evidence_count DESC, last_seen_at DESC")
              .all(status)
          : db
              .prepare("SELECT * FROM lessons ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'candidate' THEN 1 ELSE 2 END, evidence_count DESC, last_seen_at DESC")
              .all()
      ) as Array<Record<string, unknown>>;
      return rows.map((r) => this.hydrateLesson(r));
    } finally {
      db.close();
    }
  }

  listEditAnalyses(limit = 50): StoredEditAnalysis[] {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = db
        .prepare("SELECT * FROM edit_analyses ORDER BY created_at DESC LIMIT ?")
        .all(limit) as Array<Record<string, unknown>>;
      return rows.map((r) => this.hydrateEditAnalysis(r));
    } finally {
      db.close();
    }
  }

  listFewShotExamples(intent?: InboxIntent): FewShotExample[] {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = (
        intent
          ? db
              .prepare("SELECT * FROM few_shot_examples WHERE intent = ? ORDER BY created_at DESC")
              .all(intent)
          : db.prepare("SELECT * FROM few_shot_examples ORDER BY created_at DESC").all()
      ) as Array<Record<string, unknown>>;
      return rows.map((r) => FewShotExampleSchema.parse(r));
    } finally {
      db.close();
    }
  }

  getActivePromptOverrides(): Record<string, string> {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = db
        .prepare("SELECT prompt_name, active_version FROM prompt_active_overrides")
        .all() as Array<{ prompt_name: string; active_version: string }>;
      const out: Record<string, string> = {};
      for (const r of rows) {
        out[r.prompt_name] = r.active_version;
      }
      return out;
    } finally {
      db.close();
    }
  }

  setActivePromptOverrides(overrides: Record<string, string>, actor: string): void {
    const db = this.inboxStore.openRawDb();
    const now = new Date().toISOString();
    try {
      db.exec("BEGIN IMMEDIATE");
      const stmt = db.prepare(
        `INSERT INTO prompt_active_overrides (prompt_name, active_version, updated_at, updated_by)
         VALUES (?, ?, ?, ?)
         ON CONFLICT(prompt_name) DO UPDATE SET
           active_version = excluded.active_version,
           updated_at = excluded.updated_at,
           updated_by = excluded.updated_by`
      );
      for (const [name, version] of Object.entries(overrides)) {
        stmt.run(name, version, now, actor);
      }
      db.exec("COMMIT");
    } catch (err) {
      db.exec("ROLLBACK");
      throw err;
    } finally {
      db.close();
    }
  }

  savePromptPromotion(promo: PromptPromotion): PromptPromotion {
    const validated = PromptPromotionSchema.parse(promo);
    const db = this.inboxStore.openRawDb();
    try {
      db.prepare(
        `INSERT OR REPLACE INTO prompt_promotions (
          promotion_id, candidate_id, prompt_bundle, from_versions_json, to_versions_json,
          status, decision_reason, train_edits_used, dev_baseline_json, dev_candidate_json,
          holdout_baseline_json, holdout_candidate_json, is_simulated, created_at, decided_at, rolled_back_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      ).run(
        validated.promotion_id,
        validated.candidate_id,
        validated.prompt_bundle,
        JSON.stringify(validated.from_versions),
        JSON.stringify(validated.to_versions),
        validated.status,
        validated.decision_reason,
        validated.train_edits_used,
        validated.dev_baseline ? JSON.stringify(validated.dev_baseline) : null,
        validated.dev_candidate ? JSON.stringify(validated.dev_candidate) : null,
        JSON.stringify(validated.holdout_baseline),
        JSON.stringify(validated.holdout_candidate),
        validated.is_simulated ? 1 : 0,
        validated.created_at,
        validated.decided_at,
        validated.rolled_back_at
      );
      return validated;
    } finally {
      db.close();
    }
  }

  getPromptPromotion(promotionId: string): PromptPromotion | null {
    const db = this.inboxStore.openRawDb();
    try {
      const row = db
        .prepare("SELECT * FROM prompt_promotions WHERE promotion_id = ? LIMIT 1")
        .get(promotionId) as Record<string, unknown> | undefined;
      return row ? this.hydratePromotion(row) : null;
    } finally {
      db.close();
    }
  }

  listPromptPromotions(): PromptPromotion[] {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = db
        .prepare("SELECT * FROM prompt_promotions ORDER BY created_at DESC")
        .all() as Array<Record<string, unknown>>;
      return rows.map((r) => this.hydratePromotion(r));
    } finally {
      db.close();
    }
  }

  markPromotionRolledBack(promotionId: string, rolledBackAt: string): void {
    const db = this.inboxStore.openRawDb();
    try {
      db.prepare(
        `UPDATE prompt_promotions
         SET status = 'rolled_back', rolled_back_at = ?
         WHERE promotion_id = ?`
      ).run(rolledBackAt, promotionId);
    } finally {
      db.close();
    }
  }

  private hydrateEditAnalysis(row: Record<string, unknown>): StoredEditAnalysis {
    return StoredEditAnalysisSchema.parse({
      analysis_id: row["analysis_id"],
      event_id: row["event_id"],
      email_id: row["email_id"],
      intent: InboxIntentSchema.parse(row["intent"]),
      sub_intent: row["sub_intent"],
      risk_tier: RiskTierSchema.parse(row["risk_tier"]),
      action: HumanActionTypeSchema.parse(row["action"]),
      original_subject: row["original_subject"],
      original_body: row["original_body"],
      final_subject: row["final_subject"],
      final_body: row["final_body"],
      structured_diff: StructuredDiffSchema.parse(JSON.parse(String(row["structured_diff_json"]))),
      analysis: EditAnalysisOutputSchema.parse(JSON.parse(String(row["analysis_json"]))),
      created_at: row["created_at"],
    });
  }

  private hydrateLesson(row: Record<string, unknown>): LessonRecord {
    const catsRaw: unknown = JSON.parse(String(row["categories_json"]));
    const cats = Array.isArray(catsRaw) ? catsRaw.map((c) => EditCategorySchema.parse(c)) : [];
    return LessonRecordSchema.parse({
      lesson_id: row["lesson_id"],
      scope: row["scope"],
      intent: row["intent"],
      normalized_key: row["normalized_key"],
      lesson_text: row["lesson_text"],
      categories: cats,
      severity: EditSeveritySchema.parse(row["severity"]),
      status: LessonStatusSchema.parse(row["status"]),
      evidence_count: Number(row["evidence_count"] ?? 1),
      supporting_event_ids: JSON.parse(String(row["supporting_event_ids_json"])) as string[],
      source_email_ids: JSON.parse(String(row["source_email_ids_json"])) as string[],
      last_seen_at: row["last_seen_at"],
      created_at: row["created_at"],
      updated_at: row["updated_at"],
    });
  }

  private hydratePromotion(row: Record<string, unknown>): PromptPromotion {
    return PromptPromotionSchema.parse({
      promotion_id: row["promotion_id"],
      candidate_id: row["candidate_id"],
      prompt_bundle: row["prompt_bundle"],
      from_versions: JSON.parse(String(row["from_versions_json"])) as Record<string, string>,
      to_versions: JSON.parse(String(row["to_versions_json"])) as Record<string, string>,
      status: row["status"],
      decision_reason: row["decision_reason"],
      train_edits_used: Number(row["train_edits_used"] ?? 0),
      dev_baseline:
        typeof row["dev_baseline_json"] === "string"
          ? EvalMetricsSnapshotSchema.parse(JSON.parse(row["dev_baseline_json"]))
          : null,
      dev_candidate:
        typeof row["dev_candidate_json"] === "string"
          ? EvalMetricsSnapshotSchema.parse(JSON.parse(row["dev_candidate_json"]))
          : null,
      holdout_baseline: EvalMetricsSnapshotSchema.parse(
        JSON.parse(String(row["holdout_baseline_json"]))
      ),
      holdout_candidate: EvalMetricsSnapshotSchema.parse(
        JSON.parse(String(row["holdout_candidate_json"]))
      ),
      is_simulated: Number(row["is_simulated"] ?? 1) === 1,
      created_at: row["created_at"],
      decided_at: row["decided_at"],
      rolled_back_at: typeof row["rolled_back_at"] === "string" ? row["rolled_back_at"] : null,
    });
  }
}
