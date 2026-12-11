import { randomUUID } from "node:crypto";
import {
  AutonomyAuditEventSchema,
  AutonomyControlsSchema,
  AutonomyKindSchema,
  InboxIntentSchema,
  RiskTierSchema,
  type AutonomyAuditEvent,
  type AutonomyControls,
  type AutonomyKind,
  type AutonomyStatus,
  type InboxIntent,
  type RiskTier,
} from "../schemas/inbox.js";
import { InboxStore } from "./inboxStore.js";

export const AUTONOMY_STREAK_REQUIRED = 20;

export function buildKindKey(intent: InboxIntent, subIntent: string, riskTier: RiskTier): string {
  const cleanSub = subIntent.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "_") || "general";
  return `${intent}::${cleanSub}::${riskTier}`;
}

export interface ControlDefaults {
  dailyCap: number;
  undoWindowSeconds: number;
  rollingQualityThreshold: number;
  unchangedEditDistanceThreshold: number;
}

export class AutonomyStore {
  private readonly inboxStore: InboxStore;
  private readonly defaults: ControlDefaults;

  constructor(inboxStoreOrDbPath: InboxStore | string, defaults?: Partial<ControlDefaults>) {
    this.inboxStore =
      typeof inboxStoreOrDbPath === "string"
        ? new InboxStore(inboxStoreOrDbPath)
        : inboxStoreOrDbPath;
    this.defaults = {
      dailyCap: defaults?.dailyCap ?? 20,
      undoWindowSeconds: defaults?.undoWindowSeconds ?? 300,
      rollingQualityThreshold: defaults?.rollingQualityThreshold ?? 0.8,
      unchangedEditDistanceThreshold: defaults?.unchangedEditDistanceThreshold ?? 0.08,
    };
  }

  getControls(nowIso: string = new Date().toISOString()): AutonomyControls {
    const db = this.inboxStore.openRawDb();
    try {
      const existing = db
        .prepare("SELECT * FROM autonomy_controls WHERE id = 1")
        .get() as Record<string, unknown> | undefined;
      if (!existing) {
        db.prepare(
          `INSERT INTO autonomy_controls (
            id, kill_switch_enabled, daily_cap, undo_window_seconds,
            rolling_quality_threshold, unchanged_edit_distance_threshold, updated_at, updated_by
          ) VALUES (1, 0, ?, ?, ?, ?, ?, 'system')`
        ).run(
          this.defaults.dailyCap,
          this.defaults.undoWindowSeconds,
          this.defaults.rollingQualityThreshold,
          this.defaults.unchangedEditDistanceThreshold,
          nowIso
        );
      }
      const row = db
        .prepare("SELECT * FROM autonomy_controls WHERE id = 1")
        .get() as Record<string, unknown>;
      const autoSentToday = this.inboxStore.countAutoSendsOnDate(nowIso.slice(0, 10));
      return AutonomyControlsSchema.parse({
        kill_switch_enabled: Number(row["kill_switch_enabled"] ?? 0) === 1,
        daily_cap: Number(row["daily_cap"] ?? this.defaults.dailyCap),
        auto_sent_today: autoSentToday,
        undo_window_seconds: Number(row["undo_window_seconds"] ?? this.defaults.undoWindowSeconds),
        rolling_quality_threshold: Number(
          row["rolling_quality_threshold"] ?? this.defaults.rollingQualityThreshold
        ),
        unchanged_edit_distance_threshold: Number(
          row["unchanged_edit_distance_threshold"] ?? this.defaults.unchangedEditDistanceThreshold
        ),
        updated_at: String(row["updated_at"]),
        updated_by: String(row["updated_by"]),
      });
    } finally {
      db.close();
    }
  }

  setKillSwitch(enabled: boolean, actor: string, reason?: string): AutonomyControls {
    this.getControls();
    const db = this.inboxStore.openRawDb();
    const now = new Date().toISOString();
    try {
      db.exec("BEGIN IMMEDIATE");
      db.prepare(
        `UPDATE autonomy_controls
         SET kill_switch_enabled = ?, updated_at = ?, updated_by = ?
         WHERE id = 1`
      ).run(enabled ? 1 : 0, now, actor);
      this.insertAuditStmt(db, {
        kindKey: "*",
        eventType: enabled ? "kill_switch_enabled" : "kill_switch_disabled",
        prevStatus: null,
        nextStatus: enabled ? "halted" : "armed",
        reason: reason ?? (enabled ? "Global auto-send kill switch activated" : "Global kill switch cleared"),
        actor,
        triggerRef: null,
        createdAt: now,
      });
      db.exec("COMMIT");
    } catch (err) {
      try {
        db.exec("ROLLBACK");
      } catch {
        // ignore
      }
      throw err;
    } finally {
      db.close();
    }
    return this.getControls(now);
  }

  updateDailyCap(dailyCap: number, actor: string): AutonomyControls {
    this.getControls();
    const db = this.inboxStore.openRawDb();
    const now = new Date().toISOString();
    try {
      db.exec("BEGIN IMMEDIATE");
      db.prepare(
        `UPDATE autonomy_controls
         SET daily_cap = ?, updated_at = ?, updated_by = ?
         WHERE id = 1`
      ).run(Math.max(1, Math.floor(dailyCap)), now, actor);
      this.insertAuditStmt(db, {
        kindKey: "*",
        eventType: "daily_cap_updated",
        prevStatus: null,
        nextStatus: `cap=${String(dailyCap)}`,
        reason: `Updated daily auto-send cap to ${String(dailyCap)}`,
        actor,
        triggerRef: null,
        createdAt: now,
      });
      db.exec("COMMIT");
    } catch (err) {
      try {
        db.exec("ROLLBACK");
      } catch {
        // ignore
      }
      throw err;
    } finally {
      db.close();
    }
    return this.getControls(now);
  }

  getKind(kindKey: string): AutonomyKind | null {
    const db = this.inboxStore.openRawDb();
    try {
      const row = db
        .prepare("SELECT * FROM autonomy_kinds WHERE kind_key = ? LIMIT 1")
        .get(kindKey) as Record<string, unknown> | undefined;
      return row ? this.hydrateKind(row) : null;
    } finally {
      db.close();
    }
  }

  listKinds(): AutonomyKind[] {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = db
        .prepare(
          `SELECT * FROM autonomy_kinds
           ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'eligible' THEN 1 WHEN 'draft_only' THEN 2 ELSE 3 END,
                    streak_count DESC, updated_at DESC`
        )
        .all() as Array<Record<string, unknown>>;
      return rows.map((r) => this.hydrateKind(r));
    } finally {
      db.close();
    }
  }

  recordOutcomeProgression(input: {
    eventId: string;
    intent: InboxIntent;
    subIntent: string;
    riskTier: RiskTier;
    blockedByPolicy: boolean;
    qualifiesUnchanged: boolean;
    hasFactualOrPolicyEdit: boolean;
    action: string;
    actor: string;
    promptVersion: string;
    citedArticleHashes: Record<string, string>;
    qualityScore?: number;
    rollingQualityThreshold?: number;
  }): {
    kind: AutonomyKind;
    deduplicated: boolean;
    becameEligibleNow: boolean;
    demotedNow: boolean;
    demotionReason: string | null;
  } {
    const controls = this.getControls();
    const threshold = input.rollingQualityThreshold ?? controls.rolling_quality_threshold;
    const kindKey = buildKindKey(input.intent, input.subIntent, input.riskTier);
    const now = new Date().toISOString();
    const db = this.inboxStore.openRawDb();

    try {
      const seen = db
        .prepare("SELECT 1 FROM autonomy_processed_events WHERE event_id = ? LIMIT 1")
        .get(input.eventId);
      if (seen) {
        const existingRow = db
          .prepare("SELECT * FROM autonomy_kinds WHERE kind_key = ? LIMIT 1")
          .get(kindKey) as Record<string, unknown> | undefined;
        const kind = existingRow
          ? this.hydrateKind(existingRow)
          : this.ensureKindRow(db, {
              kindKey,
              intent: input.intent,
              subIntent: input.subIntent,
              riskTier: input.riskTier,
              status: input.blockedByPolicy ? "blocked" : "draft_only",
              promptVersion: input.promptVersion,
              now,
            });
        this.insertAuditStmt(db, {
          kindKey,
          eventType: "duplicate_event_ignored",
          prevStatus: kind.status,
          nextStatus: kind.status,
          reason: `Replayed event '${input.eventId}' ignored cleanly without double-counting.`,
          actor: input.actor,
          triggerRef: input.eventId,
          createdAt: now,
        });
        return {
          kind,
          deduplicated: true,
          becameEligibleNow: false,
          demotedNow: false,
          demotionReason: null,
        };
      }

      db.exec("BEGIN IMMEDIATE");
      const current = this.ensureKindRow(db, {
        kindKey,
        intent: input.intent,
        subIntent: input.subIntent,
        riskTier: input.riskTier,
        status: input.blockedByPolicy ? "blocked" : "draft_only",
        promptVersion: input.promptVersion,
        now,
      });

      db.prepare(
        `INSERT INTO autonomy_processed_events (event_id, kind_key, action, qualified, processed_at)
         VALUES (?, ?, ?, ?, ?)`
      ).run(input.eventId, kindKey, input.action, input.qualifiesUnchanged ? 1 : 0, now);

      if (input.qualityScore !== undefined) {
        db.prepare(
          `INSERT OR IGNORE INTO autonomy_quality_log (kind_key, event_id, quality_score, created_at)
           VALUES (?, ?, ?, ?)`
        ).run(kindKey, input.eventId, input.qualityScore, now);
      }

      if (input.blockedByPolicy || current.status === "blocked") {
        db.prepare(
          `UPDATE autonomy_kinds
           SET status = 'blocked', streak_count = 0, last_event_id = ?, updated_at = ?
           WHERE kind_key = ?`
        ).run(input.eventId, now, kindKey);
        this.insertAuditStmt(db, {
          kindKey,
          eventType: "policy_blocked_send",
          prevStatus: current.status,
          nextStatus: "blocked",
          reason: `Policy prohibits auto-send for ${input.intent}/${input.riskTier}.`,
          actor: input.actor,
          triggerRef: input.eventId,
          createdAt: now,
        });
        db.exec("COMMIT");
        return {
          kind: this.mustReadKind(db, kindKey),
          deduplicated: false,
          becameEligibleNow: false,
          demotedNow: false,
          demotionReason: null,
        };
      }

      // Check rolling quality over last 10 outcomes before incrementing or keeping autonomy.
      const qRows = db
        .prepare(
          `SELECT quality_score FROM autonomy_quality_log
           WHERE kind_key = ?
           ORDER BY id DESC
           LIMIT 10`
        )
        .all(kindKey) as Array<{ quality_score: number }>;
      const rollingLow =
        qRows.length >= 3 &&
        qRows.reduce((s, r) => s + r.quality_score, 0) / qRows.length < threshold;

      let nextStatus: AutonomyStatus = current.status;
      let nextStreak = current.streak_count;
      const totalSends =
        current.total_sends + (input.action === "snooze" || input.action === "escalate_to_expert" ? 0 : 1);
      let totalDemotions = current.total_demotions;
      let lastDemotionReason = current.last_demotion_reason;
      let becameEligibleNow = false;
      let demotedNow = false;
      let demotionReason: string | null = null;
      const mergedHashes = { ...current.cited_article_hashes, ...input.citedArticleHashes };

      if (input.hasFactualOrPolicyEdit) {
        demotionReason = "factual_or_policy_edit";
      } else if (rollingLow) {
        const meanQ = qRows.reduce((s, r) => s + r.quality_score, 0) / qRows.length;
        demotionReason = `rolling_quality_below_threshold (${meanQ.toFixed(2)} < ${threshold.toFixed(2)})`;
      }

      if (demotionReason !== null) {
        nextStreak = 0;
        if (current.status === "active" || current.status === "eligible") {
          demotedNow = true;
          totalDemotions += 1;
        }
        nextStatus = "draft_only";
        lastDemotionReason = demotionReason;
        db.prepare(
          `UPDATE autonomy_kinds
           SET status = 'draft_only', streak_count = 0, total_sends = ?, total_demotions = ?,
               last_event_id = ?, prompt_version = ?, cited_article_hashes_json = ?,
               last_demotion_reason = ?, activated_by = NULL, activated_at = NULL, updated_at = ?
           WHERE kind_key = ?`
        ).run(
          totalSends,
          totalDemotions,
          input.eventId,
          input.promptVersion,
          JSON.stringify(mergedHashes),
          demotionReason,
          now,
          kindKey
        );
        this.insertAuditStmt(db, {
          kindKey,
          eventType: demotedNow ? "demoted_to_draft_only" : "streak_reset",
          prevStatus: current.status,
          nextStatus: "draft_only",
          reason: demotionReason,
          actor: input.actor,
          triggerRef: input.eventId,
          createdAt: now,
        });
      } else if (input.qualifiesUnchanged) {
        nextStreak = current.streak_count + 1;
        if (current.status === "draft_only" && nextStreak >= AUTONOMY_STREAK_REQUIRED) {
          nextStatus = "eligible";
          becameEligibleNow = true;
        }
        db.prepare(
          `UPDATE autonomy_kinds
           SET status = ?, streak_count = ?, total_sends = ?, last_event_id = ?,
               prompt_version = ?, cited_article_hashes_json = ?, updated_at = ?
           WHERE kind_key = ?`
        ).run(
          nextStatus,
          nextStreak,
          totalSends,
          input.eventId,
          input.promptVersion,
          JSON.stringify(mergedHashes),
          now,
          kindKey
        );
        this.insertAuditStmt(db, {
          kindKey,
          eventType: becameEligibleNow ? "became_eligible_20_streak" : "qualifying_unchanged_send",
          prevStatus: current.status,
          nextStatus,
          reason: becameEligibleNow
            ? `Reached ${String(nextStreak)} consecutive unchanged approved sends; awaiting manual human activation.`
            : `Qualifying send streak=${String(nextStreak)}/${String(AUTONOMY_STREAK_REQUIRED)}.`,
          actor: input.actor,
          triggerRef: input.eventId,
          createdAt: now,
        });
      } else {
        // Non-qualifying edit (e.g. tone/length rewrite above threshold) or escalation resets streak; if active/eligible, demote cleanly.
        nextStreak = 0;
        if (current.status === "active" || current.status === "eligible") {
          demotedNow = true;
          totalDemotions += 1;
          demotionReason = `non_qualifying_${input.action}`;
          lastDemotionReason = demotionReason;
        }
        nextStatus = "draft_only";
        db.prepare(
          `UPDATE autonomy_kinds
           SET status = 'draft_only', streak_count = 0, total_sends = ?, total_demotions = ?,
               last_event_id = ?, prompt_version = ?, cited_article_hashes_json = ?,
               last_demotion_reason = ?, activated_by = NULL, activated_at = NULL, updated_at = ?
           WHERE kind_key = ?`
        ).run(
          totalSends,
          totalDemotions,
          input.eventId,
          input.promptVersion,
          JSON.stringify(mergedHashes),
          lastDemotionReason,
          now,
          kindKey
        );
        this.insertAuditStmt(db, {
          kindKey,
          eventType: demotedNow ? "demoted_to_draft_only" : "streak_reset",
          prevStatus: current.status,
          nextStatus: "draft_only",
          reason: demotionReason ?? `Reset streak after non-qualifying action '${input.action}'.`,
          actor: input.actor,
          triggerRef: input.eventId,
          createdAt: now,
        });
      }

      db.exec("COMMIT");
      return {
        kind: this.mustReadKind(db, kindKey),
        deduplicated: false,
        becameEligibleNow,
        demotedNow,
        demotionReason,
      };
    } catch (err) {
      try {
        db.exec("ROLLBACK");
      } catch {
        // ignore
      }
      throw err;
    } finally {
      db.close();
    }
  }

  activateKind(input: {
    kindKey: string;
    actor: string;
    promptVersion: string;
    citedArticleHashes?: Record<string, string>;
  }): { ok: boolean; error?: string; kind?: AutonomyKind } {
    const now = new Date().toISOString();
    const db = this.inboxStore.openRawDb();
    try {
      const row = db
        .prepare("SELECT * FROM autonomy_kinds WHERE kind_key = ? LIMIT 1")
        .get(input.kindKey) as Record<string, unknown> | undefined;
      if (!row) return { ok: false, error: `Unknown kind '${input.kindKey}'.` };
      const kind = this.hydrateKind(row);
      if (kind.status === "blocked") {
        return {
          ok: false,
          error: `Kind '${input.kindKey}' is permanently blocked from auto-send by safety policy.`,
          kind,
        };
      }
      if (kind.status !== "eligible" || kind.streak_count < AUTONOMY_STREAK_REQUIRED) {
        return {
          ok: false,
          error: `Kind '${input.kindKey}' requires ${String(AUTONOMY_STREAK_REQUIRED)} consecutive qualifying sends before activation (current streak=${String(kind.streak_count)}, status=${kind.status}).`,
          kind,
        };
      }

      const hashes = { ...kind.cited_article_hashes, ...(input.citedArticleHashes ?? {}) };
      db.exec("BEGIN IMMEDIATE");
      db.prepare(
        `UPDATE autonomy_kinds
         SET status = 'active', prompt_version = ?, cited_article_hashes_json = ?,
             activated_by = ?, activated_at = ?, updated_at = ?
         WHERE kind_key = ?`
      ).run(input.promptVersion, JSON.stringify(hashes), input.actor, now, now, input.kindKey);
      this.insertAuditStmt(db, {
        kindKey: input.kindKey,
        eventType: "human_activated_autosend",
        prevStatus: kind.status,
        nextStatus: "active",
        reason: `Human reviewer '${input.actor}' manually enabled auto-send after ${String(kind.streak_count)}-send streak.`,
        actor: input.actor,
        triggerRef: input.promptVersion,
        createdAt: now,
      });
      db.exec("COMMIT");
      return { ok: true, kind: this.mustReadKind(db, input.kindKey) };
    } catch (err) {
      try {
        db.exec("ROLLBACK");
      } catch {
        // ignore
      }
      throw err;
    } finally {
      db.close();
    }
  }

  demoteKind(input: {
    kindKey: string;
    reason: string;
    actor: string;
    triggerRef?: string | null;
  }): AutonomyKind | null {
    const now = new Date().toISOString();
    const db = this.inboxStore.openRawDb();
    try {
      const row = db
        .prepare("SELECT * FROM autonomy_kinds WHERE kind_key = ? LIMIT 1")
        .get(input.kindKey) as Record<string, unknown> | undefined;
      if (!row) return null;
      const current = this.hydrateKind(row);
      if (current.status === "blocked") return current;
      const wasElevated = current.status === "active" || current.status === "eligible";
      db.exec("BEGIN IMMEDIATE");
      db.prepare(
        `UPDATE autonomy_kinds
         SET status = 'draft_only', streak_count = 0, total_demotions = ?,
             last_demotion_reason = ?, activated_by = NULL, activated_at = NULL, updated_at = ?
         WHERE kind_key = ?`
      ).run(
        wasElevated ? current.total_demotions + 1 : current.total_demotions,
        input.reason,
        now,
        input.kindKey
      );
      this.insertAuditStmt(db, {
        kindKey: input.kindKey,
        eventType: "demoted_to_draft_only",
        prevStatus: current.status,
        nextStatus: "draft_only",
        reason: input.reason,
        actor: input.actor,
        triggerRef: input.triggerRef ?? null,
        createdAt: now,
      });
      db.exec("COMMIT");
      return this.mustReadKind(db, input.kindKey);
    } catch (err) {
      try {
        db.exec("ROLLBACK");
      } catch {
        // ignore
      }
      throw err;
    } finally {
      db.close();
    }
  }

  demoteAllActiveOrEligible(input: {
    reason: string;
    actor: string;
    triggerRef?: string | null;
    excludePromptVersion?: string;
  }): AutonomyKind[] {
    const candidates = this.listKinds().filter(
      (k) =>
        (k.status === "active" || k.status === "eligible") &&
        (input.excludePromptVersion === undefined || k.prompt_version !== input.excludePromptVersion)
    );
    const demoted: AutonomyKind[] = [];
    for (const k of candidates) {
      const res = this.demoteKind({
        kindKey: k.kind_key,
        reason: input.reason,
        actor: input.actor,
        triggerRef: input.triggerRef ?? null,
      });
      if (res) demoted.push(res);
    }
    return demoted;
  }

  recordAudit(input: {
    kindKey: string;
    eventType: string;
    prevStatus: string | null;
    nextStatus: string | null;
    reason: string;
    actor: string;
    triggerRef?: string | null;
  }): void {
    const db = this.inboxStore.openRawDb();
    const now = new Date().toISOString();
    try {
      this.insertAuditStmt(db, {
        kindKey: input.kindKey,
        eventType: input.eventType,
        prevStatus: input.prevStatus,
        nextStatus: input.nextStatus,
        reason: input.reason,
        actor: input.actor,
        triggerRef: input.triggerRef ?? null,
        createdAt: now,
      });
    } finally {
      db.close();
    }
  }

  listAudit(limit = 60): AutonomyAuditEvent[] {
    const db = this.inboxStore.openRawDb();
    try {
      const rows = db
        .prepare("SELECT * FROM autonomy_audit ORDER BY created_at DESC LIMIT ?")
        .all(limit) as Array<Record<string, unknown>>;
      return rows.map((r) => AutonomyAuditEventSchema.parse(r));
    } finally {
      db.close();
    }
  }

  private ensureKindRow(
    db: ReturnType<InboxStore["openRawDb"]>,
    input: {
      kindKey: string;
      intent: InboxIntent;
      subIntent: string;
      riskTier: RiskTier;
      status: AutonomyStatus;
      promptVersion: string;
      now: string;
    }
  ): AutonomyKind {
    const existing = db
      .prepare("SELECT * FROM autonomy_kinds WHERE kind_key = ? LIMIT 1")
      .get(input.kindKey) as Record<string, unknown> | undefined;
    if (existing) return this.hydrateKind(existing);
    db.prepare(
      `INSERT INTO autonomy_kinds (
        kind_key, intent, sub_intent, risk_tier, status, streak_count, total_sends, total_demotions,
        last_event_id, prompt_version, cited_article_hashes_json, last_demotion_reason,
        activated_by, activated_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, 0, 0, 0, NULL, ?, '{}', NULL, NULL, NULL, ?)`
    ).run(
      input.kindKey,
      input.intent,
      input.subIntent,
      input.riskTier,
      input.status,
      input.promptVersion,
      input.now
    );
    return this.mustReadKind(db, input.kindKey);
  }

  private mustReadKind(db: ReturnType<InboxStore["openRawDb"]>, kindKey: string): AutonomyKind {
    const row = db
      .prepare("SELECT * FROM autonomy_kinds WHERE kind_key = ? LIMIT 1")
      .get(kindKey) as Record<string, unknown>;
    return this.hydrateKind(row);
  }

  private insertAuditStmt(
    db: ReturnType<InboxStore["openRawDb"]>,
    entry: {
      kindKey: string;
      eventType: string;
      prevStatus: string | null;
      nextStatus: string | null;
      reason: string;
      actor: string;
      triggerRef: string | null;
      createdAt: string;
    }
  ): void {
    db.prepare(
      `INSERT INTO autonomy_audit (
        audit_id, kind_key, event_type, prev_status, next_status, reason, actor, trigger_ref, created_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
    ).run(
      `aud-${randomUUID().slice(0, 12)}`,
      entry.kindKey,
      entry.eventType,
      entry.prevStatus,
      entry.nextStatus,
      entry.reason,
      entry.actor,
      entry.triggerRef,
      entry.createdAt
    );
  }

  private hydrateKind(row: Record<string, unknown>): AutonomyKind {
    return AutonomyKindSchema.parse({
      kind_key: row["kind_key"],
      intent: InboxIntentSchema.parse(row["intent"]),
      sub_intent: row["sub_intent"],
      risk_tier: RiskTierSchema.parse(row["risk_tier"]),
      status: row["status"],
      streak_count: Number(row["streak_count"] ?? 0),
      total_sends: Number(row["total_sends"] ?? 0),
      total_demotions: Number(row["total_demotions"] ?? 0),
      last_event_id: typeof row["last_event_id"] === "string" ? row["last_event_id"] : null,
      prompt_version: typeof row["prompt_version"] === "string" ? row["prompt_version"] : null,
      cited_article_hashes: JSON.parse(
        typeof row["cited_article_hashes_json"] === "string" ? row["cited_article_hashes_json"] : "{}"
      ) as Record<string, string>,
      last_demotion_reason:
        typeof row["last_demotion_reason"] === "string" ? row["last_demotion_reason"] : null,
      activated_by: typeof row["activated_by"] === "string" ? row["activated_by"] : null,
      activated_at: typeof row["activated_at"] === "string" ? row["activated_at"] : null,
      updated_at: row["updated_at"],
    });
  }
}
