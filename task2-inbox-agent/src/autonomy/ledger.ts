import { createHash } from "node:crypto";
import { Task1HttpError, type Task1Client } from "../clients/task1Client.js";
import type {
  AutonomyControls,
  AutonomyKind,
  EditSeverity,
  InboxClassification,
  InboxGuardOutput,
  InboxIntent,
  RetrievedEvidence,
  RiskTier,
} from "../schemas/inbox.js";
import { AutonomyStore, buildKindKey } from "../storage/autonomyStore.js";
import { InboxStore } from "../storage/inboxStore.js";

export const PERMANENTLY_BLOCKED_AUTOSEND_INTENTS = new Set<InboxIntent>([
  "refund",
  "cancellation",
  "billing_dispute",
  "complaint",
  "quote",
  "new_project",
  "legal",
  "security",
  "account_access",
  "bug_report",
  "feature_request",
  "status_followup",
  "spam",
  "auto_reply",
  "vague",
]);

export function isKindPolicyBlocked(intent: InboxIntent, riskTier: RiskTier): boolean {
  return riskTier !== "low" || PERMANENTLY_BLOCKED_AUTOSEND_INTENTS.has(intent);
}

/**
 * Documents what counts as a qualifying "unchanged human-approved send":
 * - Must NOT be a policy-blocked intent or elevated risk tier.
 * - Groundedness guard must pass (`grounded === true`).
 * - Either approved with zero edits (`send_as_is`), OR edited only lightly
 *   (`edit_and_send` with `normalized_edit_distance <= unchangedThreshold` [default 0.08],
 *   `has_factual_or_policy_edit === false`, and `severity` in `["none", "minor"]`).
 */
export function qualifiesAsUnchangedApprovedSend(input: {
  action: string;
  normalizedEditDistance: number;
  hasFactualOrPolicyEdit: boolean;
  severity: EditSeverity;
  grounded: boolean;
  blockedByPolicy: boolean;
  unchangedThreshold: number;
}): boolean {
  if (input.blockedByPolicy || !input.grounded) return false;
  if (input.action === "send_as_is") return true;
  if (input.action !== "edit_and_send") return false;
  return (
    input.normalizedEditDistance <= input.unchangedThreshold &&
    !input.hasFactualOrPolicyEdit &&
    (input.severity === "none" || input.severity === "minor")
  );
}

export function extractCitedArticleHashes(evidence: RetrievedEvidence): Record<string, string> {
  const hashes: Record<string, string> = {};
  for (const p of evidence.passages) {
    if (p.article_id && p.article_hash) {
      hashes[p.article_id] = p.article_hash;
    }
  }
  for (const c of evidence.citations) {
    if (c.article_id && !hashes[c.article_id]) {
      hashes[c.article_id] = createHash("sha256")
        .update(`${c.title}\n${c.snippet}`, "utf-8")
        .digest("hex")
        .slice(0, 16);
    }
  }
  return hashes;
}

export interface AutoSendGateDecision {
  allowed: boolean;
  reason: string;
  kindKey: string;
  kindStatus: string;
  controls: AutonomyControls;
  demotedReason: string | null;
}

export class AutonomyEngine {
  private readonly inboxStore: InboxStore;
  private readonly autonomyStore: AutonomyStore;
  private readonly task1: Task1Client;

  constructor(options: {
    inboxStore: InboxStore;
    autonomyStore: AutonomyStore;
    task1: Task1Client;
  }) {
    this.inboxStore = options.inboxStore;
    this.autonomyStore = options.autonomyStore;
    this.task1 = options.task1;
  }

  /** Trigger #2: A customer complaint in the same thread or from the same recipient after an auto-send demotes that kind immediately. */
  handleInboundComplaintCheck(input: {
    threadId: string;
    fromEmail: string;
    classification: InboxClassification;
    emailId: string;
  }): AutonomyKind | null {
    const isComplaintSignal =
      input.classification.intent === "complaint" || input.classification.sentiment === "angry";
    if (!isComplaintSignal) return null;

    const prior = this.inboxStore.findPriorAutoSendForThreadOrSender(
      input.threadId,
      input.fromEmail
    );
    if (!prior) return null;

    return this.autonomyStore.demoteKind({
      kindKey: prior.kind_key,
      reason: `post_autosend_complaint (followup email ${input.emailId}, outbox ${prior.outbox_id})`,
      actor: "autonomy-engine",
      triggerRef: input.emailId,
    });
  }

  /** Trigger #4: Check cited KB article hashes against live Task 1 /v1/articles/{id}; demote if modified or removed. */
  async checkKbDriftForKind(kind: AutonomyKind, evidence?: RetrievedEvidence): Promise<string | null> {
    if (kind.status !== "active" && kind.status !== "eligible") return null;
    const savedEntries = Object.entries(kind.cited_article_hashes);
    if (savedEntries.length === 0) return null;

    // First check fast passage hashes already returned during retrieval.
    if (evidence) {
      for (const p of evidence.passages) {
        const prevHash = kind.cited_article_hashes[p.article_id];
        if (prevHash && p.article_hash && prevHash !== p.article_hash) {
          const reason = `cited_kb_article_changed (${p.article_id} hash updated)`;
          this.autonomyStore.demoteKind({
            kindKey: kind.kind_key,
            reason,
            actor: "autonomy-engine",
            triggerRef: p.article_id,
          });
          return reason;
        }
      }
    }

    // Verify each saved cited article via Task 1 GET /v1/articles/{id}.
    for (const [articleId, prevHash] of savedEntries) {
      try {
        const article = await this.task1.getArticle(articleId, `drift-${kind.kind_key}`);
        if (article.status !== "active" || article.content_hash !== prevHash) {
          const reason = `cited_kb_article_changed (${articleId} status=${article.status})`;
          this.autonomyStore.demoteKind({
            kindKey: kind.kind_key,
            reason,
            actor: "autonomy-engine",
            triggerRef: articleId,
          });
          return reason;
        }
      } catch (err) {
        if (err instanceof Task1HttpError && (err.statusCode === 404 || err.statusCode === 410)) {
          const reason = `cited_kb_article_changed (${articleId} removed HTTP ${String(err.statusCode)})`;
          this.autonomyStore.demoteKind({
            kindKey: kind.kind_key,
            reason,
            actor: "autonomy-engine",
            triggerRef: articleId,
          });
          return reason;
        }
        // Other HTTP/network errors hold auto-send safely in evaluateAutoSendGate without corrupting state.
      }
    }
    return null;
  }

  /** Refreshes canonical content hashes from Task 1 at human activation time when available. */
  async activateKindWithFreshHashes(input: {
    kindKey: string;
    actor: string;
    promptVersion: string;
    evidenceArticleIds?: string[];
  }): Promise<{ ok: boolean; error?: string; kind?: AutonomyKind }> {
    const existing = this.autonomyStore.getKind(input.kindKey);
    const candidateIds = new Set<string>([
      ...(existing ? Object.keys(existing.cited_article_hashes) : []),
      ...(input.evidenceArticleIds ?? []),
    ]);
    const freshHashes: Record<string, string> = {};
    for (const articleId of candidateIds) {
      try {
        const art = await this.task1.getArticle(articleId, `activate-${input.kindKey}`);
        if (art.status === "active") {
          freshHashes[articleId] = art.content_hash;
        }
      } catch {
        // Fallback to previously captured passage hashes if Task 1 endpoint is offline or article stubbed.
      }
    }
    return this.autonomyStore.activateKind({
      kindKey: input.kindKey,
      actor: input.actor,
      promptVersion: input.promptVersion,
      citedArticleHashes: freshHashes,
    });
  }

  /** Evaluates every runtime gate before permitting an automatic send into the 5-minute undo outbox. */
  async evaluateAutoSendGate(input: {
    emailId: string;
    classification: InboxClassification;
    evidence: RetrievedEvidence;
    guard: InboxGuardOutput;
    currentPromptVersion: string;
    nowIso?: string;
  }): Promise<AutoSendGateDecision> {
    const nowIso = input.nowIso ?? new Date().toISOString();
    this.inboxStore.finalizeMaturedAutoSends(nowIso);

    const kindKey = buildKindKey(
      input.classification.intent,
      input.classification.sub_intent,
      input.classification.risk_tier
    );
    const controls = this.autonomyStore.getControls(nowIso);
    const blocked = isKindPolicyBlocked(
      input.classification.intent,
      input.classification.risk_tier
    );
    const kind = this.autonomyStore.getKind(kindKey);

    if (blocked || !input.guard.safe_to_auto_send) {
      return {
        allowed: false,
        reason: input.guard.review_reason ?? `Auto-send prohibited for ${kindKey}.`,
        kindKey,
        kindStatus: blocked ? "blocked" : (kind?.status ?? "draft_only"),
        controls,
        demotedReason: null,
      };
    }

    if (!kind || kind.status !== "active") {
      return {
        allowed: false,
        reason:
          kind?.status === "eligible"
            ? `Kind '${kindKey}' reached ${String(kind.streak_count)}-send streak and awaits human activation.`
            : `Kind '${kindKey}' is in draft-only mode (streak ${String(kind?.streak_count ?? 0)}/20).`,
        kindKey,
        kindStatus: kind?.status ?? "draft_only",
        controls,
        demotedReason: null,
      };
    }

    // Trigger #5: Prompt-version drift demotes active kinds back to draft-only.
    if (kind.prompt_version && kind.prompt_version !== input.currentPromptVersion) {
      const reason = `prompt_version_changed (${kind.prompt_version} -> ${input.currentPromptVersion})`;
      this.autonomyStore.demoteKind({
        kindKey,
        reason,
        actor: "autonomy-engine",
        triggerRef: input.emailId,
      });
      return {
        allowed: false,
        reason: `Autonomy demoted: ${reason}.`,
        kindKey,
        kindStatus: "draft_only",
        controls,
        demotedReason: reason,
      };
    }

    // Trigger #4: KB drift check across cited articles.
    const kbDriftReason = await this.checkKbDriftForKind(kind, input.evidence);
    if (kbDriftReason) {
      return {
        allowed: false,
        reason: `Autonomy demoted: ${kbDriftReason}.`,
        kindKey,
        kindStatus: "draft_only",
        controls,
        demotedReason: kbDriftReason,
      };
    }

    // Global kill switch enforcement.
    if (controls.kill_switch_enabled) {
      const reason = "Global auto-send kill switch is enabled; held for human review.";
      this.autonomyStore.recordAudit({
        kindKey,
        eventType: "autosend_blocked_kill_switch",
        prevStatus: "active",
        nextStatus: "active",
        reason,
        actor: "autonomy-engine",
        triggerRef: input.emailId,
      });
      return {
        allowed: false,
        reason,
        kindKey,
        kindStatus: "active",
        controls,
        demotedReason: null,
      };
    }

    // Daily cap enforcement.
    if (controls.auto_sent_today >= controls.daily_cap) {
      const reason = `Daily auto-send cap (${String(controls.daily_cap)}) reached; held for human review.`;
      this.autonomyStore.recordAudit({
        kindKey,
        eventType: "autosend_blocked_daily_cap",
        prevStatus: "active",
        nextStatus: "active",
        reason,
        actor: "autonomy-engine",
        triggerRef: input.emailId,
      });
      return {
        allowed: false,
        reason,
        kindKey,
        kindStatus: "active",
        controls,
        demotedReason: null,
      };
    }

    this.autonomyStore.recordAudit({
      kindKey,
      eventType: "autosend_dispatched_to_undo_window",
      prevStatus: "active",
      nextStatus: "active",
      reason: `Auto-sent email '${input.emailId}' into ${String(controls.undo_window_seconds)}s undo window.`,
      actor: "autonomy-engine",
      triggerRef: input.emailId,
    });

    return {
      allowed: true,
      reason: `Auto-sent (${kindKey}); ${String(controls.undo_window_seconds)}s undo window open.`,
      kindKey,
      kindStatus: "active",
      controls,
      demotedReason: null,
    };
  }
}
