import { randomUUID } from "node:crypto";
import {
  AutonomyEngine,
  extractCitedArticleHashes,
  isKindPolicyBlocked,
  qualifiesAsUnchangedApprovedSend,
} from "../autonomy/ledger.js";
import type { Task1Client } from "../clients/task1Client.js";
import { EditAnalyzer } from "../learning/editAnalyzer.js";
import type { LlmClient } from "../llm/claudeClient.js";
import type { PromptRegistry } from "../plumbing/promptRegistry.js";
import type {
  AutonomyKind,
  EmailQueueStatus,
  HumanActionRequest,
  InboundEmailRequest,
  InboxClassification,
  InboxDraftOutput,
  InboxGuardOutput,
  RetrievedEvidence,
} from "../schemas/inbox.js";
import { HumanActionRequestSchema } from "../schemas/inbox.js";
import { AutonomyStore } from "../storage/autonomyStore.js";
import { InboxStore, type InboxEmailDetail, type InboxQueueItem } from "../storage/inboxStore.js";
import { LearningStore } from "../storage/learningStore.js";
import { classifyEmail } from "./classify.js";
import { draftReply } from "./draft.js";
import { runGuardCheck } from "./guard.js";
import { normalizeInboundEmail } from "./normalize.js";
import { retrieveFromTask1 } from "./retrieve.js";

export interface ProcessInboundResult {
  deduplicated: boolean;
  email_id: string;
  thread_id: string;
  status: EmailQueueStatus;
  classification?: InboxClassification;
  evidence?: RetrievedEvidence;
  draft?: InboxDraftOutput;
  guard?: InboxGuardOutput;
  auto_sent?: boolean;
  outbox_id?: string | null;
  undo_expires_at?: string | null;
  autonomy_reason?: string | null;
  demoted_kind_key?: string | null;
  cost_inr: number;
  latency_ms: number;
  is_simulated: boolean;
}

export class InboxProcessor {
  private readonly store: InboxStore;
  private readonly learningStore: LearningStore;
  private readonly autonomyStore: AutonomyStore;
  private readonly autonomyEngine: AutonomyEngine;
  private readonly editAnalyzer: EditAnalyzer;
  private readonly task1: Task1Client;
  private readonly llm: LlmClient;
  private readonly promptRegistry: PromptRegistry;
  private readonly modelFast: string;
  private readonly modelBalanced: string;
  private readonly draftConfidenceThreshold: number;
  private readonly lessonTokenCap: number;
  private readonly fewShotTokenCap: number;

  constructor(options: {
    store: InboxStore;
    learningStore?: LearningStore;
    autonomyStore?: AutonomyStore;
    task1: Task1Client;
    llm: LlmClient;
    promptRegistry: PromptRegistry;
    modelFast: string;
    modelBalanced: string;
    draftConfidenceThreshold?: number;
    lessonTokenCap?: number;
    fewShotTokenCap?: number;
  }) {
    this.store = options.store;
    this.learningStore = options.learningStore ?? new LearningStore(options.store);
    this.autonomyStore = options.autonomyStore ?? new AutonomyStore(options.store);
    this.task1 = options.task1;
    this.llm = options.llm;
    this.promptRegistry = options.promptRegistry;
    this.modelFast = options.modelFast;
    this.modelBalanced = options.modelBalanced;
    this.draftConfidenceThreshold = options.draftConfidenceThreshold ?? 0.72;
    this.lessonTokenCap = options.lessonTokenCap ?? 320;
    this.fewShotTokenCap = options.fewShotTokenCap ?? 420;
    this.editAnalyzer = new EditAnalyzer({
      store: this.learningStore,
      llm: this.llm,
      promptRegistry: this.promptRegistry,
      model: this.modelFast,
    });
    this.autonomyEngine = new AutonomyEngine({
      inboxStore: this.store,
      autonomyStore: this.autonomyStore,
      task1: this.task1,
    });
  }

  private getCurrentPromptBundle(): string {
    const draftVer = this.promptRegistry.loadPrompt("inbox_draft").version;
    const voiceVer = this.promptRegistry.loadPrompt("voice_guide").version;
    return `inbox_draft@${draftVer}+voice_guide@${voiceVer}`;
  }

  async processInbound(
    rawInput: InboundEmailRequest,
    options?: { emailId?: string; runId?: string; skipAutoSend?: boolean }
  ): Promise<ProcessInboundResult> {
    const t0 = performance.now();
    this.promptRegistry.setActiveOverrides(this.learningStore.getActivePromptOverrides());

    const existing = this.store.findByMessageId(rawInput.message_id);
    if (existing) {
      return {
        deduplicated: true,
        email_id: existing.email_id,
        thread_id: existing.thread_id,
        status: existing.status,
        cost_inr: 0,
        latency_ms: Number((performance.now() - t0).toFixed(2)),
        is_simulated: this.llm.isSimulated,
      };
    }

    const email = normalizeInboundEmail(
      rawInput,
      options?.emailId !== undefined ? { emailId: options.emailId } : undefined
    );
    const runId = options?.runId ?? `inbox-${email.email_id}-${randomUUID().slice(0, 6)}`;

    const clsRes = await classifyEmail({
      email,
      llm: this.llm,
      promptRegistry: this.promptRegistry,
      model: this.modelFast,
      runId,
    });

    // Trigger #2: inbound complaint matching prior auto-sent thread/sender immediately demotes that kind.
    const demotedKind: AutonomyKind | null = this.autonomyEngine.handleInboundComplaintCheck({
      threadId: email.thread_id,
      fromEmail: email.from_email,
      classification: clsRes.classification,
      emailId: email.email_id,
    });

    const retRes = await retrieveFromTask1({
      email,
      classification: clsRes.classification,
      task1: this.task1,
      llm: this.llm,
      model: this.modelFast,
      runId,
    });

    const draftModel =
      clsRes.classification.risk_tier === "high" ||
      clsRes.classification.risk_tier === "critical" ||
      clsRes.classification.language !== "en"
        ? this.modelBalanced
        : this.modelFast;

    const activeLessons = this.learningStore.getActiveLessonsForDraft(
      clsRes.classification.intent,
      this.lessonTokenCap
    );
    const fewShotExamples = this.learningStore.getFewShotExamplesForDraft(
      clsRes.classification.intent,
      this.fewShotTokenCap
    );

    const draftRes = await draftReply({
      email,
      classification: clsRes.classification,
      evidence: retRes.evidence,
      llm: this.llm,
      promptRegistry: this.promptRegistry,
      model: draftModel,
      runId,
      activeLessons,
      fewShotExamples,
      lessonTokenCap: this.lessonTokenCap,
      fewShotTokenCap: this.fewShotTokenCap,
    });

    const guardRes = await runGuardCheck({
      email,
      classification: clsRes.classification,
      evidence: retRes.evidence,
      draft: draftRes.draft,
      confidenceThreshold: this.draftConfidenceThreshold,
      llm: this.llm,
      promptRegistry: this.promptRegistry,
      model: this.modelFast,
      runId,
    });

    const totalCostInr = Number(
      (clsRes.costInr + retRes.costInr + draftRes.costInr + guardRes.costInr).toFixed(6)
    );
    const totalLatencyMs = Number((performance.now() - t0).toFixed(2));

    let saved: InboxQueueItem = this.store.saveProcessedEmail({
      email,
      classification: clsRes.classification,
      retrieved: retRes.evidence,
      draft: guardRes.sanitizedDraft,
      guard: guardRes.guard,
      costInr: totalCostInr,
      latencyMs: totalLatencyMs,
    });

    let autoSent = false;
    let outboxId: string | null = null;
    let undoExpiresAt: string | null = null;
    let autonomyReason: string | null = null;

    if (!options?.skipAutoSend && saved.status === "pending_review") {
      const gate = await this.autonomyEngine.evaluateAutoSendGate({
        emailId: saved.email.email_id,
        classification: clsRes.classification,
        evidence: retRes.evidence,
        guard: guardRes.guard,
        currentPromptVersion: draftRes.promptVersion,
      });
      autonomyReason = gate.reason;
      if (gate.allowed) {
        const autoRes = this.store.recordAutoSendOutbox({
          emailId: saved.email.email_id,
          threadId: saved.email.thread_id,
          toEmail: saved.email.from_email,
          subject: saved.draft.subject,
          body: saved.draft.body,
          kindKey: gate.kindKey,
          undoWindowSeconds: gate.controls.undo_window_seconds,
          followupDays: saved.draft.suggested_followup_days,
        });
        saved = autoRes.detail;
        autoSent = true;
        outboxId = autoRes.outbox.outbox_id;
        undoExpiresAt = autoRes.outbox.undo_expires_at;
      } else if (guardRes.guard.safe_to_auto_send) {
        // Low-risk draft passed content guards but autonomy gate held it (e.g., streak < 20, kill switch, or daily cap).
        this.store.setDraftReviewReason(saved.email.email_id, gate.reason);
        saved = {
          ...saved,
          review_reason: gate.reason,
          auto_send_allowed: false,
        };
      }
    }

    return {
      deduplicated: false,
      email_id: saved.email.email_id,
      thread_id: saved.email.thread_id,
      status: saved.status,
      classification: saved.classification,
      evidence: saved.retrieved,
      draft: saved.draft,
      guard: saved.guard,
      auto_sent: autoSent,
      outbox_id: outboxId,
      undo_expires_at: undoExpiresAt,
      autonomy_reason: autonomyReason,
      demoted_kind_key: demotedKind?.kind_key ?? null,
      cost_inr: totalCostInr,
      latency_ms: totalLatencyMs,
      is_simulated: this.llm.isSimulated,
    };
  }

  async applyHumanAction(emailId: string, rawReq: HumanActionRequest): Promise<InboxEmailDetail> {
    this.promptRegistry.setActiveOverrides(this.learningStore.getActivePromptOverrides());
    const req = HumanActionRequestSchema.parse(rawReq);
    const detail = this.store.getEmailDetail(emailId);
    if (!detail) {
      throw new Error(`Email '${emailId}' not found`);
    }

    let expertTaskId: string | null = null;
    let actionNotes = req.notes ?? "";
    if (req.action === "escalate_to_expert") {
      try {
        const expResp = await this.task1.createExpertTask({
          question: `${detail.email.subject}\n\nCustomer question: ${detail.email.normalized_body}`,
          conversationId: detail.email.thread_id,
          source: "task2_inbox",
          retrievedSnapshot: detail.retrieved.passages,
          requestId: `esc-${emailId}`,
        });
        expertTaskId = expResp.task.task_id;
        actionNotes = actionNotes
          ? `${actionNotes} (Task 1 expert_task_id=${expertTaskId})`
          : `Created Task 1 expert task ${expertTaskId}`;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        actionNotes = `Task 1 unavailable during escalation (${msg}); tracked in local follow-ups.`;
      }
    }

    const { detail: updatedDetail, event, deduplicated } = this.store.recordActionWithEvent({
      emailId,
      action: req.action,
      ...(req.subject !== undefined ? { finalSubject: req.subject } : {}),
      ...(req.body !== undefined ? { finalBody: req.body } : {}),
      actor: req.actor,
      notes: actionNotes,
      ...(req.followup_due_at !== undefined ? { followupDueAt: req.followup_due_at } : {}),
      ...(req.followup_days !== undefined ? { followupDays: req.followup_days } : {}),
      ...(req.event_id !== undefined ? { eventId: req.event_id } : {}),
      expertTaskId,
    });

    if (deduplicated) {
      // Idempotently ensure autonomy audit doesn't double-count replayed events.
      const controls = this.autonomyStore.getControls();
      this.autonomyStore.recordOutcomeProgression({
        eventId: event.event_id,
        intent: updatedDetail.classification.intent,
        subIntent: updatedDetail.classification.sub_intent,
        riskTier: updatedDetail.classification.risk_tier,
        blockedByPolicy: isKindPolicyBlocked(
          updatedDetail.classification.intent,
          updatedDetail.classification.risk_tier
        ),
        qualifiesUnchanged: false,
        hasFactualOrPolicyEdit: false,
        action: event.action,
        actor: event.actor,
        promptVersion: this.getCurrentPromptBundle(),
        citedArticleHashes: extractCitedArticleHashes(updatedDetail.retrieved),
        rollingQualityThreshold: controls.rolling_quality_threshold,
      });
      return updatedDetail;
    }

    const controls = this.autonomyStore.getControls();
    const blockedByPolicy = isKindPolicyBlocked(
      updatedDetail.classification.intent,
      updatedDetail.classification.risk_tier
    );
    const citedHashes = extractCitedArticleHashes(updatedDetail.retrieved);

    if (
      req.action === "send_as_is" ||
      req.action === "edit_and_send" ||
      req.action === "write_my_own"
    ) {
      const editRes = await this.editAnalyzer.analyzeAndStoreOutcome({
        eventId: event.event_id,
        emailId: updatedDetail.email.email_id,
        intent: updatedDetail.classification.intent,
        subIntent: updatedDetail.classification.sub_intent,
        riskTier: updatedDetail.classification.risk_tier,
        action: event.action,
        originalSubject: event.original_subject,
        originalBody: event.original_body,
        finalSubject: event.final_subject,
        finalBody: event.final_body,
        customerSubject: updatedDetail.email.subject,
        customerSnippet: updatedDetail.email.normalized_body,
        runId: `edit-analyze-${emailId}-${event.event_id}`,
      });

      const qualifies = qualifiesAsUnchangedApprovedSend({
        action: event.action,
        normalizedEditDistance: editRes.structuredDiff.normalized_edit_distance,
        hasFactualOrPolicyEdit: editRes.analysis.has_factual_or_policy_edit,
        severity: editRes.analysis.severity,
        grounded: updatedDetail.guard.grounded,
        blockedByPolicy,
        unchangedThreshold: controls.unchanged_edit_distance_threshold,
      });

      const inferredQuality =
        req.quality_score ??
        (event.action === "send_as_is"
          ? 0.96
          : editRes.analysis.has_factual_or_policy_edit
            ? 0.35
            : qualifies
              ? 0.92
              : editRes.analysis.severity === "minor"
                ? 0.85
                : 0.65);

      this.autonomyStore.recordOutcomeProgression({
        eventId: event.event_id,
        intent: updatedDetail.classification.intent,
        subIntent: updatedDetail.classification.sub_intent,
        riskTier: updatedDetail.classification.risk_tier,
        blockedByPolicy,
        qualifiesUnchanged: qualifies,
        hasFactualOrPolicyEdit: editRes.analysis.has_factual_or_policy_edit,
        action: event.action,
        actor: event.actor,
        promptVersion: this.getCurrentPromptBundle(),
        citedArticleHashes: citedHashes,
        qualityScore: inferredQuality,
        rollingQualityThreshold: controls.rolling_quality_threshold,
      });
    } else if (req.action === "escalate_to_expert") {
      this.autonomyStore.recordOutcomeProgression({
        eventId: event.event_id,
        intent: updatedDetail.classification.intent,
        subIntent: updatedDetail.classification.sub_intent,
        riskTier: updatedDetail.classification.risk_tier,
        blockedByPolicy,
        qualifiesUnchanged: false,
        hasFactualOrPolicyEdit: false,
        action: event.action,
        actor: event.actor,
        promptVersion: this.getCurrentPromptBundle(),
        citedArticleHashes: citedHashes,
        rollingQualityThreshold: controls.rolling_quality_threshold,
      });
    }

    return updatedDetail;
  }
}
