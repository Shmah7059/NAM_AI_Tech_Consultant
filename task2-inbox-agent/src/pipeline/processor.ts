import { randomUUID } from "node:crypto";
import type { Task1Client } from "../clients/task1Client.js";
import type { LlmClient } from "../llm/claudeClient.js";
import type { PromptRegistry } from "../plumbing/promptRegistry.js";
import type {
  EmailQueueStatus,
  HumanActionRequest,
  InboundEmailRequest,
  InboxClassification,
  InboxDraftOutput,
  InboxGuardOutput,
  RetrievedEvidence,
} from "../schemas/inbox.js";
import { HumanActionRequestSchema } from "../schemas/inbox.js";
import { InboxStore, type InboxEmailDetail, type InboxQueueItem } from "../storage/inboxStore.js";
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
  cost_inr: number;
  latency_ms: number;
  is_simulated: boolean;
}

export class InboxProcessor {
  private readonly store: InboxStore;
  private readonly task1: Task1Client;
  private readonly llm: LlmClient;
  private readonly promptRegistry: PromptRegistry;
  private readonly modelFast: string;
  private readonly modelBalanced: string;
  private readonly draftConfidenceThreshold: number;

  constructor(options: {
    store: InboxStore;
    task1: Task1Client;
    llm: LlmClient;
    promptRegistry: PromptRegistry;
    modelFast: string;
    modelBalanced: string;
    draftConfidenceThreshold?: number;
  }) {
    this.store = options.store;
    this.task1 = options.task1;
    this.llm = options.llm;
    this.promptRegistry = options.promptRegistry;
    this.modelFast = options.modelFast;
    this.modelBalanced = options.modelBalanced;
    this.draftConfidenceThreshold = options.draftConfidenceThreshold ?? 0.72;
  }

  async processInbound(
    rawInput: InboundEmailRequest,
    options?: { emailId?: string; runId?: string }
  ): Promise<ProcessInboundResult> {
    const t0 = performance.now();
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

    const draftRes = await draftReply({
      email,
      classification: clsRes.classification,
      evidence: retRes.evidence,
      llm: this.llm,
      promptRegistry: this.promptRegistry,
      model: draftModel,
      runId,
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

    const saved: InboxQueueItem = this.store.saveProcessedEmail({
      email,
      classification: clsRes.classification,
      retrieved: retRes.evidence,
      draft: guardRes.sanitizedDraft,
      guard: guardRes.guard,
      costInr: totalCostInr,
      latencyMs: totalLatencyMs,
    });

    return {
      deduplicated: false,
      email_id: saved.email.email_id,
      thread_id: saved.email.thread_id,
      status: saved.status,
      classification: saved.classification,
      evidence: saved.retrieved,
      draft: saved.draft,
      guard: saved.guard,
      cost_inr: totalCostInr,
      latency_ms: totalLatencyMs,
      is_simulated: this.llm.isSimulated,
    };
  }

  async applyHumanAction(emailId: string, rawReq: HumanActionRequest): Promise<InboxEmailDetail> {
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

    return this.store.recordAction({
      emailId,
      action: req.action,
      ...(req.subject !== undefined ? { finalSubject: req.subject } : {}),
      ...(req.body !== undefined ? { finalBody: req.body } : {}),
      actor: req.actor,
      notes: actionNotes,
      ...(req.followup_due_at !== undefined ? { followupDueAt: req.followup_due_at } : {}),
      ...(req.followup_days !== undefined ? { followupDays: req.followup_days } : {}),
      expertTaskId,
    });
  }
}
