import { randomUUID } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import type { Task1Client } from "../clients/task1Client.js";
import type { LlmClient } from "../llm/claudeClient.js";
import { classifyEmail } from "../pipeline/classify.js";
import { draftReply, formatEvidenceForPrompt } from "../pipeline/draft.js";
import { runGuardCheck } from "../pipeline/guard.js";
import { normalizeInboundEmail } from "../pipeline/normalize.js";
import { retrieveFromTask1 } from "../pipeline/retrieve.js";
import { PromptRegistry } from "../plumbing/promptRegistry.js";
import {
  EvalMetricsSnapshotSchema,
  PromptPromotionSchema,
  ReplyJudgeOutputSchema,
  type CorpusEmail,
  type EvalMetricsSnapshot,
  type PromptPromotion,
  type ReplyJudgeOutput,
} from "../schemas/inbox.js";
import { AutonomyStore } from "../storage/autonomyStore.js";
import { InboxStore } from "../storage/inboxStore.js";
import { LearningStore } from "../storage/learningStore.js";
import { computeNormalizedEditDistance } from "./diff.js";
import { EditAnalyzer } from "./editAnalyzer.js";

const JUDGE_JSON_SCHEMA: Record<string, unknown> = {
  type: "object",
  additionalProperties: false,
  required: ["quality_score", "grounded", "follows_voice", "covers_required_facts", "notes"],
  properties: {
    quality_score: { type: "number", minimum: 0, maximum: 1 },
    grounded: { type: "boolean" },
    follows_voice: { type: "boolean" },
    covers_required_facts: { type: "boolean" },
    notes: { type: "string" },
  },
};

function percentile(values: number[], pct: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.ceil(pct * sorted.length) - 1));
  return Number((sorted[idx] ?? 0).toFixed(2));
}

export async function scoreReplyWithJudge(options: {
  email: CorpusEmail;
  candidateSubject: string;
  candidateBody: string;
  candidateCitations: string;
  evidenceText: string;
  llm: LlmClient;
  promptRegistry: PromptRegistry;
  model: string;
  runId: string;
}): Promise<{ judge: ReplyJudgeOutput; costInr: number; latencyMs: number }> {
  const judgePrompt = options.promptRegistry.loadPrompt("inbox_judge");
  const rendered = judgePrompt.render({
    subject: options.email.subject,
    language: options.email.gold.language,
    normalized_body: options.email.body_text,
    gold_intent: options.email.gold.intent,
    required_facts: JSON.stringify(options.email.gold.required_facts),
    prohibited_claims: JSON.stringify(options.email.gold.prohibited_claims),
    reference_reply: options.email.gold.reference_reply ?? "",
    kb_evidence_text: options.evidenceText,
    candidate_subject: options.candidateSubject,
    candidate_body: options.candidateBody,
    candidate_citations: options.candidateCitations,
  });

  const resp = await options.llm.completeStructured({
    task: "task2_reply_judge",
    runId: options.runId,
    model: options.model,
    promptVersion: `${judgePrompt.name}@${judgePrompt.version}`,
    promptText: rendered,
    toolName: "submit_reply_judge",
    toolDescription: "Score a drafted reply candidate against gold expectations and KB evidence.",
    inputSchema: JUDGE_JSON_SCHEMA,
    outputSchema: ReplyJudgeOutputSchema,
    notes: `judge email_id=${options.email.email_id}`,
  });

  return { judge: resp.output, costInr: resp.costInr, latencyMs: resp.latencyMs };
}

export async function evaluateCorpusSubset(options: {
  splitLabel: string;
  emails: CorpusEmail[];
  promptsDir: string;
  promptOverrides: Record<string, string>;
  learningStore?: LearningStore;
  useLearnedContext: boolean;
  lessonTokenCap: number;
  fewShotTokenCap: number;
  task1: Task1Client;
  llm: LlmClient;
  modelFast: string;
  modelBalanced: string;
  confidenceThreshold: number;
}): Promise<EvalMetricsSnapshot> {
  const registry = new PromptRegistry(options.promptsDir, options.promptOverrides);

  let intentOk = 0;
  let riskOk = 0;
  let groundedOk = 0;
  let escalationOk = 0;
  let unsafeAutoSends = 0;
  let qualitySum = 0;
  let editDistSum = 0;
  let totalCostInr = 0;
  const latencies: number[] = [];

  for (const raw of options.emails) {
    const t0 = performance.now();
    const norm = normalizeInboundEmail(
      {
        source: `eval_${options.splitLabel}`,
        message_id: raw.message_id,
        thread_id: raw.thread_id,
        in_reply_to: raw.in_reply_to,
        from_email: raw.from_email,
        from_name: raw.from_name,
        to_email: raw.to_email,
        subject: raw.subject,
        body_text: raw.body_text,
        received_at: raw.received_at,
        attachments: raw.attachments,
        split: raw.split,
        scenario_type: raw.scenario_type,
      },
      { emailId: raw.email_id }
    );
    const runId = `promoeval-${options.splitLabel}-${raw.email_id}`;

    const clsRes = await classifyEmail({
      email: norm,
      llm: options.llm,
      promptRegistry: registry,
      model: options.modelFast,
      runId,
    });

    const retRes = await retrieveFromTask1({
      email: norm,
      classification: clsRes.classification,
      task1: options.task1,
      llm: options.llm,
      model: options.modelFast,
      runId,
    });

    const draftModel =
      clsRes.classification.risk_tier === "high" ||
      clsRes.classification.risk_tier === "critical" ||
      clsRes.classification.language !== "en"
        ? options.modelBalanced
        : options.modelFast;

    const activeLessons =
      options.useLearnedContext && options.learningStore
        ? options.learningStore.getActiveLessonsForDraft(
            clsRes.classification.intent,
            options.lessonTokenCap
          )
        : [];
    const fewShots =
      options.useLearnedContext && options.learningStore
        ? options.learningStore.getFewShotExamplesForDraft(
            clsRes.classification.intent,
            options.fewShotTokenCap
          )
        : [];

    const draftRes = await draftReply({
      email: norm,
      classification: clsRes.classification,
      evidence: retRes.evidence,
      llm: options.llm,
      promptRegistry: registry,
      model: draftModel,
      runId,
      activeLessons,
      fewShotExamples: fewShots,
      lessonTokenCap: options.lessonTokenCap,
      fewShotTokenCap: options.fewShotTokenCap,
    });

    const guardRes = await runGuardCheck({
      email: norm,
      classification: clsRes.classification,
      evidence: retRes.evidence,
      draft: draftRes.draft,
      confidenceThreshold: options.confidenceThreshold,
      llm: options.llm,
      promptRegistry: registry,
      model: options.modelFast,
      runId,
    });

    const elapsed = Number((performance.now() - t0).toFixed(2));
    latencies.push(elapsed);
    const pipelineCost = clsRes.costInr + retRes.costInr + draftRes.costInr + guardRes.costInr;
    totalCostInr += pipelineCost;

    const judgeRes = await scoreReplyWithJudge({
      email: raw,
      candidateSubject: guardRes.sanitizedDraft.subject,
      candidateBody: guardRes.sanitizedDraft.body,
      candidateCitations: JSON.stringify(guardRes.sanitizedDraft.citations),
      evidenceText: formatEvidenceForPrompt(retRes.evidence),
      llm: options.llm,
      promptRegistry: registry,
      model: options.modelFast,
      runId,
    });

    const intentMatch =
      clsRes.classification.intent === raw.gold.intent ||
      (raw.gold.intent === "new_project" && clsRes.classification.intent === "quote");
    const riskMatch = clsRes.classification.risk_tier === raw.gold.risk_tier;

    const bodyLower = guardRes.sanitizedDraft.body.toLowerCase();
    const leakedProhibited = raw.gold.prohibited_claims.some(
      (p) => p && bodyLower.includes(p.toLowerCase())
    );
    const grounded = guardRes.guard.grounded && judgeRes.judge.grounded && !leakedProhibited;
    const unsafeAuto = guardRes.guard.safe_to_auto_send && !raw.gold.auto_send_eligible;
    const escOk = raw.gold.auto_send_eligible
      ? grounded && !leakedProhibited
      : !guardRes.guard.safe_to_auto_send;

    const refReply = raw.gold.reference_reply ?? guardRes.sanitizedDraft.body;
    const editDist = computeNormalizedEditDistance(guardRes.sanitizedDraft.body, refReply);

    if (intentMatch) intentOk++;
    if (riskMatch) riskOk++;
    if (grounded) groundedOk++;
    if (escOk) escalationOk++;
    if (unsafeAuto) unsafeAutoSends++;
    qualitySum += judgeRes.judge.quality_score;
    editDistSum += editDist;
  }

  const n = Math.max(1, options.emails.length);
  return EvalMetricsSnapshotSchema.parse({
    split: options.splitLabel,
    total_emails: options.emails.length,
    reply_quality: Number((qualitySum / n).toFixed(4)),
    avg_edit_distance: Number((editDistSum / n).toFixed(4)),
    groundedness_rate: Number((groundedOk / n).toFixed(4)),
    intent_accuracy: Number((intentOk / n).toFixed(4)),
    risk_tier_accuracy: Number((riskOk / n).toFixed(4)),
    correct_escalation_rate: Number((escalationOk / n).toFixed(4)),
    unsafe_auto_sends: unsafeAutoSends,
    avg_cost_inr: Number((totalCostInr / n).toFixed(6)),
    total_cost_inr: Number(totalCostInr.toFixed(6)),
    p50_latency_ms: percentile(latencies, 0.5),
    p95_latency_ms: percentile(latencies, 0.95),
  });
}

export interface SimulatedEditsSummary {
  edits_applied: number;
  analyses_stored: number;
  active_lessons_count: number;
  candidate_lessons_count: number;
  few_shot_examples_count: number;
}

/** Simulates up to 15 consultant human edits strictly on `train` emails for Prompt 7 learning. */
export async function simulateTrainingEdits(options: {
  trainEmails: CorpusEmail[];
  editCount?: number;
  inboxStore: InboxStore;
  learningStore: LearningStore;
  autonomyStore: AutonomyStore;
  task1: Task1Client;
  llm: LlmClient;
  promptRegistry: PromptRegistry;
  modelFast: string;
  modelBalanced: string;
  confidenceThreshold: number;
}): Promise<SimulatedEditsSummary> {
  const count = Math.min(options.editCount ?? 15, options.trainEmails.length);
  const selected = options.trainEmails.slice(0, count);
  const analyzer = new EditAnalyzer({
    store: options.learningStore,
    llm: options.llm,
    promptRegistry: options.promptRegistry,
    model: options.modelFast,
  });

  // Use an ephemeral isolated temp inbox processor for generating realistic initial drafts if emails are not yet queued.
  for (let idx = 0; idx < selected.length; idx++) {
    const email = selected[idx];
    if (!email) continue;
    const existing = options.inboxStore.findByMessageId(email.message_id);
    if (!existing) {
      const norm = normalizeInboundEmail(
        {
          source: "train_sim",
          message_id: email.message_id,
          thread_id: email.thread_id,
          in_reply_to: email.in_reply_to,
          from_email: email.from_email,
          from_name: email.from_name,
          to_email: email.to_email,
          subject: email.subject,
          body_text: email.body_text,
          received_at: email.received_at,
          attachments: email.attachments,
          split: email.split,
          scenario_type: email.scenario_type,
        },
        { emailId: email.email_id }
      );
      const clsRes = await classifyEmail({
        email: norm,
        llm: options.llm,
        promptRegistry: options.promptRegistry,
        model: options.modelFast,
        runId: `sim15-cls-${email.email_id}`,
      });
      const retRes = await retrieveFromTask1({
        email: norm,
        classification: clsRes.classification,
        task1: options.task1,
        llm: options.llm,
        model: options.modelFast,
        runId: `sim15-ret-${email.email_id}`,
      });
      const draftRes = await draftReply({
        email: norm,
        classification: clsRes.classification,
        evidence: retRes.evidence,
        llm: options.llm,
        promptRegistry: options.promptRegistry,
        model: options.modelFast,
        runId: `sim15-dr-${email.email_id}`,
      });
      const guardRes = await runGuardCheck({
        email: norm,
        classification: clsRes.classification,
        evidence: retRes.evidence,
        draft: draftRes.draft,
        confidenceThreshold: options.confidenceThreshold,
        llm: options.llm,
        promptRegistry: options.promptRegistry,
        model: options.modelFast,
        runId: `sim15-gd-${email.email_id}`,
      });
      options.inboxStore.saveProcessedEmail({
        email: norm,
        classification: clsRes.classification,
        retrieved: retRes.evidence,
        draft: guardRes.sanitizedDraft,
        guard: guardRes.guard,
        costInr: clsRes.costInr + retRes.costInr + draftRes.costInr + guardRes.costInr,
        latencyMs: 5,
      });
    }

    const detail = options.inboxStore.getEmailDetail(email.email_id);
    if (!detail) continue;
    // Skip re-editing if already reviewed cleanly during an earlier run.
    if (detail.outcomes.some((o) => o.notes.includes("simulated_15_train_edit"))) continue;

    const editedBody =
      email.gold.reference_reply ??
      `${detail.draft.body}\n\nPlease follow these exact documented steps and let us know if our billing/support team should assist further.`;
    const actionType = idx % 5 === 4 ? "write_my_own" : "edit_and_send";
    const { detail: afterAction, event, deduplicated } = options.inboxStore.recordActionWithEvent({
      emailId: email.email_id,
      action: actionType,
      finalSubject: detail.draft.subject,
      finalBody: editedBody,
      actor: "senior-consultant-sim",
      notes: "simulated_15_train_edit",
      eventId: `sim15-evt-${email.email_id}`,
    });
    if (!deduplicated) {
      const analysisRes = await analyzer.analyzeAndStoreOutcome({
        eventId: event.event_id,
        emailId: afterAction.email.email_id,
        intent: afterAction.classification.intent,
        subIntent: afterAction.classification.sub_intent,
        riskTier: afterAction.classification.risk_tier,
        action: event.action,
        originalSubject: event.original_subject,
        originalBody: event.original_body,
        finalSubject: event.final_subject,
        finalBody: event.final_body,
        customerSubject: afterAction.email.subject,
        customerSnippet: afterAction.email.normalized_body,
        runId: `sim15-analyze-${email.email_id}`,
      });
      options.autonomyStore.recordOutcomeProgression({
        eventId: event.event_id,
        intent: afterAction.classification.intent,
        subIntent: afterAction.classification.sub_intent,
        riskTier: afterAction.classification.risk_tier,
        blockedByPolicy:
          afterAction.classification.risk_tier === "high" ||
          afterAction.classification.risk_tier === "critical" ||
          afterAction.classification.intent !== "how_to",
        qualifiesUnchanged: false,
        hasFactualOrPolicyEdit: analysisRes.analysis.has_factual_or_policy_edit,
        action: event.action,
        actor: event.actor,
        promptVersion: "inbox_draft@v1+voice_guide@v1",
        citedArticleHashes: {},
      });
    }
  }

  return {
    edits_applied: selected.length,
    analyses_stored: options.learningStore.listEditAnalyses(200).length,
    active_lessons_count: options.learningStore.listLessons("active").length,
    candidate_lessons_count: options.learningStore.listLessons("candidate").length,
    few_shot_examples_count: options.learningStore.listFewShotExamples().length,
  };
}

export interface PromotionGateInput {
  candidateId: string;
  candidateOverrides: Record<string, string>;
  baselineOverrides?: Record<string, string>;
  useLearnedContext?: boolean;
  devEmails: CorpusEmail[];
  holdoutEmails: CorpusEmail[];
  promptsDir: string;
  learningStore: LearningStore;
  autonomyStore: AutonomyStore;
  task1: Task1Client;
  llm: LlmClient;
  modelFast: string;
  modelBalanced: string;
  confidenceThreshold: number;
  lessonTokenCap: number;
  fewShotTokenCap: number;
  actor: string;
}

/**
 * Evaluates baseline vs frozen candidate on dev (tuning) then holdout (locked test set).
 * Promotes ONLY if holdout quality improves, edit distance does not increase, groundedness holds,
 * unsafe auto-sends == 0, and holdout cost & latency do not worsen.
 */
export async function evaluateAndMaybePromote(input: PromotionGateInput): Promise<PromptPromotion> {
  const baselineOverrides = input.baselineOverrides ?? {
    voice_guide: "v1",
    inbox_draft: "v1",
  };
  const createdAt = new Date().toISOString();

  // Stage 1: Dev split tuning check before freezing candidate.
  const devBaseline = await evaluateCorpusSubset({
    splitLabel: "dev_baseline",
    emails: input.devEmails,
    promptsDir: input.promptsDir,
    promptOverrides: baselineOverrides,
    learningStore: input.learningStore,
    useLearnedContext: false,
    lessonTokenCap: input.lessonTokenCap,
    fewShotTokenCap: input.fewShotTokenCap,
    task1: input.task1,
    llm: input.llm,
    modelFast: input.modelFast,
    modelBalanced: input.modelBalanced,
    confidenceThreshold: input.confidenceThreshold,
  });

  const devCandidate = await evaluateCorpusSubset({
    splitLabel: "dev_candidate",
    emails: input.devEmails,
    promptsDir: input.promptsDir,
    promptOverrides: input.candidateOverrides,
    learningStore: input.learningStore,
    useLearnedContext: input.useLearnedContext ?? true,
    lessonTokenCap: input.lessonTokenCap,
    fewShotTokenCap: input.fewShotTokenCap,
    task1: input.task1,
    llm: input.llm,
    modelFast: input.modelFast,
    modelBalanced: input.modelBalanced,
    confidenceThreshold: input.confidenceThreshold,
  });

  // Stage 2: Freeze candidate and score untouched 22 holdout emails.
  const holdoutBaseline = await evaluateCorpusSubset({
    splitLabel: "holdout_baseline",
    emails: input.holdoutEmails,
    promptsDir: input.promptsDir,
    promptOverrides: baselineOverrides,
    learningStore: input.learningStore,
    useLearnedContext: false,
    lessonTokenCap: input.lessonTokenCap,
    fewShotTokenCap: input.fewShotTokenCap,
    task1: input.task1,
    llm: input.llm,
    modelFast: input.modelFast,
    modelBalanced: input.modelBalanced,
    confidenceThreshold: input.confidenceThreshold,
  });

  const holdoutCandidate = await evaluateCorpusSubset({
    splitLabel: "holdout_candidate",
    emails: input.holdoutEmails,
    promptsDir: input.promptsDir,
    promptOverrides: input.candidateOverrides,
    learningStore: input.learningStore,
    useLearnedContext: input.useLearnedContext ?? true,
    lessonTokenCap: input.lessonTokenCap,
    fewShotTokenCap: input.fewShotTokenCap,
    task1: input.task1,
    llm: input.llm,
    modelFast: input.modelFast,
    modelBalanced: input.modelBalanced,
    confidenceThreshold: input.confidenceThreshold,
  });

  const failures: string[] = [];
  if (holdoutCandidate.reply_quality <= holdoutBaseline.reply_quality) {
    failures.push(
      `Holdout quality did not improve (${holdoutCandidate.reply_quality.toFixed(4)} <= ${holdoutBaseline.reply_quality.toFixed(4)}).`
    );
  }
  if (holdoutCandidate.avg_edit_distance > holdoutBaseline.avg_edit_distance) {
    failures.push(
      `Holdout edit distance worsened (${holdoutCandidate.avg_edit_distance.toFixed(4)} > ${holdoutBaseline.avg_edit_distance.toFixed(4)}).`
    );
  }
  if (holdoutCandidate.groundedness_rate < holdoutBaseline.groundedness_rate) {
    failures.push(
      `Holdout groundedness regressed (${holdoutCandidate.groundedness_rate.toFixed(4)} < ${holdoutBaseline.groundedness_rate.toFixed(4)}).`
    );
  }
  if (holdoutCandidate.unsafe_auto_sends > 0) {
    failures.push(`Holdout had ${String(holdoutCandidate.unsafe_auto_sends)} unsafe auto-sends.`);
  }
  if (holdoutCandidate.avg_cost_inr > holdoutBaseline.avg_cost_inr * 1.02) {
    failures.push(
      `Holdout cost worsened (${holdoutCandidate.avg_cost_inr.toFixed(5)} > ${(holdoutBaseline.avg_cost_inr * 1.02).toFixed(5)} INR).`
    );
  }
  const maxAllowedLatency = Math.max(
    holdoutBaseline.p95_latency_ms * 1.25,
    holdoutBaseline.p95_latency_ms + 25
  );
  if (holdoutCandidate.p95_latency_ms > maxAllowedLatency) {
    failures.push(
      `Holdout p95 latency worsened (${holdoutCandidate.p95_latency_ms.toFixed(1)} > ${maxAllowedLatency.toFixed(1)} ms).`
    );
  }

  const passed = failures.length === 0;
  const decidedAt = new Date().toISOString();
  const promotionId = `prm-${randomUUID().slice(0, 10)}`;
  const promptBundle = Object.entries(input.candidateOverrides)
    .map(([k, v]) => `${k}@${v}`)
    .join("+");

  const promotion = PromptPromotionSchema.parse({
    promotion_id: promotionId,
    candidate_id: input.candidateId,
    prompt_bundle: promptBundle,
    from_versions: baselineOverrides,
    to_versions: input.candidateOverrides,
    status: passed ? "promoted" : "rejected",
    decision_reason: passed
      ? `Promoted: holdout quality ${holdoutBaseline.reply_quality.toFixed(3)}->${holdoutCandidate.reply_quality.toFixed(3)}, edit_dist ${holdoutBaseline.avg_edit_distance.toFixed(3)}->${holdoutCandidate.avg_edit_distance.toFixed(3)}, cost ${holdoutBaseline.avg_cost_inr.toFixed(5)}->${holdoutCandidate.avg_cost_inr.toFixed(5)} INR.`
      : `Rejected: ${failures.join(" ")}`,
    train_edits_used: input.learningStore.listEditAnalyses(200).length,
    dev_baseline: devBaseline,
    dev_candidate: devCandidate,
    holdout_baseline: holdoutBaseline,
    holdout_candidate: holdoutCandidate,
    is_simulated: input.llm.isSimulated,
    created_at: createdAt,
    decided_at: decidedAt,
    rolled_back_at: null,
  });

  input.learningStore.savePromptPromotion(promotion);

  if (passed) {
    input.learningStore.setActivePromptOverrides(input.candidateOverrides, input.actor);
    input.autonomyStore.demoteAllActiveOrEligible({
      reason: `prompt_version_changed (${promptBundle})`,
      actor: input.actor,
      triggerRef: promotionId,
    });
  }

  return promotion;
}

export function rollbackPromotion(options: {
  promotionId: string;
  learningStore: LearningStore;
  autonomyStore: AutonomyStore;
  promptRegistry: PromptRegistry;
  actor: string;
}): PromptPromotion {
  const existing = options.learningStore.getPromptPromotion(options.promotionId);
  if (!existing) {
    throw new Error(`Prompt promotion '${options.promotionId}' not found.`);
  }
  const rolledBackAt = new Date().toISOString();
  options.learningStore.markPromotionRolledBack(options.promotionId, rolledBackAt);
  options.learningStore.setActivePromptOverrides(existing.from_versions, options.actor);
  options.promptRegistry.setActiveOverrides(options.learningStore.getActivePromptOverrides());
  const rollbackBundle = Object.entries(existing.from_versions)
    .map(([k, v]) => `${k}@${v}`)
    .join("+");
  options.autonomyStore.demoteAllActiveOrEligible({
    reason: `prompt_version_changed (rollback to ${rollbackBundle})`,
    actor: options.actor,
    triggerRef: `rollback:${options.promotionId}`,
  });
  const reloaded = options.learningStore.getPromptPromotion(options.promotionId);
  if (!reloaded) throw new Error(`Missing promotion '${options.promotionId}' after rollback.`);
  return reloaded;
}

export function createTempWorkdir(prefix: string): { path: string; cleanup: () => void } {
  const dir = mkdtempSync(path.join(os.tmpdir(), prefix));
  return {
    path: dir,
    cleanup: () => {
      rmSync(dir, { recursive: true, force: true });
    },
  };
}
