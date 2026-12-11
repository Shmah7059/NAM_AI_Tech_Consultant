import type { LlmClient } from "../llm/claudeClient.js";
import type { PromptRegistry } from "../plumbing/promptRegistry.js";
import {
  EditAnalysisOutputSchema,
  type EditAnalysisOutput,
  type FewShotExample,
  type HumanActionType,
  type InboxIntent,
  type LessonRecord,
  type RiskTier,
  type StoredEditAnalysis,
  type StructuredDiff,
} from "../schemas/inbox.js";
import { LearningStore } from "../storage/learningStore.js";
import { computeStructuredDiff } from "./diff.js";

const EDIT_ANALYSIS_JSON_SCHEMA: Record<string, unknown> = {
  type: "object",
  additionalProperties: false,
  required: [
    "categories",
    "severity",
    "has_factual_or_policy_edit",
    "lesson_scope",
    "lesson_key",
    "one_sentence_lesson",
  ],
  properties: {
    categories: {
      type: "array",
      minItems: 1,
      items: {
        type: "string",
        enum: [
          "tone",
          "length",
          "factual_fix",
          "missing_info",
          "wrong_policy",
          "structure",
          "greeting_signoff",
          "none",
        ],
      },
    },
    severity: { type: "string", enum: ["none", "minor", "moderate", "major", "critical"] },
    has_factual_or_policy_edit: { type: "boolean" },
    lesson_scope: { type: "string", enum: ["intent", "global"] },
    lesson_key: { type: "string" },
    one_sentence_lesson: { type: "string" },
  },
};

export interface AnalyzeAndRecordResult {
  deduplicated: boolean;
  structuredDiff: StructuredDiff;
  analysis: EditAnalysisOutput;
  storedAnalysis: StoredEditAnalysis;
  updatedLesson: LessonRecord | null;
  lessonActivatedNow: boolean;
  storedFewShot: FewShotExample | null;
  costInr: number;
  latencyMs: number;
}

export class EditAnalyzer {
  private readonly store: LearningStore;
  private readonly llm: LlmClient;
  private readonly promptRegistry: PromptRegistry;
  private readonly model: string;

  constructor(options: {
    store: LearningStore;
    llm: LlmClient;
    promptRegistry: PromptRegistry;
    model: string;
  }) {
    this.store = options.store;
    this.llm = options.llm;
    this.promptRegistry = options.promptRegistry;
    this.model = options.model;
  }

  async analyzeAndStoreOutcome(input: {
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
    customerSubject: string;
    customerSnippet: string;
    runId: string;
  }): Promise<AnalyzeAndRecordResult> {
    const structuredDiff = computeStructuredDiff(
      input.originalSubject,
      input.originalBody,
      input.finalSubject,
      input.finalBody
    );

    // Idempotency guard before invoking LLM or mutating lessons on replayed events.
    if (this.store.hasEditAnalysis(input.eventId)) {
      const existing = this.store.saveEditAnalysisAndUpdateLessons({
        eventId: input.eventId,
        emailId: input.emailId,
        intent: input.intent,
        subIntent: input.subIntent,
        riskTier: input.riskTier,
        action: input.action,
        originalSubject: input.originalSubject,
        originalBody: input.originalBody,
        finalSubject: input.finalSubject,
        finalBody: input.finalBody,
        structuredDiff,
        analysis: {
          categories: ["none"],
          severity: "none",
          has_factual_or_policy_edit: false,
          lesson_scope: "intent",
          lesson_key: "none",
          one_sentence_lesson: "Replayed outcome event ignored.",
        },
        customerSubject: input.customerSubject,
        customerSnippet: input.customerSnippet,
      });
      return {
        deduplicated: true,
        structuredDiff: existing.storedAnalysis.structured_diff,
        analysis: existing.storedAnalysis.analysis,
        storedAnalysis: existing.storedAnalysis,
        updatedLesson: null,
        lessonActivatedNow: false,
        storedFewShot: null,
        costInr: 0,
        latencyMs: 0,
      };
    }

    const unchanged =
      structuredDiff.normalized_edit_distance === 0 &&
      structuredDiff.added_lines === 0 &&
      structuredDiff.removed_lines === 0;

    let analysis: EditAnalysisOutput;
    let costInr = 0;
    let latencyMs = 0;

    if (input.action === "send_as_is" && unchanged) {
      analysis = EditAnalysisOutputSchema.parse({
        categories: ["none"],
        severity: "none",
        has_factual_or_policy_edit: false,
        lesson_scope: "intent",
        lesson_key: "none",
        one_sentence_lesson: "Draft approved without substantive edits.",
      });
    } else {
      const prompt = this.promptRegistry.loadPrompt("inbox_edit_analyze");
      const rendered = prompt.render({
        email_id: input.emailId,
        intent: input.intent,
        sub_intent: input.subIntent,
        risk_tier: input.riskTier,
        action: input.action,
        normalized_edit_distance: String(structuredDiff.normalized_edit_distance),
        diff_summary: structuredDiff.summary,
        original_subject: input.originalSubject,
        original_body: input.originalBody,
        final_subject: input.finalSubject,
        final_body: input.finalBody,
      });

      const resp = await this.llm.completeStructured({
        task: "task2_edit_analyze",
        runId: input.runId,
        model: this.model,
        promptVersion: `${prompt.name}@${prompt.version}`,
        promptText: rendered,
        toolName: "submit_edit_analysis",
        toolDescription: "Classify edit categories, severity, and a one-sentence reusable lesson.",
        inputSchema: EDIT_ANALYSIS_JSON_SCHEMA,
        outputSchema: EditAnalysisOutputSchema,
        notes: `email_id=${input.emailId} event_id=${input.eventId}`,
      });
      analysis = resp.output;
      costInr = resp.costInr;
      latencyMs = resp.latencyMs;

      // Deterministic safety enforcement on category -> severity & factual/policy flag.
      const hasFactOrPolicy =
        analysis.has_factual_or_policy_edit ||
        analysis.categories.includes("factual_fix") ||
        analysis.categories.includes("wrong_policy");
      if (hasFactOrPolicy) {
        analysis = EditAnalysisOutputSchema.parse({
          ...analysis,
          has_factual_or_policy_edit: true,
          severity:
            analysis.severity === "none" || analysis.severity === "minor"
              ? "major"
              : analysis.severity,
        });
      }
    }

    const saved = this.store.saveEditAnalysisAndUpdateLessons({
      eventId: input.eventId,
      emailId: input.emailId,
      intent: input.intent,
      subIntent: input.subIntent,
      riskTier: input.riskTier,
      action: input.action,
      originalSubject: input.originalSubject,
      originalBody: input.originalBody,
      finalSubject: input.finalSubject,
      finalBody: input.finalBody,
      structuredDiff,
      analysis,
      customerSubject: input.customerSubject,
      customerSnippet: input.customerSnippet,
    });

    return {
      deduplicated: saved.deduplicated,
      structuredDiff,
      analysis,
      storedAnalysis: saved.storedAnalysis,
      updatedLesson: saved.updatedLesson,
      lessonActivatedNow: saved.lessonActivatedNow,
      storedFewShot: saved.storedFewShot,
      costInr,
      latencyMs,
    };
  }
}
