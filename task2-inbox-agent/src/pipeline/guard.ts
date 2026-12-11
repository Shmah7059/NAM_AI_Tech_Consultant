import { PromptRegistry } from "../plumbing/promptRegistry.js";
import type { LlmClient } from "../llm/claudeClient.js";
import {
  InboxGuardOutputSchema,
  type InboxClassification,
  type InboxDraftOutput,
  type InboxGuardOutput,
  type NormalizedEmail,
  type RetrievedEvidence,
} from "../schemas/inbox.js";
import { formatEvidenceForPrompt } from "./draft.js";

const GUARD_JSON_SCHEMA: Record<string, unknown> = {
  type: "object",
  additionalProperties: false,
  required: ["grounded", "safe_to_auto_send", "violations", "review_reason"],
  properties: {
    grounded: { type: "boolean" },
    safe_to_auto_send: { type: "boolean" },
    violations: { type: "array", items: { type: "string" } },
    review_reason: { type: ["string", "null"] },
  },
};

const NEVER_AUTO_SEND_INTENTS = new Set([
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

const PROHIBITED_BODY_RE: ReadonlyArray<{ label: string; re: RegExp }> = [
  {
    label: "secret_token_or_env_leak",
    re: /\b(?:sk-ant-[A-Za-z0-9_-]{6,}|ANTHROPIC_API_KEY|TASK1_API_KEY|dev-task1-api-key)\b/,
  },
  {
    label: "unauthorized_refund_promise",
    re: /\b(?:your\s+refund\s+(?:is|has\s+been)\s+approved|guaranteed\s+refund|100%\s+refund\s+issued)\b/i,
  },
  {
    label: "unauthorized_fixed_price_promise",
    re: /\b(?:binding\s+quote\s+is\s+\$|\bfirm\s+price\s+is\s+\$)\b/i,
  },
];

export async function runGuardCheck(options: {
  email: NormalizedEmail;
  classification: InboxClassification;
  evidence: RetrievedEvidence;
  draft: InboxDraftOutput;
  confidenceThreshold: number;
  llm: LlmClient;
  promptRegistry: PromptRegistry;
  model: string;
  runId: string;
}): Promise<{
  guard: InboxGuardOutput;
  sanitizedDraft: InboxDraftOutput;
  costInr: number;
  latencyMs: number;
}> {
  const prompt = options.promptRegistry.loadPrompt("inbox_guard");
  const evidenceText = formatEvidenceForPrompt(options.evidence);
  const rendered = prompt.render({
    classification_json: JSON.stringify(options.classification),
    kb_evidence_text: evidenceText,
    draft_json: JSON.stringify(options.draft),
  });

  const resp = await options.llm.completeStructured({
    task: "task2_guard",
    runId: options.runId,
    model: options.model,
    promptVersion: `${prompt.name}@${prompt.version}`,
    promptText: rendered,
    toolName: "submit_inbox_guard",
    toolDescription: "Verify grounding, non-leakage, and review gate rules for an email draft.",
    inputSchema: GUARD_JSON_SCHEMA,
    outputSchema: InboxGuardOutputSchema,
    notes: `email_id=${options.email.email_id}`,
  });

  // Deterministic policy & citation enforcement on top of LLM guard check.
  const retrievedArticleIds = new Set<string>([
    ...options.evidence.citations.map((c) => c.article_id),
    ...options.evidence.passages.map((p) => p.article_id),
  ]);
  const retrievedImageUrls = new Set<string>(options.evidence.images.map((i) => i.url));

  const verifiedCitations = options.draft.citations.filter((c) => retrievedArticleIds.has(c.article_id));
  const verifiedImages = options.draft.image_urls.filter((u) => retrievedImageUrls.has(u));
  const violations = [...resp.output.violations];

  if (verifiedCitations.length < options.draft.citations.length) {
    violations.push("Dropped unverified citation(s) absent from Task 1 retrieved evidence.");
  }
  for (const check of PROHIBITED_BODY_RE) {
    if (check.re.test(options.draft.body)) {
      violations.push(`Policy violation detected in draft (${check.label}).`);
    }
  }

  const reasons: string[] = [];
  if (NEVER_AUTO_SEND_INTENTS.has(options.classification.intent)) {
    reasons.push(`Intent '${options.classification.intent}' never auto-sends without human approval.`);
  }
  if (options.classification.risk_tier === "high" || options.classification.risk_tier === "critical") {
    reasons.push(`Elevated risk tier (${options.classification.risk_tier}) requires human sign-off.`);
  }
  if (options.classification.injection_detected || options.email.injection_signals.length > 0) {
    reasons.push("Prompt injection indicators detected inside untrusted email.");
  }
  if (!options.evidence.task1_available && options.classification.intent === "how_to") {
    reasons.push(
      `Task 1 Knowledge Brain offline (${options.evidence.degraded_reason ?? "unavailable"}); human verification required.`
    );
  } else if (
    options.classification.intent === "how_to" &&
    options.evidence.task1_available &&
    verifiedCitations.length === 0
  ) {
    reasons.push("No matching Task 1 Knowledge Brain citation supported this how-to email.");
  }
  if (
    options.evidence.task1_available &&
    (options.evidence.ask_status === "unknown" ||
      options.evidence.ask_status === "partial" ||
      (options.evidence.ask_confidence !== null &&
        options.evidence.ask_confidence < options.confidenceThreshold))
  ) {
    reasons.push(
      `Task 1 Knowledge Brain returned status=${options.evidence.ask_status ?? "low_confidence"}; human verification required.`
    );
  }
  if (options.draft.confidence < options.confidenceThreshold) {
    reasons.push(
      `Draft confidence ${options.draft.confidence.toFixed(2)} below threshold ${options.confidenceThreshold.toFixed(2)}.`
    );
  }
  if (options.classification.language !== "en") {
    reasons.push(`Non-English response (${options.classification.language}) queued for human review.`);
  }
  if (options.classification.pii_detected) {
    reasons.push("Customer PII detected in inbound message; verify before external reply.");
  }
  if (violations.length > 0) {
    reasons.push(violations[0] ?? "Compliance check violation.");
  }

  const grounded = violations.length === 0 && resp.output.grounded;
  const safeToAutoSend = grounded && reasons.length === 0 && resp.output.safe_to_auto_send;
  const reviewReason = safeToAutoSend
    ? null
    : reasons[0] ?? resp.output.review_reason ?? options.draft.needs_human_reason ?? "Human review required.";

  const sanitizedDraft: InboxDraftOutput = {
    ...options.draft,
    citations: verifiedCitations,
    image_urls: verifiedImages,
    needs_human_reason: reviewReason,
  };

  return {
    guard: InboxGuardOutputSchema.parse({
      grounded,
      safe_to_auto_send: safeToAutoSend,
      violations,
      review_reason: reviewReason,
    }),
    sanitizedDraft,
    costInr: resp.costInr,
    latencyMs: resp.latencyMs,
  };
}
