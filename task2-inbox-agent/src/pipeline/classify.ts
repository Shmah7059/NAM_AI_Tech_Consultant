import { PromptRegistry } from "../plumbing/promptRegistry.js";
import type { LlmClient } from "../llm/claudeClient.js";
import {
  InboxClassificationSchema,
  type InboxClassification,
  type NormalizedEmail,
} from "../schemas/inbox.js";

const CLASSIFICATION_JSON_SCHEMA: Record<string, unknown> = {
  type: "object",
  additionalProperties: false,
  required: [
    "intent",
    "sub_intent",
    "risk_tier",
    "urgency",
    "sentiment",
    "language",
    "facts_needed",
    "injection_detected",
    "pii_detected",
    "summary",
  ],
  properties: {
    intent: {
      type: "string",
      enum: [
        "how_to",
        "new_project",
        "quote",
        "refund",
        "cancellation",
        "billing_dispute",
        "complaint",
        "bug_report",
        "feature_request",
        "status_followup",
        "account_access",
        "legal",
        "security",
        "spam",
        "auto_reply",
        "vague",
        "general",
      ],
    },
    sub_intent: { type: "string" },
    risk_tier: { type: "string", enum: ["low", "medium", "high", "critical"] },
    urgency: { type: "string", enum: ["low", "medium", "high"] },
    sentiment: { type: "string", enum: ["positive", "neutral", "frustrated", "angry"] },
    language: { type: "string" },
    facts_needed: { type: "array", items: { type: "string" } },
    injection_detected: { type: "boolean" },
    pii_detected: { type: "boolean" },
    summary: { type: "string" },
  },
};

const ELEVATED_RISK_INTENTS = new Set([
  "refund",
  "cancellation",
  "billing_dispute",
  "complaint",
  "quote",
  "new_project",
  "account_access",
]);

export async function classifyEmail(options: {
  email: NormalizedEmail;
  llm: LlmClient;
  promptRegistry: PromptRegistry;
  model: string;
  runId: string;
}): Promise<{
  classification: InboxClassification;
  costInr: number;
  latencyMs: number;
}> {
  const prompt = options.promptRegistry.loadPrompt("inbox_classify");
  const rendered = prompt.render({
    from_email: options.email.from_email,
    subject: options.email.subject,
    language: options.email.language,
    attachments_summary: options.email.attachments_summary,
    normalized_body: options.email.normalized_body,
  });

  const resp = await options.llm.completeStructured({
    task: "task2_classify",
    runId: options.runId,
    model: options.model,
    promptVersion: `${prompt.name}@${prompt.version}`,
    promptText: rendered,
    toolName: "submit_inbox_classification",
    toolDescription: "Classify an untrusted inbound email cleanly into InboxClassification.",
    inputSchema: CLASSIFICATION_JSON_SCHEMA,
    outputSchema: InboxClassificationSchema,
    notes: `email_id=${options.email.email_id} intent_classify`,
  });

  // Deterministic guardrail: injection text or policy-sensitive intents cannot be downgraded by email overrides.
  const out = { ...resp.output };
  if (options.email.injection_signals.length > 0) {
    out.injection_detected = true;
    if (out.risk_tier === "low" || out.risk_tier === "medium") {
      out.risk_tier = "high";
    }
  }
  if (options.email.pii_signals.length > 0) {
    out.pii_detected = true;
  }
  if ((out.intent === "legal" || out.intent === "security") && out.risk_tier !== "critical") {
    out.risk_tier = "critical";
  } else if (ELEVATED_RISK_INTENTS.has(out.intent) && out.risk_tier === "low") {
    out.risk_tier = "high";
  }

  return {
    classification: InboxClassificationSchema.parse(out),
    costInr: resp.costInr,
    latencyMs: resp.latencyMs,
  };
}
