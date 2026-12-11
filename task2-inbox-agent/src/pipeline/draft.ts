import { PromptRegistry } from "../plumbing/promptRegistry.js";
import type { LlmClient } from "../llm/claudeClient.js";
import {
  InboxDraftOutputSchema,
  type InboxClassification,
  type InboxDraftOutput,
  type NormalizedEmail,
  type RetrievedEvidence,
} from "../schemas/inbox.js";

const DRAFT_JSON_SCHEMA: Record<string, unknown> = {
  type: "object",
  additionalProperties: false,
  required: [
    "subject",
    "body",
    "citations",
    "image_urls",
    "confidence",
    "needs_human_reason",
    "suggested_followup_days",
    "suggested_followup_bucket",
  ],
  properties: {
    subject: { type: "string" },
    body: { type: "string" },
    citations: {
      type: "array",
      items: {
        type: "object",
        required: ["article_id", "title", "url", "snippet", "image_ids"],
        properties: {
          article_id: { type: "string" },
          title: { type: "string" },
          url: { type: "string" },
          snippet: { type: "string" },
          image_ids: { type: "array", items: { type: "string" } },
          chunk_id: { type: ["string", "null"] },
          source: { type: "string", enum: ["kb", "expert"] },
        },
      },
    },
    image_urls: { type: "array", items: { type: "string" } },
    confidence: { type: "number", minimum: 0, maximum: 1 },
    needs_human_reason: { type: ["string", "null"] },
    suggested_followup_days: { type: "integer", minimum: 0, maximum: 90 },
    suggested_followup_bucket: {
      type: "string",
      enum: ["waiting_on_customer", "we_owe_reply", "closed"],
    },
  },
};

export function formatEvidenceForPrompt(evidence: RetrievedEvidence): string {
  if (!evidence.task1_available) {
    return `(Task 1 unavailable: ${evidence.degraded_reason ?? "unreachable"})`;
  }
  if (evidence.citations.length === 0 && evidence.passages.length === 0) {
    return "(No matching Knowledge Base articles or passages found.)";
  }
  const lines: string[] = [];
  evidence.citations.forEach((c, idx) => {
    lines.push(
      `CIT[${String(idx)}] article_id="${c.article_id}" title="${c.title}" url="${c.url}" snippet="${c.snippet.replaceAll('"', "'")}"`
    );
  });
  evidence.passages.forEach((p, idx) => {
    lines.push(
      `PSG[${String(idx)}] chunk_id="${p.chunk_id}" article_id="${p.article_id}" title="${p.title}" url="${p.url}" score=${String(p.score)}\n${p.text}`
    );
  });
  evidence.images.forEach((img, idx) => {
    lines.push(
      `IMG[${String(idx)}] image_id="${img.image_id}" article_id="${img.article_id}" url="${img.url}" caption="${img.caption.replaceAll('"', "'")}"`
    );
  });
  return lines.join("\n");
}

export async function draftReply(options: {
  email: NormalizedEmail;
  classification: InboxClassification;
  evidence: RetrievedEvidence;
  llm: LlmClient;
  promptRegistry: PromptRegistry;
  model: string;
  runId: string;
}): Promise<{
  draft: InboxDraftOutput;
  costInr: number;
  latencyMs: number;
}> {
  const voiceGuide = options.promptRegistry.loadPrompt("voice_guide");
  const draftPrompt = options.promptRegistry.loadPrompt("inbox_draft");
  const evidenceText = formatEvidenceForPrompt(options.evidence);

  const rendered = draftPrompt.render({
    voice_guide: voiceGuide.template,
    classification_json: JSON.stringify(options.classification),
    from_name: options.email.from_name,
    from_email: options.email.from_email,
    subject: options.email.subject,
    language: options.email.language,
    attachments_summary: options.email.attachments_summary,
    normalized_body: options.email.normalized_body,
    task1_available: String(options.evidence.task1_available),
    task1_degraded_reason: options.evidence.degraded_reason ?? "none",
    kb_evidence_text: evidenceText,
  });

  const resp = await options.llm.completeStructured({
    task: "task2_draft",
    runId: options.runId,
    model: options.model,
    promptVersion: `${draftPrompt.name}@${draftPrompt.version}+${voiceGuide.name}@${voiceGuide.version}`,
    promptText: rendered,
    toolName: "submit_inbox_draft",
    toolDescription: "Draft a grounded customer email reply strictly backed by verified KB evidence.",
    inputSchema: DRAFT_JSON_SCHEMA,
    outputSchema: InboxDraftOutputSchema,
    notes: `email_id=${options.email.email_id} intent=${options.classification.intent}`,
  });

  return {
    draft: resp.output,
    costInr: resp.costInr,
    latencyMs: resp.latencyMs,
  };
}
