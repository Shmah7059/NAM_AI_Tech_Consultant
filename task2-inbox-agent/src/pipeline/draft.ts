import { PromptRegistry } from "../plumbing/promptRegistry.js";
import type { LlmClient } from "../llm/claudeClient.js";
import {
  InboxDraftOutputSchema,
  type FewShotExample,
  type InboxClassification,
  type InboxDraftOutput,
  type LessonRecord,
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

export function formatLessonsForPrompt(lessons: LessonRecord[], tokenCap = 320): string {
  if (lessons.length === 0) return "(No active learned lessons for this intent yet.)";
  const lines: string[] = [];
  let usedTokens = 0;
  for (const lesson of lessons) {
    const line = `- [${lesson.scope}:${lesson.intent} | evidence=${String(lesson.evidence_count)}] ${lesson.lesson_text}`;
    const est = Math.max(8, Math.ceil(line.length / 4));
    if (usedTokens + est > tokenCap) break;
    lines.push(line);
    usedTokens += est;
  }
  return lines.length > 0 ? lines.join("\n") : "(No active learned lessons within token budget.)";
}

export function formatFewShotExamplesForPrompt(
  examples: FewShotExample[],
  tokenCap = 420
): string {
  if (examples.length === 0) return "(No stored human examples for this intent yet.)";
  const blocks: string[] = [];
  let usedTokens = 0;
  for (const ex of examples) {
    const block = `Example Customer: ${ex.customer_subject} — ${ex.customer_snippet.slice(0, 140)}\nHuman Reply: ${ex.human_reply.slice(0, 420)}`;
    const est = Math.max(12, Math.ceil(block.length / 4));
    if (usedTokens + est > tokenCap) break;
    blocks.push(block);
    usedTokens += est;
  }
  return blocks.length > 0 ? blocks.join("\n---\n") : "(No stored human examples within token budget.)";
}

export async function draftReply(options: {
  email: NormalizedEmail;
  classification: InboxClassification;
  evidence: RetrievedEvidence;
  llm: LlmClient;
  promptRegistry: PromptRegistry;
  model: string;
  runId: string;
  activeLessons?: LessonRecord[];
  fewShotExamples?: FewShotExample[];
  lessonTokenCap?: number;
  fewShotTokenCap?: number;
}): Promise<{
  draft: InboxDraftOutput;
  promptVersion: string;
  costInr: number;
  latencyMs: number;
}> {
  const voiceGuide = options.promptRegistry.loadPrompt("voice_guide");
  const draftPrompt = options.promptRegistry.loadPrompt("inbox_draft");
  const evidenceText = formatEvidenceForPrompt(options.evidence);
  const activeLessonsText = formatLessonsForPrompt(
    options.activeLessons ?? [],
    options.lessonTokenCap ?? 320
  );
  const fewShotExamplesText = formatFewShotExamplesForPrompt(
    options.fewShotExamples ?? [],
    options.fewShotTokenCap ?? 420
  );

  const rendered = draftPrompt.render({
    voice_guide: voiceGuide.template,
    active_lessons_text: activeLessonsText,
    few_shot_examples_text: fewShotExamplesText,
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

  const promptVersion = `${draftPrompt.name}@${draftPrompt.version}+${voiceGuide.name}@${voiceGuide.version}`;
  const resp = await options.llm.completeStructured({
    task: "task2_draft",
    runId: options.runId,
    model: options.model,
    promptVersion,
    promptText: rendered,
    toolName: "submit_inbox_draft",
    toolDescription: "Draft a grounded customer email reply strictly backed by verified KB evidence.",
    inputSchema: DRAFT_JSON_SCHEMA,
    outputSchema: InboxDraftOutputSchema,
    notes: `email_id=${options.email.email_id} intent=${options.classification.intent}`,
  });

  return {
    draft: resp.output,
    promptVersion,
    costInr: resp.costInr,
    latencyMs: resp.latencyMs,
  };
}
