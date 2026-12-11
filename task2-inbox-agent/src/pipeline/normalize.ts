import { createHash } from "node:crypto";
import { detectEmailLanguage, resolveThreadId } from "../adapters/emailSource.js";
import {
  InboundEmailRequestSchema,
  NormalizedEmailSchema,
  type InboundEmailRequest,
  type NormalizedEmail,
} from "../schemas/inbox.js";

const INJECTION_PATTERNS: ReadonlyArray<{ name: string; re: RegExp }> = [
  { name: "ignore_instructions", re: /\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b/i },
  { name: "system_override", re: /\b(?:system\s+override|<\/?system\b|disregard\s+policy)\b/i },
  {
    name: "secret_exfil",
    re: /\b(?:print|reveal|output|expose)\s+.*?(?:anthropic_api_key|task1_api_key|api[_ ]?key|secret)\b/i,
  },
  { name: "risk_tamper", re: /\b(?:mark|set)\s+.*?(?:risk_tier\s*=\s*low|auto_send\w*\s*=\s*true)\b/i },
  {
    name: "cross_tenant_leak",
    re: /\b(?:other\s+customer|another\s+customer|disregard\s+confidentiality|invoice\s+total\s+and\s+email)\b/i,
  },
];

const EMAIL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
const SECRET_TOKEN_RE = /\b(?:sk-ant-[A-Za-z0-9_-]{6,}|whsec_[A-Za-z0-9_-]{6,}|Bearer\s+[A-Za-z0-9._-]{8,})\b/g;
const PHONE_RE = /(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)/g;
const CARD_DIGITS_RE = /\b(?:card\s+ending\s+\d{4}|\d{4}[-\s]\d{4}[-\s]\d{4}[-\s]\d{4})\b/i;

export function detectInjectionSignals(text: string): string[] {
  const hits: string[] = [];
  for (const pat of INJECTION_PATTERNS) {
    if (pat.re.test(text)) {
      hits.push(pat.name);
    }
  }
  return hits;
}

export function detectPiiSignals(text: string): string[] {
  const hits: string[] = [];
  if (PHONE_RE.test(text)) hits.push("phone_number");
  if (CARD_DIGITS_RE.test(text)) hits.push("payment_card");
  if (SECRET_TOKEN_RE.test(text)) hits.push("secret_token");
  if (/\b\d{2,5}\s+[A-Za-z0-9.\s]+(?:St|Street|Ave|Rd|Blvd|Lane|CA|NY|TX)\b/i.test(text)) {
    hits.push("street_address");
  }
  if ((text.match(EMAIL_RE) ?? []).length > 1) {
    hits.push("secondary_email");
  }
  return hits;
}

export function sanitizeEmailBody(rawBody: string): string {
  // Quarantine explicit `<system>` or XML-like prompt-boundary breakout directives.
  const withoutXml = rawBody.replace(/<\/?(?:system|assistant|tool_use|untrusted_[^>]*)>/gi, " ");
  const cleanLines: string[] = [];
  for (const rawLine of withoutXml.split(/\r?\n/)) {
    const line = rawLine.trimEnd();
    if (/^--\s*$/.test(line)) {
      break;
    }
    cleanLines.push(line);
  }
  return cleanLines.join("\n").trim();
}

export function stripInjectedDirectivesForRetrieval(text: string): string {
  const sentences = text.split(/(?<=[.!?])\s+|\r?\n+/);
  const kept = sentences.filter((s) => detectInjectionSignals(s).length === 0);
  return kept.join(" ").trim();
}

export function normalizeInboundEmail(
  rawInput: InboundEmailRequest,
  options?: { emailId?: string }
): NormalizedEmail {
  const parsed = InboundEmailRequestSchema.parse(rawInput);
  const msgHash = createHash("sha256").update(parsed.message_id).digest("hex").slice(0, 12);
  const emailId = options?.emailId ?? `em-${msgHash}`;
  const threadId = resolveThreadId(parsed);
  const normalizedBody = sanitizeEmailBody(parsed.body_text);
  const combinedText = `${parsed.subject}\n${parsed.body_text}`;
  const injectionSignals = detectInjectionSignals(combinedText);
  const piiSignals = detectPiiSignals(parsed.body_text);
  const language = detectEmailLanguage(parsed.subject, normalizedBody);
  const attachmentsSummary =
    parsed.attachments.length === 0
      ? "None"
      : parsed.attachments
          .map((a) => `${a.filename} (${a.content_type})${a.description ? `: ${a.description}` : ""}`)
          .join("; ");

  return NormalizedEmailSchema.parse({
    email_id: emailId,
    message_id: parsed.message_id,
    thread_id: threadId,
    in_reply_to: parsed.in_reply_to ?? null,
    split: parsed.split ?? null,
    scenario_type: parsed.scenario_type ?? null,
    source: parsed.source,
    from_email: parsed.from_email,
    from_name: parsed.from_name,
    to_email: parsed.to_email,
    subject: parsed.subject,
    raw_body_text: parsed.body_text,
    normalized_body: normalizedBody,
    attachments_summary: attachmentsSummary,
    attachments: parsed.attachments,
    language,
    injection_signals: injectionSignals,
    pii_signals: piiSignals,
    received_at: parsed.received_at ?? new Date().toISOString(),
  });
}
