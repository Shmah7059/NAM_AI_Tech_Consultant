import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import {
  CorpusEmailSchema,
  type CorpusEmail,
  type EmailSplit,
  type InboundEmailRequest,
} from "../schemas/inbox.js";

export interface EmailSourceAdapter {
  readonly sourceName: string;
  loadMessages(options?: { splits?: EmailSplit[] }): CorpusEmail[];
}

/** Reads synthetic or recorded email threads strictly validated per JSONL line with Zod. */
export class JsonlEmailSourceAdapter implements EmailSourceAdapter {
  readonly sourceName = "jsonl";
  private readonly filePath: string;

  constructor(filePath: string) {
    this.filePath = filePath;
  }

  loadMessages(options?: { splits?: EmailSplit[] }): CorpusEmail[] {
    if (!existsSync(this.filePath)) {
      throw new Error(`Email corpus JSONL file not found: ${this.filePath}`);
    }
    const allowedSplits = options?.splits ? new Set(options.splits) : null;
    const lines = readFileSync(this.filePath, "utf-8").split(/\r?\n/);
    const out: CorpusEmail[] = [];
    for (let idx = 0; idx < lines.length; idx++) {
      const trimmed = lines[idx]?.trim() ?? "";
      if (!trimmed) continue;
      const parsed = CorpusEmailSchema.parse(JSON.parse(trimmed));
      if (!allowedSplits || allowedSplits.has(parsed.split)) {
        out.push(parsed);
      }
    }
    return out;
  }
}

export function detectEmailLanguage(subject: string, body: string): string {
  const combined = `${subject} ${body}`;
  if (/[\u0900-\u097F]/.test(combined)) {
    return "hi";
  }
  const spanishMatches = (
    combined.match(/\b(hola|c[oó]mo|d[oó]nde|puedo|para|dominio|redirecci[oó]n|certificado|gracias|equipo|buenos|d[ií]as|mi|suscripci[oó]n|reembolso)\b/gi) ??
    []
  ).length;
  if (/[¿¡áéíóúñ]/i.test(combined) && spanishMatches >= 2) {
    return "es";
  }
  if (spanishMatches >= 4) {
    return "es";
  }
  const frenchMatches = (
    combined.match(/\b(bonjour|merci|comment|mon\s+domaine|remboursement|s'il\s+vous\s+pla[iî]t)\b/gi) ??
    []
  ).length;
  if (frenchMatches >= 2) {
    return "fr";
  }
  const germanMatches = (
    combined.match(/\b(hallo|danke|wie\s+kann|bitte|rechnung|erstattung)\b/gi) ?? []
  ).length;
  if (germanMatches >= 2) {
    return "de";
  }
  return "en";
}

export function resolveThreadId(input: InboundEmailRequest): string {
  if (input.thread_id && input.thread_id.trim().length > 0) {
    return input.thread_id.trim();
  }
  if (input.in_reply_to && input.in_reply_to.trim().length > 0) {
    const hash = createHash("sha256").update(input.in_reply_to.trim()).digest("hex").slice(0, 12);
    return `thr-${hash}`;
  }
  const baseSubject = input.subject
    .replace(/^(?:(?:re|fw|fwd)\s*:\s*)+/gi, "")
    .trim()
    .toLowerCase();
  const key = `${input.from_email.toLowerCase()}|${baseSubject}`;
  const hash = createHash("sha256").update(key).digest("hex").slice(0, 12);
  return `thr-${hash}`;
}
