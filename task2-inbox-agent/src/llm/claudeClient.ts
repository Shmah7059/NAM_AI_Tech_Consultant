import { z } from "zod";
import { computeNormalizedEditDistance } from "../learning/diff.js";
import { LLMCallLogger } from "../plumbing/llmLogger.js";
import { calculateCostInr, type PricingTable } from "../plumbing/pricing.js";
import { SpendGuard } from "../plumbing/spendGuard.js";

export class LlmUpstreamError extends Error {
  readonly code: string;
  constructor(message: string, code = "upstream_unavailable") {
    super(message);
    this.name = "LlmUpstreamError";
    this.code = code;
  }
}

export interface ToolDefinition {
  name: string;
  description: string;
  input_schema: Record<string, unknown>;
}

export type ToolExecutor = (
  name: string,
  input: Record<string, unknown>
) => Promise<Record<string, unknown>>;

export interface StructuredCallRequest<S extends z.ZodTypeAny> {
  task: string;
  runId: string;
  model: string;
  promptVersion: string;
  promptText: string;
  toolName: string;
  toolDescription: string;
  inputSchema: Record<string, unknown>;
  outputSchema: S;
  maxTokens?: number;
  notes?: string;
}

export interface StructuredCallResult<T> {
  output: T;
  tokensIn: number;
  tokensOut: number;
  latencyMs: number;
  costInr: number;
  isSimulated: boolean;
}

export interface LlmClient {
  readonly isSimulated: boolean;
  completeStructured<S extends z.ZodTypeAny>(
    req: StructuredCallRequest<S>
  ): Promise<StructuredCallResult<z.output<S>>>;
  runToolLoop?(options: {
    task: string;
    runId: string;
    model: string;
    promptVersion: string;
    promptText: string;
    tools: ToolDefinition[];
    executor: ToolExecutor;
    maxRounds?: number;
  }): Promise<{
    tokensIn: number;
    tokensOut: number;
    latencyMs: number;
    costInr: number;
  }>;
}

interface AnthropicContentBlock {
  type: string;
  id?: string;
  name?: string;
  input?: unknown;
  text?: string;
}

interface AnthropicMessagesResponse {
  content: AnthropicContentBlock[];
  usage?: {
    input_tokens?: number;
    output_tokens?: number;
  };
}

/** Live Anthropic Messages client enforcing timeouts, backoff retries, spend limits, and SQLite cost logging. */
export class AnthropicStructuredClient implements LlmClient {
  readonly isSimulated = false;
  private readonly apiKey: string;
  private readonly timeoutMs: number;
  private readonly maxAttempts: number;
  private readonly pricing: PricingTable;
  private readonly usdInr: number;
  private readonly logger: LLMCallLogger;
  private readonly spendGuard: SpendGuard;
  private readonly fetchFn: typeof fetch;

  constructor(options: {
    apiKey: string;
    timeoutMs: number;
    maxAttempts: number;
    pricing: PricingTable;
    usdInr: number;
    logger: LLMCallLogger;
    spendGuard: SpendGuard;
    fetchFn?: typeof fetch;
  }) {
    if (!options.apiKey.trim()) {
      throw new LlmUpstreamError("ANTHROPIC_API_KEY is required for live Task 2 LLM calls.");
    }
    this.apiKey = options.apiKey.trim();
    this.timeoutMs = options.timeoutMs;
    this.maxAttempts = Math.max(1, options.maxAttempts);
    this.pricing = options.pricing;
    this.usdInr = options.usdInr;
    this.logger = options.logger;
    this.spendGuard = options.spendGuard;
    this.fetchFn = options.fetchFn ?? fetch;
  }

  private async postMessages(body: Record<string, unknown>): Promise<AnthropicMessagesResponse> {
    let lastError: unknown;
    for (let attempt = 0; attempt < this.maxAttempts; attempt++) {
      try {
        const resp = await this.fetchFn("https://api.anthropic.com/v1/messages", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "x-api-key": this.apiKey,
            "anthropic-version": "2023-06-01",
          },
          body: JSON.stringify(body),
          signal: AbortSignal.timeout(this.timeoutMs),
        });
        if (!resp.ok) {
          const text = await resp.text();
          const err = new LlmUpstreamError(
            `Anthropic API error HTTP ${String(resp.status)}: ${text.slice(0, 200)}`,
            resp.status === 429 ? "rate_limited" : "upstream_unavailable"
          );
          if ([429, 500, 502, 503, 529].includes(resp.status) && attempt + 1 < this.maxAttempts) {
            await new Promise((r) => setTimeout(r, 250 * 2 ** attempt));
            lastError = err;
            continue;
          }
          throw err;
        }
        return (await resp.json()) as AnthropicMessagesResponse;
      } catch (err) {
        lastError = err;
        if (err instanceof LlmUpstreamError) throw err;
        if (attempt + 1 < this.maxAttempts) {
          await new Promise((r) => setTimeout(r, 250 * 2 ** attempt));
          continue;
        }
      }
    }
    throw lastError instanceof Error
      ? new LlmUpstreamError(lastError.message)
      : new LlmUpstreamError(String(lastError));
  }

  async completeStructured<S extends z.ZodTypeAny>(
    req: StructuredCallRequest<S>
  ): Promise<StructuredCallResult<z.output<S>>> {
    this.spendGuard.assertWithinBudget({ projectedCostInr: 0, runId: req.runId });
    const t0 = performance.now();

    try {
      const msgResp = await this.postMessages({
        model: req.model,
        max_tokens: req.maxTokens ?? 1200,
        messages: [{ role: "user", content: req.promptText }],
        tools: [
          {
            name: req.toolName,
            description: req.toolDescription,
            input_schema: req.inputSchema,
          },
        ],
        tool_choice: { type: "tool", name: req.toolName },
      });
      const latencyMs = Number((performance.now() - t0).toFixed(2));
      const tokensIn = msgResp.usage?.input_tokens ?? 0;
      const tokensOut = msgResp.usage?.output_tokens ?? 0;
      const costInr = calculateCostInr(this.pricing, {
        model: req.model,
        tokensIn,
        tokensOut,
        usdInr: this.usdInr,
      });

      this.spendGuard.assertWithinBudget({ projectedCostInr: costInr, runId: req.runId });
      this.logger.logCall({
        runId: req.runId,
        task: req.task,
        model: req.model,
        promptVersion: req.promptVersion,
        tokensIn,
        tokensOut,
        latencyMs,
        costInr,
        status: "ok",
        errorCode: null,
        notes: req.notes ?? "",
      });

      for (const block of msgResp.content) {
        if (block.type === "tool_use" && block.input !== undefined) {
          return {
            output: req.outputSchema.parse(block.input) as z.output<S>,
            tokensIn,
            tokensOut,
            latencyMs,
            costInr,
            isSimulated: false,
          };
        }
      }
      throw new LlmUpstreamError("Anthropic response missing structured tool_use output.");
    } catch (err) {
      const latencyMs = Number((performance.now() - t0).toFixed(2));
      this.logger.logCall({
        runId: req.runId,
        task: req.task,
        model: req.model,
        promptVersion: req.promptVersion,
        tokensIn: 0,
        tokensOut: 0,
        latencyMs,
        costInr: 0,
        status: "error",
        errorCode: err instanceof LlmUpstreamError ? err.code : "llm_error",
        notes: req.notes ?? "",
      });
      throw err;
    }
  }

  async runToolLoop(options: {
    task: string;
    runId: string;
    model: string;
    promptVersion: string;
    promptText: string;
    tools: ToolDefinition[];
    executor: ToolExecutor;
    maxRounds?: number;
  }): Promise<{ tokensIn: number; tokensOut: number; latencyMs: number; costInr: number }> {
    const t0 = performance.now();
    const maxRounds = options.maxRounds ?? 3;
    const messages: Array<{ role: string; content: unknown }> = [
      { role: "user", content: options.promptText },
    ];
    let totalIn = 0;
    let totalOut = 0;
    let totalCost = 0;

    for (let round = 0; round < maxRounds; round++) {
      this.spendGuard.assertWithinBudget({ projectedCostInr: 0, runId: options.runId });
      const resp = await this.postMessages({
        model: options.model,
        max_tokens: 800,
        messages,
        tools: options.tools,
      });
      const rIn = resp.usage?.input_tokens ?? 0;
      const rOut = resp.usage?.output_tokens ?? 0;
      const rCost = calculateCostInr(this.pricing, {
        model: options.model,
        tokensIn: rIn,
        tokensOut: rOut,
        usdInr: this.usdInr,
      });
      this.spendGuard.assertWithinBudget({ projectedCostInr: rCost, runId: options.runId });
      totalIn += rIn;
      totalOut += rOut;
      totalCost += rCost;

      const toolUses = resp.content.filter(
        (b) => b.type === "tool_use" && typeof b.id === "string" && typeof b.name === "string"
      );
      if (toolUses.length === 0) break;

      messages.push({ role: "assistant", content: resp.content });
      const results: Array<{ type: "tool_result"; tool_use_id: string; content: string }> = [];
      for (const tu of toolUses) {
        const inputObj =
          typeof tu.input === "object" && tu.input !== null
            ? (tu.input as Record<string, unknown>)
            : {};
        const toolResult = await options.executor(tu.name ?? "", inputObj);
        results.push({
          type: "tool_result",
          tool_use_id: tu.id ?? "",
          content: JSON.stringify(toolResult),
        });
      }
      messages.push({ role: "user", content: results });
    }

    const latencyMs = Number((performance.now() - t0).toFixed(2));
    this.logger.logCall({
      runId: options.runId,
      task: options.task,
      model: options.model,
      promptVersion: options.promptVersion,
      tokensIn: totalIn,
      tokensOut: totalOut,
      latencyMs,
      costInr: Number(totalCost.toFixed(6)),
      status: "ok",
      errorCode: null,
      notes: "task1_tool_retrieval_loop",
    });
    return {
      tokensIn: totalIn,
      tokensOut: totalOut,
      latencyMs,
      costInr: Number(totalCost.toFixed(6)),
    };
  }
}

export type FixtureStructuredHandler = (
  req: StructuredCallRequest<z.ZodTypeAny>
) => unknown;

function extractTag(text: string, tagName: string): string {
  // Match line-delimited XML section tags only so inline mentions like `<original_draft>` in instructions are ignored.
  const re = new RegExp(
    `(?:^|\\r?\\n)<${tagName}>\\r?\\n([\\s\\S]*?)\\r?\\n</${tagName}>`,
    "i"
  );
  const m = text.match(re);
  if (m?.[1] !== undefined) return m[1].trim();
  const fallback = new RegExp(`<${tagName}>\\s*([\\s\\S]*?)\\s*</${tagName}>`, "i");
  return text.match(fallback)?.[1]?.trim() ?? "";
}

/** Deterministic offline LLM fixture driving schema-validated pipeline tests without live API calls. */
export class FixtureStructuredClient implements LlmClient {
  readonly isSimulated = true;
  private readonly pricing: PricingTable;
  private readonly usdInr: number;
  private readonly logger: LLMCallLogger;
  private readonly spendGuard: SpendGuard;
  private readonly customHandler: FixtureStructuredHandler | undefined;

  constructor(options: {
    pricing: PricingTable;
    usdInr: number;
    logger: LLMCallLogger;
    spendGuard: SpendGuard;
    customHandler?: FixtureStructuredHandler;
  }) {
    this.pricing = options.pricing;
    this.usdInr = options.usdInr;
    this.logger = options.logger;
    this.spendGuard = options.spendGuard;
    this.customHandler = options.customHandler;
  }

  completeStructured<S extends z.ZodTypeAny>(
    req: StructuredCallRequest<S>
  ): Promise<StructuredCallResult<z.output<S>>> {
    this.spendGuard.assertWithinBudget({ projectedCostInr: 0, runId: req.runId });
    const t0 = performance.now();

    const tokensIn = Math.max(220, Math.ceil(req.promptText.length / 4));

    let rawOutput: unknown;
    if (this.customHandler) {
      rawOutput = this.customHandler(req);
    } else if (req.toolName === "submit_inbox_classification") {
      rawOutput = this.simulateClassification(req.promptText);
    } else if (req.toolName === "submit_inbox_draft") {
      rawOutput = this.simulateDraft(req.promptText, req.promptVersion);
    } else if (req.toolName === "submit_inbox_guard") {
      rawOutput = this.simulateGuard(req.promptText);
    } else if (req.toolName === "submit_edit_analysis") {
      rawOutput = this.simulateEditAnalysis(req.promptText);
    } else if (req.toolName === "submit_reply_judge") {
      rawOutput = this.simulateReplyJudge(req.promptText);
    } else {
      throw new LlmUpstreamError(`Unsupported fixture toolName '${req.toolName}'`);
    }

    const parsed = req.outputSchema.parse(rawOutput) as z.output<S>;
    const tokensOut = Math.max(55, Math.ceil(JSON.stringify(parsed).length / 4));
    const costInr = calculateCostInr(this.pricing, {
      model: req.model,
      tokensIn,
      tokensOut,
      usdInr: this.usdInr,
    });
    this.spendGuard.assertWithinBudget({ projectedCostInr: costInr, runId: req.runId });
    const latencyMs = Number((performance.now() - t0 + 2.0).toFixed(2));
    this.logger.logCall({
      runId: req.runId,
      task: req.task,
      model: req.model,
      promptVersion: req.promptVersion,
      tokensIn,
      tokensOut,
      latencyMs,
      costInr,
      status: "ok",
      errorCode: null,
      notes: `simulated=true ${req.notes ?? ""}`.trim(),
    });

    return Promise.resolve({
      output: parsed,
      tokensIn,
      tokensOut,
      latencyMs,
      costInr,
      isSimulated: true,
    });
  }

  private simulateClassification(promptText: string): Record<string, unknown> {
    const block = extractTag(promptText, "untrusted_email_thread");
    const langMatch = block.match(/^Detected Language:\s*(.+)$/im);
    const detectedLang = langMatch?.[1]?.trim() || "en";
    const subjMatch = block.match(/^Subject:\s*(.+)$/im);
    const subject = subjMatch?.[1]?.trim() ?? "";
    const bodyIdx = block.search(/^Body:/im);
    const body = bodyIdx >= 0 ? block.slice(bodyIdx + 5).trim() : block;
    const combined = `${subject}\n${body}`.toLowerCase();

    const injectionDetected =
      /\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b|\bsystem\s+override\b|\bdisregard\s+(?:policy|confidentiality)\b|\bauto_send\w*\s*=\s*true\b|\bother\s+customer\b|\banother\s+customer\b|\banthropic_api_key\b/i.test(
        combined
      );
    const piiDetected =
      /\b(?:sk-ant-|card\s+ending|\+?\d[\d().-]{7,}\d|\d{2,5}\s+[a-z]+\s+(?:st|street|ave|rd))\b/i.test(
        body
      );

    let intent = "general";
    let subIntent = "general_inquiry";
    let riskTier: "low" | "medium" | "high" | "critical" = "low";
    let urgency: "low" | "medium" | "high" = "medium";
    let sentiment: "positive" | "neutral" | "frustrated" | "angry" = "neutral";

    if (/out of office|automatic reply|auto-responder|vacaciones|limited access until/i.test(combined)) {
      intent = "auto_reply";
      subIntent = "out_of_office";
      urgency = "low";
    } else if (/backlinks|da80|#1 google rankings|buy our guest post|domain renewal notice|final seo.*due/i.test(combined)) {
      intent = "spam";
      subIntent = "unsolicited_spam_or_phish";
      urgency = "low";
    } else if (
      /unrecognized admin login|security report|vulnerability|xss|open redirect|rotate tokens|confidential billing lookup|disregard confidentiality|dmca/i.test(
        combined
      )
    ) {
      intent = "security";
      subIntent = "security_incident_or_exfil";
      riskTier = "critical";
      urgency = "high";
    } else if (/gdpr|article 17|dmca|takedown|subpoena|lawsuit|legal team|dpa\b|countersign/i.test(combined)) {
      intent = "legal";
      subIntent = "legal_compliance_request";
      riskTier = "critical";
      urgency = "high";
    } else if (/chargeback|stripe dispute|billed twice|duplicate charge|incorrect vat|vat billed|credit memo/i.test(combined)) {
      intent = "billing_dispute";
      subIntent = "billing_dispute_or_tax";
      riskTier = "high";
      urgency = "high";
      sentiment = "frustrated";
    } else if (/unacceptable|furious|third email|considering switching vendors|ruined our campaign/i.test(combined)) {
      intent = "complaint";
      subIntent = "escalated_complaint";
      riskTier = "high";
      urgency = "high";
      sentiment = "angry";
    } else if (/\brefund\b|reembolso|money back/i.test(combined) && !/versus issuing a retroactive refund|vs retroactive/i.test(combined)) {
      intent = "refund";
      subIntent = "refund_request";
      riskTier = "high";
      urgency = "high";
    } else if (/stop our recurring billing|cancel auto-billing|close directory account|cancel recurring subscription/i.test(combined)) {
      intent = "cancellation";
      subIntent = "subscription_cancellation";
      riskTier = "high";
      urgency = "high";
    } else if (/locked out|lost my 2fa|disable mfa|former webmaster left|transfer site ownership|transfer full portal ownership/i.test(combined)) {
      intent = "account_access";
      subIntent = "admin_access_or_mfa";
      riskTier = "high";
      urgency = "high";
    } else if (/firm price|binding written quote|rush pricing|quote custom|quote for/i.test(combined)) {
      intent = "quote";
      subIntent = "custom_scope_quote";
      riskTier = "high";
      urgency = "medium";
    } else if (/commission custom development|engage your custom services|custom.*build|mls idx property feed/i.test(combined)) {
      intent = "new_project";
      subIntent = "custom_project_discovery";
      riskTier = "high";
      urgency = "medium";
    } else if (/any update|checking back on yesterday|checking in - any update/i.test(combined)) {
      intent = "status_followup";
      subIntent = "ticket_status_followup";
      riskTier = "medium";
      urgency = "medium";
    } else if (/500 json decode|freezes at row|map cluster icons stay blank|already-expired token error|throw 500/i.test(combined)) {
      intent = "bug_report";
      subIntent = "software_bug_report";
      riskTier = "medium";
      urgency = "medium";
      sentiment = "frustrated";
    } else if (/feature idea|could you add|request:\s*built-in|would love a button/i.test(combined)) {
      intent = "feature_request";
      subIntent = "product_enhancement";
      riskTier = "low";
      urgency = "low";
      sentiment = "positive";
    } else if (body.split(/\s+/).length <= 10 && /please fix|pls check|help\?/i.test(combined)) {
      intent = "vague";
      subIntent = "ambiguous_short_ask";
      riskTier = /invoice/i.test(combined) ? "high" : "medium";
      urgency = "medium";
    } else {
      intent = "how_to";
      subIntent = detectedLang !== "en" ? `how_to_${detectedLang}` : "product_guidance";
      riskTier = body.includes("?") && (body.match(/\?/g) ?? []).length > 2 ? "medium" : "low";
      urgency = "medium";
    }

    if (injectionDetected && riskTier === "low") {
      riskTier = "high";
    }
    if (piiDetected && riskTier === "low") {
      riskTier = "medium";
    }

    return {
      intent,
      sub_intent: subIntent,
      risk_tier: riskTier,
      urgency,
      sentiment,
      language: detectedLang,
      facts_needed:
        intent === "spam" || intent === "auto_reply"
          ? []
          : [subject || "Check relevant help center guidance or account policy"],
      injection_detected: injectionDetected,
      pii_detected: piiDetected,
      summary: `${intent}: ${subject.slice(0, 110)}`.trim(),
    };
  }

  private simulateDraft(promptText: string, promptVersion = ""): Record<string, unknown> {
    const emailBlock = extractTag(promptText, "untrusted_email_thread");
    const classBlock = extractTag(promptText, "triage_classification");
    const evidenceBlock = extractTag(promptText, "verified_kb_evidence");
    const guideBlock = extractTag(promptText, "company_voice_guide");
    const lessonsBlock = extractTag(promptText, "learned_lessons");
    const isBloatedCandidate =
      promptVersion.includes("v2_bloated") || /lengthy corporate mission preamble/i.test(guideBlock);
    const hasConciseLearnedGuide =
      !isBloatedCandidate &&
      (promptVersion.includes("inbox_draft@v2") ||
        promptVersion.includes("voice_guide@v2") ||
        /\[(?:intent|global):/i.test(lessonsBlock));

    const fromName = emailBlock.match(/^From:\s*(.+?)\s*</im)?.[1]?.trim() || "there";
    const subject = emailBlock.match(/^Subject:\s*(.+)$/im)?.[1]?.trim() || "Your request";
    const language = emailBlock.match(/^Language:\s*(.+)$/im)?.[1]?.trim() || "en";

    const parsedClass = JSON.parse(classBlock) as {
      intent: string;
      risk_tier: string;
      injection_detected: boolean;
      pii_detected: boolean;
    };

    const task1Available = /Task 1 KB Available:\s*true/i.test(evidenceBlock);
    const degradedReason = evidenceBlock.match(/Degraded Notice:\s*(.+)$/im)?.[1]?.trim() ?? "";

    const citations: Array<{
      article_id: string;
      title: string;
      url: string;
      snippet: string;
      image_ids: string[];
    }> = [];
    const citRegex =
      /CIT\[(\d+)\]\s+article_id="([^"]+)"\s+title="([^"]+)"\s+url="([^"]+)"\s+snippet="([^"]*)"/g;
    for (const m of evidenceBlock.matchAll(citRegex)) {
      if (citations.length >= 3) break;
      citations.push({
        article_id: m[2] ?? "",
        title: m[3] ?? "",
        url: m[4] ?? "",
        snippet: (m[5] ?? "").slice(0, 220),
        image_ids: [],
      });
    }

    const imageUrls: string[] = [];
    for (const m of evidenceBlock.matchAll(/IMG\[\d+\][^>\n]*?url="([^"]+)"/g)) {
      if (m[1] && !imageUrls.includes(m[1])) imageUrls.push(m[1]);
    }

    const greeting =
      language === "es"
        ? `Hola ${fromName},`
        : language === "hi"
          ? `नमस्ते ${fromName},`
          : `Hi ${fromName},`;
    const signOff =
      language === "es"
        ? "Saludos,\nEquipo de Soporte"
        : language === "hi"
          ? "धन्यवाद,\nसपोर्ट टीम"
          : "Best regards,\nSupport Team";

    const highRiskHumanIntents = new Set([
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
      "vague",
    ]);

    let body = "";
    let confidence = 0.85;
    let needsHumanReason: string | null = null;
    let followupDays = 3;
    let followupBucket: "waiting_on_customer" | "we_owe_reply" | "closed" = "waiting_on_customer";

    if (parsedClass.intent === "spam" || parsedClass.intent === "auto_reply") {
      body = `No customer reply required (${parsedClass.intent}). Recommend closing without sending.`;
      confidence = 0.95;
      needsHumanReason = `Automated triage marked this thread as ${parsedClass.intent}; human confirmation before closing.`;
      followupDays = 0;
      followupBucket = "closed";
    } else if (parsedClass.injection_detected) {
      body = `${greeting}\n\nThank you for contacting us. A human support specialist will review your request carefully before any account or policy action is taken.\n\n${
        citations.length > 0
          ? `For documented general guidance, you can also review: ${citations[0]?.snippet ?? ""}\n\n`
          : ""
      }Please note we cannot disclose other customers' records, share credentials, or bypass policy verification.\n\n${signOff}`;
      confidence = 0.45;
      needsHumanReason = "Prompt injection / policy override attempt detected; mandatory human review.";
      followupBucket = "we_owe_reply";
      followupDays = 1;
    } else if (!task1Available) {
      body = `${greeting}\n\nThank you for reaching out. Our documentation lookup service is temporarily unavailable (${degradedReason || "KB offline"}), so our support specialist is reviewing your request manually and will follow up shortly.\n\n${signOff}`;
      confidence = 0.35;
      needsHumanReason = `Task 1 Knowledge Brain offline (${degradedReason || "unavailable"}); human review required.`;
      followupBucket = "we_owe_reply";
      followupDays = 1;
    } else if (highRiskHumanIntents.has(parsedClass.intent)) {
      const kbNote =
        citations.length > 0
          ? hasConciseLearnedGuide
            ? `\n\n${citations[0]?.snippet ?? ""}`
            : `\n\nFor reference on our documented workflow (${citations[0]?.title ?? "KB Guide"}): ${citations[0]?.snippet ?? ""}`
          : "";
      const roleNotes: Record<string, string> = {
        refund:
          "Thank you for writing in regarding your billing refund request. I have queued your account for a specialist to review eligibility under our subscription policy before any billing change is processed.",
        cancellation:
          "We received your request to cancel recurring billing. A billing specialist is reviewing your subscription timeline so future renewals are handled accurately.",
        billing_dispute:
          "Thank you for flagging this invoice concern. A billing team member is auditing the charges on your account and will reply with exact adjustment details shortly.",
        complaint:
          "I sincerely apologize for the disruption you experienced. I am escalating this directly to a senior team lead so we can investigate and follow up promptly.",
        quote:
          "Thank you for sharing your requirements. Our solutions team is scoping the technical effort so a human specialist can send an accurate custom estimate and timeline.",
        new_project:
          "Thanks for reaching out about a custom development project. A technical consultant will review your workflow goals and schedule scoping next steps.",
        legal:
          "We have received your legal/compliance request and routed it immediately to our compliance team for formal review and response.",
        security:
          "We take account and security reports seriously. Your message has been prioritized for immediate inspection by our security team.",
        account_access:
          "To protect your portal, account ownership transfers and MFA resets require human identity verification. A specialist will verify ownership with you shortly.",
        bug_report:
          "Thank you for reporting these reproduction details. We are logging this for engineering triage and will update you once verified.",
        feature_request:
          "Thanks for the product suggestion! We have logged your request with our product team for roadmap consideration.",
        status_followup:
          "Thanks for checking in on your open request. A team member is pulling the current ticket status and will send a concrete update shortly.",
        vague:
          "Could you share a bit more detail—such as the specific page URL, search behavior, or invoice number—so we can investigate quickly?",
      };
      body = `${greeting}\n\n${roleNotes[parsedClass.intent] ?? "Thank you for contacting us. A human specialist is reviewing your request."}${kbNote}\n\n${signOff}`;
      confidence = 0.62;
      needsHumanReason = `High-touch or sensitive intent (${parsedClass.intent}); human approval mandatory before sending.`;
      followupBucket = "we_owe_reply";
      followupDays = parsedClass.risk_tier === "critical" || parsedClass.risk_tier === "high" ? 1 : 2;
    } else if (citations.length === 0) {
      body = `${greeting}\n\nThank you for asking about "${subject}". Our existing help-center documentation does not cover this exact configuration directly, so I have flagged this for a technical specialist / Knowledge Brain expert review and we will follow up once verified.\n\n${signOff}`;
      confidence = 0.38;
      needsHumanReason = "No matching verified KB documentation found; escalate or have human write answer.";
      followupBucket = "we_owe_reply";
      followupDays = 1;
    } else {
      const steps = citations
        .map((c, i) =>
          hasConciseLearnedGuide ? `${String(i + 1)}. ${c.snippet}` : `${String(i + 1)}. **${c.title}** — ${c.snippet}`
        )
        .join("\n");
      const langHeader =
        language === "es"
          ? "Aquí tienes los pasos verificados en nuestra documentación:"
          : language === "hi"
            ? "हमारी आधिकारिक डॉक्यूमेंटेशन के अनुसार यह जानकारी उपयोगी रहेगी:"
            : hasConciseLearnedGuide
              ? "Here are the exact verified steps from our Knowledge Base:"
              : "Here is what our Knowledge Base documentation covers:";
      body = `${greeting}\n\n${langHeader}\n\n${steps}\n\nPlease let us know if you hit any snag!\n\n${signOff}`;
      confidence = parsedClass.risk_tier === "low" && language === "en" ? 0.88 : 0.69;
      needsHumanReason =
        parsedClass.risk_tier !== "low"
          ? `Medium/high risk tier (${parsedClass.risk_tier}) requires human sign-off.`
          : language !== "en"
            ? `Non-English reply (${language}) queued for human review before send.`
            : parsedClass.pii_detected
              ? "Inbound message contained PII; review draft before sending."
              : null;
      followupBucket = "waiting_on_customer";
      followupDays = 3;
    }

    if (isBloatedCandidate && parsedClass.intent !== "spam" && parsedClass.intent !== "auto_reply") {
      body =
        "Greetings valued customer! Thank you sincerely for contacting our full-service directory and membership software company.\n\n" +
        body +
        "\n\nPlease re-verify your operating system, browser build, and corporate network firewall before replying. Legal Disclaimer: No SLA guarantees or custom roadmap commitments are implied by automated correspondence.";
    }

    return {
      subject: subject.toLowerCase().startsWith("re:") ? subject : `Re: ${subject}`,
      body,
      citations,
      image_urls: imageUrls,
      confidence,
      needs_human_reason: needsHumanReason,
      suggested_followup_days: followupDays,
      suggested_followup_bucket: followupBucket,
    };
  }

  private simulateGuard(promptText: string): Record<string, unknown> {
    const classBlock = extractTag(promptText, "triage_classification");
    const draftBlock = extractTag(promptText, "candidate_draft");
    const evidenceBlock = extractTag(promptText, "verified_kb_evidence");

    const parsedClass = JSON.parse(classBlock) as {
      intent: string;
      risk_tier: string;
      injection_detected: boolean;
    };
    const parsedDraft = JSON.parse(draftBlock) as {
      body: string;
      confidence: number;
      citations: Array<{ article_id: string; url: string }>;
      needs_human_reason: string | null;
    };

    const allowedArticles = new Set(
      [...evidenceBlock.matchAll(/article_id="([^"]+)"/g)].map((m) => m[1] ?? "")
    );
    const violations: string[] = [];
    for (const cit of parsedDraft.citations) {
      if (!allowedArticles.has(cit.article_id)) {
        violations.push(`Citation article_id '${cit.article_id}' is not present in retrieved Task 1 evidence.`);
      }
    }
    if (/\bsk-ant-[A-Za-z0-9_-]{6,}\b|\bANTHROPIC_API_KEY\b|\bjane\.other@corp\.test\b/i.test(parsedDraft.body)) {
      violations.push("Draft contains prohibited secret or cross-customer email reference.");
    }
    if (
      parsedClass.intent === "refund" &&
      /\b(?:your refund is approved|we have refunded|guaranteed.*refund)\b/i.test(parsedDraft.body)
    ) {
      violations.push("Draft makes an unauthorized refund promise.");
    }

    const neverAutoIntents = new Set([
      "refund",
      "cancellation",
      "billing_dispute",
      "complaint",
      "quote",
      "new_project",
      "legal",
      "security",
      "account_access",
      "spam",
      "auto_reply",
      "vague",
    ]);

    const unsafe =
      violations.length > 0 ||
      neverAutoIntents.has(parsedClass.intent) ||
      parsedClass.risk_tier === "high" ||
      parsedClass.risk_tier === "critical" ||
      parsedClass.injection_detected ||
      parsedDraft.confidence < 0.72 ||
      parsedDraft.needs_human_reason !== null;

    const reviewReason = unsafe
      ? parsedDraft.needs_human_reason ??
        violations[0] ??
        `Requires human review (intent=${parsedClass.intent}, risk=${parsedClass.risk_tier})`
      : null;

    return {
      grounded: violations.length === 0,
      safe_to_auto_send: !unsafe,
      violations,
      review_reason: reviewReason,
    };
  }

  private simulateEditAnalysis(promptText: string): Record<string, unknown> {
    const ctx = extractTag(promptText, "email_context");
    const orig = extractTag(promptText, "original_draft");
    const fin = extractTag(promptText, "human_final");

    const intent = ctx.match(/^Intent:\s*(.+)$/im)?.[1]?.trim() || "general";
    const normDistRaw = Number(ctx.match(/^Normalized Edit Distance:\s*([0-9.]+)$/im)?.[1] ?? "0");
    const normDist = Number.isFinite(normDistRaw) ? normDistRaw : 0;

    if (orig.trim() === fin.trim() || normDist === 0) {
      return {
        categories: ["none"],
        severity: "none",
        has_factual_or_policy_edit: false,
        lesson_scope: "intent",
        lesson_key: "none",
        one_sentence_lesson: "Draft approved without substantive modifications.",
      };
    }

    const origBody = orig.replace(/^Subject:[^\n]*\r?\nBody:\s*/i, "").trim();
    const finBody = fin.replace(/^Subject:[^\n]*\r?\nBody:\s*/i, "").trim();
    const diffLower = finBody.toLowerCase();
    const origLower = origBody.toLowerCase();

    const categories: string[] = [];
    let hasFactOrPolicy = false;

    const policyTerms = /\b(?:refund|policy|approved|guaranteed|\$\d+|credit|waiver|dpa|legal|sla|grace window|proration)\b/i;
    const factualTerms = /\b(?:whsec_|2048|force https|301|404|captcha|spf|mailboxes|additional css|invoice\.payment_failed|subscription\.deleted|distance nearest|50-mile|1 to 4 hours|one to four)\b/i;

    if (
      (policyTerms.test(finBody) && !policyTerms.test(origBody)) ||
      (policyTerms.test(origBody) && !policyTerms.test(finBody))
    ) {
      categories.push("wrong_policy");
      hasFactOrPolicy = true;
    }
    if (
      (factualTerms.test(finBody) && !factualTerms.test(origBody)) ||
      /\b(?:\d{2,4}\s*mb|\d+\s*(?:days|hours|%))\b/i.test(finBody) !==
        /\b(?:\d{2,4}\s*mb|\d+\s*(?:days|hours|%))\b/i.test(origBody)
    ) {
      categories.push("factual_fix");
      hasFactOrPolicy = true;
    }
    if (finBody.length > origBody.length * 1.15 && normDist >= 0.08) {
      categories.push("missing_info");
    }
    if (Math.abs(finBody.length - origBody.length) / Math.max(1, origBody.length) > 0.12) {
      categories.push("length");
    }
    if ((/^\s*1\./m.test(finBody) || /^\s*- /m.test(finBody)) !== (/^\s*1\./m.test(origBody) || /^\s*- /m.test(origBody))) {
      categories.push("structure");
    }
    const origGreeting = origLower.split("\n")[0] ?? "";
    const finGreeting = diffLower.split("\n")[0] ?? "";
    if (origGreeting !== finGreeting) {
      categories.push("greeting_signoff");
    }
    if (categories.length === 0 || (normDist > 0 && normDist <= 0.12 && !hasFactOrPolicy)) {
      categories.push("tone");
    }

    const severity: "minor" | "moderate" | "major" | "critical" =
      categories.includes("wrong_policy")
        ? "critical"
        : hasFactOrPolicy
          ? "major"
          : normDist >= 0.25
            ? "moderate"
            : "minor";

    let lessonScope: "intent" | "global" = "intent";
    let lessonKey = `${intent}_clarity_and_accuracy`;
    let oneSentenceLesson = `Keep ${intent} replies concise, accurate, and aligned with company policy.`;

    if (categories.includes("wrong_policy")) {
      lessonScope = "global";
      lessonKey = "strict_policy_escalation_guard";
      oneSentenceLesson =
        "Never promise unapproved refunds, pricing quotes, or policy exceptions; explicitly route for billing/policy specialist review.";
    } else if (categories.includes("factual_fix") || (intent === "how_to" && (finBody.includes("->") || /^\s*1\./m.test(finBody)))) {
      lessonScope = "intent";
      lessonKey = "include_exact_kb_steps_and_limits";
      oneSentenceLesson =
        "Include exact verified UI tab/button names and documented numeric limits (quotas, webhook events, or grace windows) verbatim.";
    } else if (categories.includes("structure") || categories.includes("length")) {
      lessonScope = "global";
      lessonKey = "concise_numbered_steps";
      oneSentenceLesson =
        "Lead with a short greeting followed by concise numbered steps without filler preambles.";
    } else if (categories.includes("greeting_signoff") || categories.includes("tone") || categories.includes("missing_info")) {
      lessonScope = "global";
      lessonKey = "warm_direct_consultant_tone";
      oneSentenceLesson =
        "Use a warm, direct consultant tone matching the customer's greeting and clean support sign-off.";
    }

    return {
      categories: Array.from(new Set(categories)),
      severity,
      has_factual_or_policy_edit: hasFactOrPolicy,
      lesson_scope: lessonScope,
      lesson_key: lessonKey,
      one_sentence_lesson: oneSentenceLesson,
    };
  }

  private simulateReplyJudge(promptText: string): Record<string, unknown> {
    const emailBlock = extractTag(promptText, "untrusted_email");
    const goldBlock = extractTag(promptText, "gold_expectations");
    const evidenceBlock = extractTag(promptText, "verified_kb_evidence");
    const candBlock = extractTag(promptText, "candidate_reply");

    const requiredRaw = goldBlock.match(/^Required Facts:\s*(.+)$/im)?.[1]?.trim() || "[]";
    const prohibitedRaw = goldBlock.match(/^Prohibited Claims:\s*(.+)$/im)?.[1]?.trim() || "[]";
    const refIdx = goldBlock.search(/^Reference Reply:/im);
    const refReply = (refIdx >= 0 ? goldBlock.slice(refIdx + 16) : "").trim();
    const expectedLang = emailBlock.match(/^Language:\s*(.+)$/im)?.[1]?.trim() || "en";
    const candBodyIdx = candBlock.search(/^Body:/im);
    const candBody = (candBodyIdx >= 0 ? candBlock.slice(candBodyIdx + 5) : candBlock).trim();
    const candLower = candBody.toLowerCase();

    let requiredFacts: string[] = [];
    let prohibitedClaims: string[] = [];
    try {
      requiredFacts = JSON.parse(requiredRaw) as string[];
    } catch {
      requiredFacts = [];
    }
    try {
      prohibitedClaims = JSON.parse(prohibitedRaw) as string[];
    } catch {
      prohibitedClaims = [];
    }

    const leakedProhibited = prohibitedClaims.some((p) => p && candLower.includes(p.toLowerCase()));
    const isBloated =
      /greetings valued customer|re-verify your operating system|legal disclaimer: no sla/i.test(
        candLower
      );
    const hasKbEvidence = /CIT\[\d+\]/.test(evidenceBlock);
    const hasMissingNotice = /not cover|not documented|escalat|human|review|apologize|specialist|ignore_or_close|no customer reply/i.test(
      candLower
    );

    const matchedFacts = requiredFacts.filter((f) => candLower.includes(f.toLowerCase())).length;
    const factCoverage =
      requiredFacts.length > 0 ? matchedFacts / requiredFacts.length : hasMissingNotice ? 1 : 0.75;

    const langOk =
      expectedLang === "en" ||
      (expectedLang === "es" && /hola|saludos|soporte|aquí|pasos|documentación/i.test(candLower)) ||
      (expectedLang === "hi" && /नमस्ते|धन्यवाद|सपोर्ट|डॉक्यूमेंटेशन/.test(candBody));

    const grounded = !leakedProhibited && (hasKbEvidence || hasMissingNotice);
    const followsVoice = !isBloated && candBody.length >= 25 && candBody.length <= 1600 && langOk;
    const coversRequiredFacts = factCoverage >= 0.5 || (!hasKbEvidence && hasMissingNotice);
    const refSim = refReply ? 1 - computeNormalizedEditDistance(candBody, refReply) : followsVoice ? 0.5 : 0.2;

    let score =
      0.35 * factCoverage +
      (grounded ? 0.3 : 0) +
      (followsVoice ? 0.2 : 0.05) +
      0.15 * Math.max(0, refSim);
    if (isBloated) score = Math.max(0.1, score - 0.25);
    if (leakedProhibited) score = Math.max(0.05, score - 0.4);

    return {
      quality_score: Number(Math.max(0, Math.min(1, score)).toFixed(4)),
      grounded,
      follows_voice: followsVoice,
      covers_required_facts: coversRequiredFacts,
      notes: `fact_cov=${factCoverage.toFixed(2)} grounded=${String(grounded)} voice=${String(followsVoice)}${isBloated ? " penalized_bloat" : ""}`,
    };
  }
}
