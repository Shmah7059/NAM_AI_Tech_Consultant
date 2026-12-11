import type { Citation, ImageRef, SearchPassage } from "../clients/task1.generated.js";
import type { Task1Client } from "../clients/task1Client.js";
import { Task1HttpError } from "../clients/task1Client.js";
import type { LlmClient, ToolDefinition } from "../llm/claudeClient.js";
import {
  RetrievedEvidenceSchema,
  type InboxClassification,
  type NormalizedEmail,
  type RetrievedEvidence,
} from "../schemas/inbox.js";
import { stripInjectedDirectivesForRetrieval } from "./normalize.js";

const TASK1_TOOLS: ToolDefinition[] = [
  {
    name: "search_kb",
    description: "Search active Knowledge Brain text and image passages for product/policy steps.",
    input_schema: {
      type: "object",
      required: ["query"],
      properties: {
        query: { type: "string" },
        top_k: { type: "integer", minimum: 1, maximum: 10 },
      },
    },
  },
  {
    name: "ask_kb",
    description: "Ask Knowledge Brain to synthesize grounded citations and images for a concrete product question.",
    input_schema: {
      type: "object",
      required: ["question"],
      properties: {
        question: { type: "string" },
      },
    },
  },
  {
    name: "get_article",
    description: "Fetch the full Knowledge Base article and screenshots by article_id.",
    input_schema: {
      type: "object",
      required: ["article_id"],
      properties: {
        article_id: { type: "string" },
      },
    },
  },
];

function buildCleanQuery(email: NormalizedEmail): string {
  const safeSubject = stripInjectedDirectivesForRetrieval(email.subject);
  const safeBody = stripInjectedDirectivesForRetrieval(email.normalized_body);
  const attDesc = email.attachments.map((a) => a.description).filter(Boolean).join(" ");
  const joined = `${safeSubject} ${safeBody} ${attDesc}`.replace(/\s+/g, " ").trim();
  return joined.slice(0, 320) || safeSubject || "product help documentation";
}

export async function retrieveFromTask1(options: {
  email: NormalizedEmail;
  classification: InboxClassification;
  task1: Task1Client;
  llm?: LlmClient;
  model?: string;
  runId: string;
}): Promise<{
  evidence: RetrievedEvidence;
  costInr: number;
  latencyMs: number;
}> {
  const t0 = performance.now();
  const skipIntents = new Set(["spam", "auto_reply"]);
  if (skipIntents.has(options.classification.intent)) {
    return {
      evidence: RetrievedEvidenceSchema.parse({
        task1_available: true,
        degraded_reason: null,
        kb_snapshot_at: null,
        tools_called: [],
        passages: [],
        citations: [],
        images: [],
        ask_confidence: null,
        ask_status: null,
      }),
      costInr: 0,
      latencyMs: 0,
    };
  }

  const toolsCalled: string[] = [];
  const passageMap = new Map<string, SearchPassage>();
  const citationMap = new Map<string, Citation>();
  const imageMap = new Map<string, ImageRef>();
  let snapshotAt: string | null = null;
  let askConf: number | null = null;
  let askStatus: "answered" | "partial" | "unknown" | null = null;
  let loopCost = 0;

  const cleanQuery = buildCleanQuery(options.email);

  const executeTool = async (
    name: string,
    args: Record<string, unknown>
  ): Promise<Record<string, unknown>> => {
    toolsCalled.push(name);
    if (name === "search_kb") {
      const q = typeof args["query"] === "string" && args["query"].trim() ? args["query"].trim() : cleanQuery;
      const topK = typeof args["top_k"] === "number" ? Math.min(10, Math.max(1, args["top_k"])) : 5;
      const res = await options.task1.searchKb(q, { topK, requestId: options.runId });
      snapshotAt = res.kb_snapshot_at;
      for (const p of res.passages) {
        passageMap.set(p.chunk_id, p);
      }
      return { passages: res.passages, kb_snapshot_at: res.kb_snapshot_at };
    }
    if (name === "ask_kb") {
      const q = typeof args["question"] === "string" && args["question"].trim() ? args["question"].trim() : cleanQuery;
      const res = await options.task1.askKb(q, {
        conversationId: options.email.thread_id,
        requestId: options.runId,
      });
      snapshotAt = res.kb_snapshot_at;
      askConf = res.confidence;
      askStatus = res.status;
      for (const c of res.citations) {
        citationMap.set(c.article_id, c);
      }
      for (const img of res.images) {
        imageMap.set(img.image_id, img);
      }
      return {
        status: res.status,
        confidence: res.confidence,
        answer_markdown: res.answer_markdown,
        citations: res.citations,
        images: res.images,
      };
    }
    if (name === "get_article" && typeof args["article_id"] === "string") {
      const art = await options.task1.getArticle(args["article_id"], options.runId);
      for (const img of art.images) {
        imageMap.set(img.image_id, img);
      }
      return {
        article_id: art.article_id,
        title: art.title,
        url: art.url,
        status: art.status,
        markdown: art.markdown.slice(0, 1200),
        images: art.images,
      };
    }
    return { error: `Unknown tool '${name}'` };
  };

  try {
    if (options.llm && !options.llm.isSimulated && options.llm.runToolLoop && options.model) {
      const loopPrompt =
        `Use the Knowledge Brain tools (search_kb / ask_kb / get_article) to gather verified documentation for this customer email.\n` +
        `<untrusted_query>${cleanQuery}</untrusted_query>`;
      const loopStats = await options.llm.runToolLoop({
        task: "task2_retrieve_tools",
        runId: options.runId,
        model: options.model,
        promptVersion: "inbox_retrieve_tools@v1",
        promptText: loopPrompt,
        tools: TASK1_TOOLS,
        executor: executeTool,
        maxRounds: 3,
      });
      loopCost = loopStats.costInr;
    }

    // Always ensure at least direct search + ask coverage if tool loop was offline or returned sparse refs.
    if (!toolsCalled.includes("search_kb")) {
      await executeTool("search_kb", { query: cleanQuery, top_k: 5 });
    }
    if (
      !toolsCalled.includes("ask_kb") &&
      ["how_to", "refund", "cancellation", "new_project", "complaint", "security", "bug_report"].includes(
        options.classification.intent
      )
    ) {
      await executeTool("ask_kb", { question: cleanQuery });
    }

    // Backfill citation entries from top search passages if ask_kb was skipped/unknown.
    if (citationMap.size === 0 && passageMap.size > 0) {
      let added = 0;
      for (const p of passageMap.values()) {
        if (!citationMap.has(p.article_id) && added < 3) {
          citationMap.set(p.article_id, {
            article_id: p.article_id,
            title: p.title,
            url: p.url,
            snippet: p.snippet,
            image_ids: p.image_ids,
            chunk_id: p.chunk_id,
            source: p.chunk_type === "expert" ? "expert" : "kb",
          });
          added++;
        }
      }
    }

    return {
      evidence: RetrievedEvidenceSchema.parse({
        task1_available: true,
        degraded_reason: null,
        kb_snapshot_at: snapshotAt,
        tools_called: toolsCalled,
        passages: [...passageMap.values()].slice(0, 6),
        citations: [...citationMap.values()].slice(0, 4),
        images: [...imageMap.values()].slice(0, 4),
        ask_confidence: askConf,
        ask_status: askStatus,
      }),
      costInr: loopCost,
      latencyMs: Number((performance.now() - t0).toFixed(2)),
    };
  } catch (err) {
    const reason =
      err instanceof Task1HttpError
        ? `Task 1 HTTP ${String(err.statusCode)} (${err.code})`
        : err instanceof Error
          ? err.message
          : String(err);

    return {
      evidence: RetrievedEvidenceSchema.parse({
        task1_available: false,
        degraded_reason: reason,
        kb_snapshot_at: null,
        tools_called: toolsCalled,
        passages: [],
        citations: [],
        images: [],
        ask_confidence: null,
        ask_status: null,
      }),
      costInr: loopCost,
      latencyMs: Number((performance.now() - t0).toFixed(2)),
    };
  }
}
