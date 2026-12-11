import { spawn } from "node:child_process";
import {
  type ArticleResponse,
  type AskResponse,
  type ExpertTaskResponse,
  type FreshnessResponse,
  type HealthResponse,
  type SearchResponse,
  Task1GeneratedClient,
  Task1HttpError,
} from "./task1.generated.js";

export { Task1HttpError };

export interface Task1Client {
  getHealth(requestId?: string): Promise<HealthResponse>;
  searchKb(
    query: string,
    options?: {
      topK?: number;
      filters?: { category?: string | null; folder?: string | null; type?: "text" | "image" | "expert" | null } | null;
      requestId?: string;
    }
  ): Promise<SearchResponse>;
  askKb(
    question: string,
    options?: { conversationId?: string | null; requestId?: string }
  ): Promise<AskResponse>;
  getArticle(articleId: string, requestId?: string): Promise<ArticleResponse>;
  getFreshness(requestId?: string): Promise<FreshnessResponse>;
  createExpertTask(payload: {
    question: string;
    conversationId?: string | null;
    source?: string;
    retrievedSnapshot?: SearchResponse["passages"];
    requestId?: string;
  }): Promise<ExpertTaskResponse>;
}

/** HTTP adapter backed strictly by OpenAPI-generated `Task1GeneratedClient`. */
export class Task1RestClient implements Task1Client {
  private readonly generated: Task1GeneratedClient;

  constructor(options: {
    baseUrl: string;
    apiKey: string;
    timeoutMs?: number;
    maxAttempts?: number;
    fetchFn?: typeof fetch;
  }) {
    this.generated = new Task1GeneratedClient(options);
  }

  async getHealth(requestId?: string): Promise<HealthResponse> {
    return this.generated.getHealth(requestId);
  }

  async searchKb(
    query: string,
    options?: {
      topK?: number;
      filters?: { category?: string | null; folder?: string | null; type?: "text" | "image" | "expert" | null } | null;
      requestId?: string;
    }
  ): Promise<SearchResponse> {
    return this.generated.searchKnowledgeBrain(
      {
        query,
        top_k: options?.topK ?? 5,
        filters: options?.filters ?? null,
      },
      options?.requestId
    );
  }

  async askKb(
    question: string,
    options?: { conversationId?: string | null; requestId?: string }
  ): Promise<AskResponse> {
    return this.generated.askKnowledgeBrain(
      {
        question,
        conversation_id: options?.conversationId ?? null,
      },
      options?.requestId
    );
  }

  async getArticle(articleId: string, requestId?: string): Promise<ArticleResponse> {
    return this.generated.getArticleById(articleId, requestId);
  }

  async getFreshness(requestId?: string): Promise<FreshnessResponse> {
    return this.generated.getFreshness(requestId);
  }

  async createExpertTask(payload: {
    question: string;
    conversationId?: string | null;
    source?: string;
    retrievedSnapshot?: SearchResponse["passages"];
    requestId?: string;
  }): Promise<ExpertTaskResponse> {
    return this.generated.createExpertTask(
      {
        question: payload.question,
        conversation_id: payload.conversationId ?? null,
        source: payload.source ?? "task2_inbox",
        retrieved_snapshot: payload.retrievedSnapshot ?? [],
      },
      payload.requestId
    );
  }
}

export interface McpBridgeConfig {
  command: string;
  args: string[];
  env?: Record<string, string>;
  timeoutMs?: number;
}

/**
 * Optional thin MCP stdio client with automatic REST fallback when MCP is unavailable.
 * Why: Supports either Task 1's thin MCP adapter (`kb-mcp`) or direct OpenAPI HTTP calls.
 */
export class Task1McpWithRestFallback implements Task1Client {
  private readonly rest: Task1RestClient;
  private readonly mcp: McpBridgeConfig | null;

  constructor(options: { rest: Task1RestClient; mcp?: McpBridgeConfig | null }) {
    this.rest = options.rest;
    this.mcp = options.mcp ?? null;
  }

  private async tryMcpTool(toolName: string, args: Record<string, unknown>): Promise<unknown> {
    if (!this.mcp) return null;
    const cfg = this.mcp;
    const timeoutMs = cfg.timeoutMs ?? 8000;
    return await new Promise<unknown>((resolve) => {
      const child = spawn(cfg.command, cfg.args, {
        env: { ...process.env, ...(cfg.env ?? {}) },
        stdio: ["pipe", "pipe", "pipe"],
      });
      const timer = setTimeout(() => {
        child.kill();
        resolve(null);
      }, timeoutMs);

      let stdout = "";
      child.stdout.on("data", (chunk: Buffer) => {
        stdout += chunk.toString("utf-8");
      });
      child.on("error", () => {
        clearTimeout(timer);
        resolve(null);
      });
      child.on("close", () => {
        clearTimeout(timer);
        const lines = stdout
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean);
        for (let i = lines.length - 1; i >= 0; i--) {
          try {
            const msg = JSON.parse(lines[i] ?? "{}") as {
              id?: number;
              result?: { content?: Array<{ type?: string; text?: string }> };
            };
            if (msg.id === 2 && msg.result?.content?.[0]?.text) {
              resolve(JSON.parse(msg.result.content[0].text));
              return;
            }
          } catch {
            // Continue inspecting JSON-RPC frames
          }
        }
        resolve(null);
      });

      const initReq = JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: {
          protocolVersion: "2024-11-05",
          capabilities: {},
          clientInfo: { name: "task2-inbox-agent", version: "0.1.0" },
        },
      });
      const initNotif = JSON.stringify({
        jsonrpc: "2.0",
        method: "notifications/initialized",
        params: {},
      });
      const callReq = JSON.stringify({
        jsonrpc: "2.0",
        id: 2,
        method: "tools/call",
        params: { name: toolName, arguments: args },
      });
      child.stdin.write(`${initReq}\n${initNotif}\n${callReq}\n`);
      child.stdin.end();
    });
  }

  async getHealth(requestId?: string): Promise<HealthResponse> {
    return this.rest.getHealth(requestId);
  }

  async searchKb(
    query: string,
    options?: {
      topK?: number;
      filters?: { category?: string | null; folder?: string | null; type?: "text" | "image" | "expert" | null } | null;
      requestId?: string;
    }
  ): Promise<SearchResponse> {
    if (this.mcp) {
      const mcpRaw = await this.tryMcpTool("search_kb", {
        query,
        top_k: options?.topK ?? 5,
      });
      if (mcpRaw && typeof mcpRaw === "object" && "passages" in mcpRaw) {
        return mcpRaw as SearchResponse;
      }
    }
    return this.rest.searchKb(query, options);
  }

  async askKb(
    question: string,
    options?: { conversationId?: string | null; requestId?: string }
  ): Promise<AskResponse> {
    if (this.mcp) {
      const mcpRaw = await this.tryMcpTool("ask_kb", {
        question,
        conversation_id: options?.conversationId ?? null,
      });
      if (mcpRaw && typeof mcpRaw === "object" && "answer_markdown" in mcpRaw) {
        return mcpRaw as AskResponse;
      }
    }
    return this.rest.askKb(question, options);
  }

  async getArticle(articleId: string, requestId?: string): Promise<ArticleResponse> {
    return this.rest.getArticle(articleId, requestId);
  }

  async getFreshness(requestId?: string): Promise<FreshnessResponse> {
    return this.rest.getFreshness(requestId);
  }

  async createExpertTask(payload: {
    question: string;
    conversationId?: string | null;
    source?: string;
    retrievedSnapshot?: SearchResponse["passages"];
    requestId?: string;
  }): Promise<ExpertTaskResponse> {
    return this.rest.createExpertTask(payload);
  }
}
