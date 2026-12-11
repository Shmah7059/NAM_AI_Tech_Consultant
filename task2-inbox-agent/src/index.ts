import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import Fastify, { type FastifyInstance } from "fastify";
import { Task1RestClient, type Task1Client } from "./clients/task1Client.js";
import { loadConfig, type AppConfig } from "./config.js";
import {
  AnthropicStructuredClient,
  FixtureStructuredClient,
  LlmUpstreamError,
  type LlmClient,
} from "./llm/claudeClient.js";
import { InboxProcessor } from "./pipeline/processor.js";
import { LLMCallLogger } from "./plumbing/llmLogger.js";
import { loadPricing, type PricingTable } from "./plumbing/pricing.js";
import { PromptRegistry } from "./plumbing/promptRegistry.js";
import { SpendGuard } from "./plumbing/spendGuard.js";
import { registerInboxRoutes } from "./server/routes.js";
import { InboxStore } from "./storage/inboxStore.js";

export interface BuildAppOverrides {
  task1Client?: Task1Client;
  llmClient?: LlmClient;
}

export function buildApp(
  config: AppConfig = loadConfig(),
  overrides?: BuildAppOverrides
): FastifyInstance {
  mkdirSync(config.dataDir, { recursive: true });
  const pricing: PricingTable | null = existsSync(config.pricingPath)
    ? loadPricing(config.pricingPath)
    : null;

  const logger = new LLMCallLogger(path.join(config.dataDir, "llm_calls.sqlite"));
  logger.initSchema();

  const store = new InboxStore(path.join(config.dataDir, "task2_inbox.sqlite"));
  store.initSchema();

  const spendGuard = new SpendGuard(logger, config.maxSpendInr);
  const promptRegistry = new PromptRegistry(config.promptsDir);

  const task1Client: Task1Client =
    overrides?.task1Client ??
    new Task1RestClient({
      baseUrl: config.task1BaseUrl,
      apiKey: config.task1ApiKey,
      timeoutMs: config.task1TimeoutMs,
      maxAttempts: config.task1MaxAttempts,
    });

  const getProcessor = (): InboxProcessor => {
    let llm: LlmClient;
    if (overrides?.llmClient) {
      llm = overrides.llmClient;
    } else if (config.useFixtureLlm) {
      if (!pricing) throw new Error(`Missing pricing.json at ${config.pricingPath}`);
      llm = new FixtureStructuredClient({
        pricing,
        usdInr: config.usdInr,
        logger,
        spendGuard,
      });
    } else if (config.anthropicApiKey.trim()) {
      if (!pricing) throw new Error(`Missing pricing.json at ${config.pricingPath}`);
      llm = new AnthropicStructuredClient({
        apiKey: config.anthropicApiKey,
        timeoutMs: config.anthropicTimeoutMs,
        maxAttempts: config.anthropicMaxAttempts,
        pricing,
        usdInr: config.usdInr,
        logger,
        spendGuard,
      });
    } else {
      throw new LlmUpstreamError(
        "ANTHROPIC_API_KEY is not set and USE_FIXTURE_LLM=false. Set a key in .env or enable USE_FIXTURE_LLM=true."
      );
    }

    return new InboxProcessor({
      store,
      task1: task1Client,
      llm,
      promptRegistry,
      modelFast: config.modelFast,
      modelBalanced: config.modelBalanced,
      draftConfidenceThreshold: config.draftConfidenceThreshold,
    });
  };

  const app = Fastify({ logger: false });

  app.addHook("onRequest", (request, reply, done) => {
    const incoming = request.headers["x-request-id"];
    const requestId =
      typeof incoming === "string" && incoming.length > 0 ? incoming : randomUUID();
    request.headers["x-request-id"] = requestId;
    reply.header("X-Request-ID", requestId);
    done();
  });

  app.get("/health", (request) => {
    const requestId =
      typeof request.headers["x-request-id"] === "string"
        ? request.headers["x-request-id"]
        : randomUUID();
    return {
      status: "ok",
      service: config.serviceName,
      version: config.serviceVersion,
      request_id: requestId,
    };
  });

  registerInboxRoutes(app, {
    config,
    store,
    task1: task1Client,
    getProcessor,
  });

  return app;
}

const isEntrypoint =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isEntrypoint) {
  const cfg = loadConfig();
  const app = buildApp(cfg);
  const host = process.env["HOST"] ?? "0.0.0.0";
  await app.listen({ host, port: cfg.port });
}
