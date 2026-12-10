import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import Fastify, { type FastifyInstance } from "fastify";
import { loadConfig, type AppConfig } from "./config.js";
import { LLMCallLogger } from "./plumbing/llmLogger.js";
import { loadPricing } from "./plumbing/pricing.js";

export function buildApp(config: AppConfig = loadConfig()): FastifyInstance {
  mkdirSync(config.dataDir, { recursive: true });
  if (existsSync(config.pricingPath)) {
    loadPricing(config.pricingPath);
  }
  const logger = new LLMCallLogger(path.join(config.dataDir, "llm_calls.sqlite"));
  logger.initSchema();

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
