import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";

function defaultRepoRoot(): string {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const candidate = path.resolve(here, "..", "..");
  if (
    existsSync(path.join(candidate, "pricing.json")) ||
    existsSync(path.join(candidate, "contracts"))
  ) {
    return candidate;
  }
  return process.cwd();
}

const ConfigSchema = z.object({
  serviceName: z.string().min(1).default("task2-inbox-agent"),
  serviceVersion: z.string().min(1).default("0.1.0"),
  port: z.coerce.number().int().min(1).max(65535).default(8002),
  anthropicApiKey: z.string().default(""),
  modelFast: z.string().min(1).default("claude-haiku-5-5"),
  modelBalanced: z.string().min(1).default("claude-sonnet-5-5"),
  modelStrong: z.string().min(1).default("claude-opus-5-5"),
  task1BaseUrl: z.string().url().default("http://localhost:8001"),
  task1ApiKey: z.string().trim().min(1, "TASK1_API_KEY must not be empty").default("dev-task1-api-key"),
  usdInr: z.coerce.number().positive("USD_INR must be positive").default(85.0),
  maxSpendInr: z.coerce.number().positive("MAX_SPEND_INR must be positive").default(500.0),
  dataDir: z.string().min(1),
  pricingPath: z.string().min(1),
  promptsDir: z.string().min(1),
  schemasDir: z.string().min(1),
});

export type AppConfig = z.infer<typeof ConfigSchema>;

export function loadConfig(env: NodeJS.ProcessEnv = process.env): AppConfig {
  const root = defaultRepoRoot();
  return ConfigSchema.parse({
    serviceName: env["SERVICE_NAME"] ?? "task2-inbox-agent",
    serviceVersion: env["SERVICE_VERSION"] ?? "0.1.0",
    port: env["TASK2_PORT"] ?? 8002,
    anthropicApiKey: env["ANTHROPIC_API_KEY"] ?? "",
    modelFast: env["MODEL_FAST"] ?? "claude-haiku-5-5",
    modelBalanced: env["MODEL_BALANCED"] ?? "claude-sonnet-5-5",
    modelStrong: env["MODEL_STRONG"] ?? "claude-opus-5-5",
    task1BaseUrl: env["TASK1_BASE_URL"] ?? "http://localhost:8001",
    task1ApiKey: env["TASK1_API_KEY"] ?? "dev-task1-api-key",
    usdInr: env["USD_INR"] ?? 85.0,
    maxSpendInr: env["MAX_SPEND_INR"] ?? 500.0,
    dataDir: env["DATA_DIR"] ?? path.join(root, "data"),
    pricingPath: env["PRICING_PATH"] ?? path.join(root, "pricing.json"),
    promptsDir: env["PROMPTS_DIR"] ?? path.join(root, "prompts"),
    schemasDir: env["SCHEMAS_DIR"] ?? path.join(root, "contracts", "schemas"),
  });
}
