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

function defaultServiceRoot(): string {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const candidate = path.resolve(here, "..");
  if (existsSync(path.join(candidate, "package.json"))) {
    return candidate;
  }
  return process.cwd();
}

function parseBooleanEnv(val: string | undefined, fallback: boolean): boolean {
  if (val === undefined || val.trim() === "") return fallback;
  return ["1", "true", "yes", "on"].includes(val.trim().toLowerCase());
}

const ConfigSchema = z.object({
  serviceName: z.string().min(1).default("task2-inbox-agent"),
  serviceVersion: z.string().min(1).default("0.1.0"),
  port: z.coerce.number().int().min(1).max(65535).default(8002),
  anthropicApiKey: z.string().default(""),
  useFixtureLlm: z.boolean().default(false),
  modelFast: z.string().min(1).default("claude-haiku-5-5"),
  modelBalanced: z.string().min(1).default("claude-sonnet-5-5"),
  modelStrong: z.string().min(1).default("claude-opus-5-5"),
  task1BaseUrl: z.string().url().default("http://localhost:8001"),
  task1ApiKey: z
    .string()
    .trim()
    .min(1, "TASK1_API_KEY must not be empty")
    .default("dev-task1-api-key"),
  task1TimeoutMs: z.coerce.number().int().positive().default(15000),
  task1MaxAttempts: z.coerce.number().int().min(1).max(5).default(3),
  anthropicTimeoutMs: z.coerce.number().int().positive().default(30000),
  anthropicMaxAttempts: z.coerce.number().int().min(1).max(5).default(3),
  draftConfidenceThreshold: z.coerce.number().min(0).max(1).default(0.72),
  undoWindowSeconds: z.coerce.number().int().min(1).max(86400).default(300),
  autosendDailyCap: z.coerce.number().int().min(1).max(1000).default(20),
  rollingQualityThreshold: z.coerce.number().min(0).max(1).default(0.8),
  unchangedEditDistanceThreshold: z.coerce.number().min(0).max(1).default(0.08),
  lessonTokenCap: z.coerce.number().int().min(50).max(2000).default(320),
  fewShotTokenCap: z.coerce.number().int().min(50).max(3000).default(420),
  usdInr: z.coerce.number().positive("USD_INR must be positive").default(85.0),
  maxSpendInr: z.coerce.number().positive("MAX_SPEND_INR must be positive").default(500.0),
  dataDir: z.string().min(1),
  pricingPath: z.string().min(1),
  promptsDir: z.string().min(1),
  schemasDir: z.string().min(1),
  openApiPath: z.string().min(1),
  emailsCorpusPath: z.string().min(1),
});

export type AppConfig = z.infer<typeof ConfigSchema>;

export function loadConfig(env: NodeJS.ProcessEnv = process.env): AppConfig {
  const root = defaultRepoRoot();
  const serviceRoot = defaultServiceRoot();
  return ConfigSchema.parse({
    serviceName: env["SERVICE_NAME"] ?? "task2-inbox-agent",
    serviceVersion: env["SERVICE_VERSION"] ?? "0.1.0",
    port: env["TASK2_PORT"] ?? 8002,
    anthropicApiKey: env["ANTHROPIC_API_KEY"] ?? "",
    useFixtureLlm: parseBooleanEnv(env["USE_FIXTURE_LLM"], false),
    modelFast: env["MODEL_FAST"] ?? "claude-haiku-5-5",
    modelBalanced: env["MODEL_BALANCED"] ?? "claude-sonnet-5-5",
    modelStrong: env["MODEL_STRONG"] ?? "claude-opus-5-5",
    task1BaseUrl: env["TASK1_BASE_URL"] ?? "http://localhost:8001",
    task1ApiKey: env["TASK1_API_KEY"] ?? "dev-task1-api-key",
    task1TimeoutMs: env["TASK1_TIMEOUT_MS"] ?? 15000,
    task1MaxAttempts: env["TASK1_MAX_ATTEMPTS"] ?? 3,
    anthropicTimeoutMs: env["ANTHROPIC_TIMEOUT_MS"] ?? 30000,
    anthropicMaxAttempts: env["ANTHROPIC_MAX_ATTEMPTS"] ?? 3,
    draftConfidenceThreshold: env["TASK2_DRAFT_CONFIDENCE_THRESHOLD"] ?? 0.72,
    undoWindowSeconds: env["TASK2_UNDO_WINDOW_SECONDS"] ?? 300,
    autosendDailyCap: env["TASK2_AUTOSEND_DAILY_CAP"] ?? 20,
    rollingQualityThreshold: env["TASK2_ROLLING_QUALITY_THRESHOLD"] ?? 0.8,
    unchangedEditDistanceThreshold: env["TASK2_UNCHANGED_EDIT_THRESHOLD"] ?? 0.08,
    lessonTokenCap: env["TASK2_LESSON_TOKEN_CAP"] ?? 320,
    fewShotTokenCap: env["TASK2_FEWSHOT_TOKEN_CAP"] ?? 420,
    usdInr: env["USD_INR"] ?? 85.0,
    maxSpendInr: env["MAX_SPEND_INR"] ?? 500.0,
    dataDir: env["DATA_DIR"] ?? path.join(root, "data"),
    pricingPath: env["PRICING_PATH"] ?? path.join(root, "pricing.json"),
    promptsDir: env["PROMPTS_DIR"] ?? path.join(root, "prompts"),
    schemasDir: env["SCHEMAS_DIR"] ?? path.join(root, "contracts", "schemas"),
    openApiPath: env["OPENAPI_PATH"] ?? path.join(root, "contracts", "task1.openapi.yaml"),
    emailsCorpusPath:
      env["TASK2_EMAILS_CORPUS_PATH"] ?? path.join(serviceRoot, "emails", "corpus.jsonl"),
  });
}
