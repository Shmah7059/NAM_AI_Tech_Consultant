import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import { runEvalSuite } from "../src/plumbing/evalRunner.js";
import { LLMCallLogger, redactPii } from "../src/plumbing/llmLogger.js";
import {
  PricingConfigError,
  UnknownModelPricingError,
  calculateCostInr,
  loadPricing,
} from "../src/plumbing/pricing.js";
import { PromptRegistry, PromptRegistryError } from "../src/plumbing/promptRegistry.js";
import { SpendGuard, SpendLimitExceededError } from "../src/plumbing/spendGuard.js";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const tempDirs: string[] = [];

function makeTempDir(): string {
  const d = mkdtempSync(path.join(os.tmpdir(), "task2-plumbing-"));
  tempDirs.push(d);
  return d;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

describe("Task 2 plumbing", () => {
  it("loads official pricing.json and calculates INR cost accurately", () => {
    const pricing = loadPricing(path.join(REPO_ROOT, "pricing.json"));
    expect(pricing.source_url.startsWith("https://")).toBe(true);

    const sonnetCost = calculateCostInr(pricing, {
      model: "claude-sonnet-5-5",
      tokensIn: 5000,
      tokensOut: 1000,
      usdInr: 85,
    });
    const expected = ((5000 / 1_000_000) * 2.0 + (1000 / 1_000_000) * 10.0) * 85;
    expect(sonnetCost).toBeCloseTo(expected, 6);

    expect(() => loadPricing(path.join(makeTempDir(), "missing.json"))).toThrow(
      PricingConfigError
    );
    expect(() =>
      calculateCostInr(pricing, {
        model: "unknown-model",
        tokensIn: 100,
        tokensOut: 10,
        usdInr: 85,
      })
    ).toThrow(UnknownModelPricingError);
  });

  it("logs SQLite LLM calls with PII redaction and enforces MAX_SPEND_INR", () => {
    const tmpDir = makeTempDir();
    const logger = new LLMCallLogger(path.join(tmpDir, "llm.sqlite"));
    logger.initSchema();

    const clean = redactPii("User alice@example.com key sk-ant-secret123456 phone +1-555-321-4321");
    expect(clean).not.toContain("alice@example.com");
    expect(clean).not.toContain("sk-ant-secret123456");
    expect(clean).not.toContain("555-321-4321");

    logger.logCall({
      runId: "ts-run-1",
      task: "task2",
      model: "claude-haiku-5-5",
      promptVersion: "foundation_smoke@v1",
      tokensIn: 400,
      tokensOut: 100,
      latencyMs: 55,
      costInr: 4.0,
      notes: "Contact alice@example.com",
    });

    expect(logger.getTotalSpendInr("ts-run-1")).toBeCloseTo(4.0, 6);

    const guard = new SpendGuard(logger, 5.0);
    expect(guard.assertWithinBudget({ projectedCostInr: 0.5, runId: "ts-run-1" })).toBeCloseTo(
      4.0,
      6
    );
    expect(() =>
      guard.assertWithinBudget({ projectedCostInr: 2.0, runId: "ts-run-1" })
    ).toThrow(SpendLimitExceededError);
  });

  it("loads versioned prompts and rejects missing prompt or version", () => {
    const registry = new PromptRegistry(path.join(REPO_ROOT, "prompts"));
    const prompt = registry.loadPrompt("foundation_smoke", "v1");
    expect(prompt.version).toBe("v1");
    expect(prompt.render({ input_text: "test-email" })).toContain("test-email");

    expect(() => registry.loadPrompt("no_such_prompt")).toThrow(PromptRegistryError);
    expect(() => registry.loadPrompt("foundation_smoke", "v99")).toThrow(PromptRegistryError);
  });

  it("runs JSONL eval cases, validates against EvalResult schema, and enforces budget", async () => {
    const tmpDir = makeTempDir();
    const casesPath = path.join(
      REPO_ROOT,
      "task2-inbox-agent",
      "tests",
      "fixtures",
      "eval_smoke.jsonl"
    );
    const outPath = path.join(tmpDir, "eval_out.jsonl");
    const schemaPath = path.join(REPO_ROOT, "contracts", "schemas", "eval_result.schema.json");
    const logger = new LLMCallLogger(path.join(tmpDir, "eval.sqlite"));
    const guard = new SpendGuard(logger, 1.0);

    const summary = await runEvalSuite({
      casesPath,
      outputPath: outPath,
      schemaPath,
      spendGuard: guard,
      runId: "eval-ts-1",
      evaluator: (evalCase) =>
        Promise.resolve({
          case_id: evalCase.case_id,
          task: "task2",
          model: "claude-haiku-5-5",
          prompt_version: "foundation_smoke@v1",
          passed: true,
          score: 1.0,
          cost_inr: 0.25,
          latency_ms: 12.0,
          notes: "fixture pass",
        }),
    });

    expect(summary.total).toBe(2);
    expect(summary.passed).toBe(2);
    const lines = readFileSync(outPath, "utf-8").trim().split("\n");
    expect(lines).toHaveLength(2);

    const tightGuard = new SpendGuard(logger, 0.3);
    await expect(
      runEvalSuite({
        casesPath,
        outputPath: path.join(tmpDir, "over.jsonl"),
        schemaPath,
        spendGuard: tightGuard,
        runId: "eval-ts-over",
        evaluator: (evalCase) =>
          Promise.resolve({
            case_id: evalCase.case_id,
            task: "task2",
            model: "claude-haiku-5-5",
            prompt_version: "foundation_smoke@v1",
            passed: true,
            score: 1.0,
            cost_inr: 0.25,
            latency_ms: 12.0,
            notes: "",
          }),
      })
    ).rejects.toThrow(SpendLimitExceededError);
  });
});
