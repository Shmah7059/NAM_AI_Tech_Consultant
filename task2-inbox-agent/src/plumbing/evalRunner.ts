import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";
import { z } from "zod";
import { SpendGuard } from "./spendGuard.js";

export const EvalCaseSchema = z.object({
  case_id: z.string().min(1),
  input: z.record(z.string(), z.unknown()),
  expected: z.record(z.string(), z.unknown()).default({}),
});

export type EvalCase = z.infer<typeof EvalCaseSchema>;

export const EvalResultSchema = z.object({
  case_id: z.string().min(1),
  task: z.string().min(1),
  model: z.string().min(1),
  prompt_version: z.string().min(1),
  passed: z.boolean(),
  score: z.number().min(0).max(1),
  cost_inr: z.number().nonnegative(),
  latency_ms: z.number().nonnegative(),
  notes: z.string(),
});

export type EvalResult = z.infer<typeof EvalResultSchema>;

export interface EvalSummary {
  total: number;
  passed: number;
  avgScore: number;
  totalCostInr: number;
  outputPath: string;
}

export function loadEvalCases(casesPath: string): EvalCase[] {
  if (!existsSync(casesPath)) {
    throw new Error(`Eval cases file not found: ${casesPath}`);
  }
  const lines = readFileSync(casesPath, "utf-8").split(/\r?\n/);
  const cases: EvalCase[] = [];
  for (let idx = 0; idx < lines.length; idx++) {
    const trimmed = lines[idx]?.trim() ?? "";
    if (!trimmed) continue;
    const raw: unknown = JSON.parse(trimmed);
    cases.push(EvalCaseSchema.parse(raw));
  }
  return cases;
}

export async function runEvalSuite(options: {
  casesPath: string;
  outputPath: string;
  schemaPath: string;
  evaluator: (evalCase: EvalCase) => Promise<EvalResult>;
  spendGuard?: SpendGuard;
  runId?: string;
}): Promise<EvalSummary> {
  if (!existsSync(options.schemaPath)) {
    throw new Error(`EvalResult JSON schema not found: ${options.schemaPath}`);
  }
  const schemaJson = JSON.parse(readFileSync(options.schemaPath, "utf-8")) as Record<string, unknown>;
  const AjvConstructor = Ajv2020.default;
  const ajv = new AjvConstructor({ strict: true, allErrors: true });
  addFormats.default(ajv);
  const validateSchema = ajv.compile(schemaJson);

  const cases = loadEvalCases(options.casesPath);
  const results: EvalResult[] = [];
  let cumulativeCost = 0;

  for (const evalCase of cases) {
    if (options.spendGuard) {
      options.spendGuard.assertWithinBudget({
        projectedCostInr: 0,
        ...(options.runId !== undefined ? { runId: options.runId } : {}),
      });
    }
    const result = EvalResultSchema.parse(await options.evaluator(evalCase));
    const valid = validateSchema(result);
    if (!valid) {
      throw new Error(`EvalResult schema validation failed: ${ajv.errorsText(validateSchema.errors)}`);
    }
    cumulativeCost += result.cost_inr;
    if (options.spendGuard) {
      options.spendGuard.assertWithinBudget({
        projectedCostInr: cumulativeCost,
        ...(options.runId !== undefined ? { runId: options.runId } : {}),
      });
    }
    results.push(result);
  }

  mkdirSync(path.dirname(options.outputPath), { recursive: true });
  const content = results.map((r) => JSON.stringify(r)).join("\n") + (results.length > 0 ? "\n" : "");
  writeFileSync(options.outputPath, content, "utf-8");

  const passedCount = results.filter((r) => r.passed).length;
  const avgScore =
    results.length > 0
      ? Number((results.reduce((acc, r) => acc + r.score, 0) / results.length).toFixed(4))
      : 0;

  return {
    total: results.length,
    passed: passedCount,
    avgScore,
    totalCostInr: Number(cumulativeCost.toFixed(6)),
    outputPath: options.outputPath,
  };
}
