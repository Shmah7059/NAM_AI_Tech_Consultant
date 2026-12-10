import { existsSync, readFileSync } from "node:fs";
import { z } from "zod";

export class PricingConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PricingConfigError";
  }
}

export class UnknownModelPricingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UnknownModelPricingError";
  }
}

const ModelPricingSchema = z.object({
  display_name: z.string().min(1),
  input_usd_per_mtok: z.number().nonnegative(),
  output_usd_per_mtok: z.number().nonnegative(),
  cache_write_5m_usd_per_mtok: z.number().nonnegative().default(0),
  cache_write_1h_usd_per_mtok: z.number().nonnegative().default(0),
  cache_read_usd_per_mtok: z.number().nonnegative().default(0),
  long_context_threshold_tokens: z.number().int().positive().nullable().optional(),
  long_context_input_usd_per_mtok: z.number().nonnegative().nullable().optional(),
  long_context_output_usd_per_mtok: z.number().nonnegative().nullable().optional(),
});

const PricingTableSchema = z.object({
  schema_version: z.string().min(1),
  source_url: z.string().url().refine((u) => u.startsWith("https://"), {
    message: "source_url must use HTTPS",
  }),
  models_overview_url: z.string().url().optional(),
  retrieved_at: z.string().regex(/^\d{4}-\d{2}-\d{2}$/, "retrieved_at must be YYYY-MM-DD"),
  currency: z.string().refine((c) => c.toUpperCase() === "USD", {
    message: "pricing.json currency must be USD",
  }),
  unit: z.string().min(1),
  models: z.record(z.string(), ModelPricingSchema),
});

export type PricingTable = z.infer<typeof PricingTableSchema>;

export function loadPricing(filePath: string): PricingTable {
  if (!existsSync(filePath)) {
    throw new PricingConfigError(`Pricing file not found: ${filePath}`);
  }
  try {
    const raw: unknown = JSON.parse(readFileSync(filePath, "utf-8"));
    return PricingTableSchema.parse(raw);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    throw new PricingConfigError(`Invalid pricing.json at ${filePath}: ${message}`);
  }
}

export interface CostInput {
  model: string;
  tokensIn: number;
  tokensOut: number;
  usdInr: number;
  cacheReadTokens?: number;
  cacheWrite5mTokens?: number;
}

export function calculateCostInr(pricing: PricingTable, input: CostInput): number {
  const cacheReadTokens = input.cacheReadTokens ?? 0;
  const cacheWrite5mTokens = input.cacheWrite5mTokens ?? 0;
  if (input.tokensIn < 0 || input.tokensOut < 0 || cacheReadTokens < 0 || cacheWrite5mTokens < 0) {
    throw new Error("Token counts must be non-negative");
  }
  if (input.usdInr <= 0) {
    throw new Error("USD_INR exchange rate must be positive");
  }
  const rates = pricing.models[input.model];
  if (!rates) {
    throw new UnknownModelPricingError(`Model '${input.model}' not found in pricing.json`);
  }

  let inRate = rates.input_usd_per_mtok;
  let outRate = rates.output_usd_per_mtok;
  if (
    rates.long_context_threshold_tokens != null &&
    input.tokensIn > rates.long_context_threshold_tokens &&
    rates.long_context_input_usd_per_mtok != null &&
    rates.long_context_output_usd_per_mtok != null
  ) {
    inRate = rates.long_context_input_usd_per_mtok;
    outRate = rates.long_context_output_usd_per_mtok;
  }

  const usdCost =
    (input.tokensIn / 1_000_000) * inRate +
    (input.tokensOut / 1_000_000) * outRate +
    (cacheReadTokens / 1_000_000) * rates.cache_read_usd_per_mtok +
    (cacheWrite5mTokens / 1_000_000) * rates.cache_write_5m_usd_per_mtok;

  return Number((usdCost * input.usdInr).toFixed(6));
}
