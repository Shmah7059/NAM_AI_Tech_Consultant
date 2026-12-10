import { LLMCallLogger } from "./llmLogger.js";

export class SpendLimitExceededError extends Error {
  readonly currentSpendInr: number;
  readonly projectedSpendInr: number;
  readonly maxSpendInr: number;

  constructor(currentSpendInr: number, projectedSpendInr: number, maxSpendInr: number) {
    super(
      `Spend cap exceeded: current=${currentSpendInr.toFixed(4)} INR, ` +
        `projected=${projectedSpendInr.toFixed(4)} INR > MAX_SPEND_INR=${maxSpendInr.toFixed(4)} INR`
    );
    this.name = "SpendLimitExceededError";
    this.currentSpendInr = currentSpendInr;
    this.projectedSpendInr = projectedSpendInr;
    this.maxSpendInr = maxSpendInr;
  }
}

export class SpendGuard {
  private readonly logger: LLMCallLogger;
  private readonly maxSpendInr: number;

  constructor(logger: LLMCallLogger, maxSpendInr: number) {
    if (maxSpendInr <= 0) {
      throw new Error("MAX_SPEND_INR must be positive");
    }
    this.logger = logger;
    this.maxSpendInr = maxSpendInr;
  }

  assertWithinBudget(options: { projectedCostInr?: number; runId?: string } = {}): number {
    const projectedCostInr = options.projectedCostInr ?? 0;
    if (projectedCostInr < 0) {
      throw new Error("projectedCostInr must be non-negative");
    }
    const current = this.logger.getTotalSpendInr(options.runId);
    const projected = current + projectedCostInr;
    if (current > this.maxSpendInr || projected > this.maxSpendInr) {
      throw new SpendLimitExceededError(current, projected, this.maxSpendInr);
    }
    return current;
  }
}
