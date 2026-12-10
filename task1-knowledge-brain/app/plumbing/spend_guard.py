from __future__ import annotations

from app.plumbing.llm_logger import LLMCallLogger


class SpendLimitExceededError(RuntimeError):
    """Raised when recorded or projected INR spend exceeds MAX_SPEND_INR."""

    def __init__(
        self,
        current_spend_inr: float,
        projected_spend_inr: float,
        max_spend_inr: float,
    ) -> None:
        self.current_spend_inr = current_spend_inr
        self.projected_spend_inr = projected_spend_inr
        self.max_spend_inr = max_spend_inr
        super().__init__(
            f"Spend cap exceeded: current={current_spend_inr:.4f} INR, "
            f"projected={projected_spend_inr:.4f} INR > MAX_SPEND_INR={max_spend_inr:.4f} INR"
        )


class SpendGuard:
    """Enforces MAX_SPEND_INR before or during runs using SQLite spend totals."""

    def __init__(self, logger: LLMCallLogger, max_spend_inr: float) -> None:
        if max_spend_inr <= 0:
            raise ValueError("MAX_SPEND_INR must be positive")
        self.logger = logger
        self.max_spend_inr = max_spend_inr

    async def assert_within_budget(
        self,
        *,
        projected_cost_inr: float = 0.0,
        run_id: str | None = None,
    ) -> float:
        if projected_cost_inr < 0:
            raise ValueError("projected_cost_inr must be non-negative")
        current = await self.logger.get_total_spend_inr(run_id=run_id)
        projected = current + projected_cost_inr
        if current > self.max_spend_inr or projected > self.max_spend_inr:
            raise SpendLimitExceededError(current, projected, self.max_spend_inr)
        return current
