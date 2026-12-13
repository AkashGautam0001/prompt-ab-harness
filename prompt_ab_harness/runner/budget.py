"""
runner/budget.py — Hard spending limit shared by runs and the judge
════════════════════════════════════════════════════════════════════
WHY RESERVE BEFORE CALLING:
  Checking "spent < budget" before each call is not enough: with 5 calls
  in flight, all 5 pass the check and then all 5 get billed. Instead each
  call first reserves its worst-case cost; a call is refused when spent +
  reserved + its own worst case would pass the budget. After the call the
  reservation is replaced by the real cost.

  reserve() and settle() contain no `await`, so on one event loop they can
  never interleave: no lock is needed.
"""

import logging
from typing import Optional

from prompt_ab_harness.core import pricing

logger = logging.getLogger(__name__)


class BudgetExceededError(Exception):
    """Raised before a call that could take spending past the configured budget."""


class CostTracker:
    def __init__(self, budget_usd: Optional[float] = None):
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.reserved_usd = 0.0

    def reserve(self, model: str, prompt_chars: int, max_tokens: int) -> float:
        """Reserve the worst-case cost of one call; raise BudgetExceededError if it does not fit."""
        worst = pricing.max_cost_usd(model, prompt_chars, max_tokens)
        if self.budget_usd is not None and self.spent_usd + self.reserved_usd + worst > self.budget_usd:
            raise BudgetExceededError(
                f"Budget ${self.budget_usd:.4f} reached: spent ${self.spent_usd:.4f}, "
                f"in flight up to ${self.reserved_usd:.4f}, next call up to ${worst:.4f}"
            )
        self.reserved_usd += worst
        return worst

    def settle(self, reservation: float, actual_usd: float) -> None:
        """Replace a reservation with what the call really cost (0 if it was not billed)."""
        self.reserved_usd = max(0.0, self.reserved_usd - reservation)
        self.spent_usd += actual_usd
