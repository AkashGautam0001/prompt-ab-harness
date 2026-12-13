"""
core/pricing.py — Model prices, in one place
═════════════════════════════════════════════
Anthropic first-party API list prices in USD per million tokens.
Source: Anthropic pricing as of 2026-11. Prices change: check
https://platform.claude.com/docs/en/about-claude/pricing and edit this table
(or call register_price) rather than touching code elsewhere.

Prompt caching, batch discounts and partner platforms (Bedrock, Vertex)
are not modelled; costs here are what a plain Messages API call is billed.
"""

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    # Some models bill more once a prompt passes a size threshold.
    long_context_threshold: Optional[int] = None
    long_input_per_mtok: Optional[float] = None
    long_output_per_mtok: Optional[float] = None


MODEL_PRICES: dict[str, ModelPrice] = {
    "claude-fable-5-2":   ModelPrice(8.00, 40.00),
    "claude-fable-5-1":   ModelPrice(10.00, 50.00),
    "claude-fable-5":     ModelPrice(10.00, 50.00),
    "claude-opus-5-5":    ModelPrice(4.00, 20.00),
    "claude-opus-5":      ModelPrice(5.00, 25.00),
    "claude-opus-4-8":    ModelPrice(5.00, 25.00),
    "claude-opus-4-7":    ModelPrice(5.00, 25.00),
    "claude-opus-4-6":    ModelPrice(5.00, 25.00),
    "claude-sonnet-5-5":  ModelPrice(2.00, 10.00),
    "claude-sonnet-5":    ModelPrice(2.00, 10.00),
    "claude-sonnet-4-6":  ModelPrice(3.00, 15.00),
    "claude-haiku-5-5":   ModelPrice(0.10, 0.50, long_context_threshold=100_000,
                                     long_input_per_mtok=0.50, long_output_per_mtok=2.50),
    "claude-haiku-4-5":   ModelPrice(1.00, 5.00),
}

# Dated snapshot IDs bill the same as their alias.
MODEL_ALIASES: dict[str, str] = {
    "claude-haiku-4-5-20251001": "claude-haiku-4-5",
}

_warned_unknown: set[str] = set()


def register_price(model: str, price: ModelPrice) -> None:
    """Add or override a model's price at runtime."""
    MODEL_PRICES[model] = price


def price_for(model: str) -> ModelPrice:
    """The price for a model. An unknown model is billed at the most expensive
    known rate, so a budget is never under-counted; a warning says so once."""
    known = MODEL_PRICES.get(MODEL_ALIASES.get(model, model))
    if known is not None:
        return known
    if model not in _warned_unknown:
        _warned_unknown.add(model)
        logger.warning(f"[Pricing] No price for model {model!r}: using the highest known rate. "
                       f"Add it to core/pricing.py MODEL_PRICES for accurate costs.")
    return max(MODEL_PRICES.values(), key=lambda p: p.output_per_mtok)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    p = price_for(model)
    rate_in, rate_out = p.input_per_mtok, p.output_per_mtok
    if p.long_context_threshold is not None and input_tokens > p.long_context_threshold:
        rate_in, rate_out = p.long_input_per_mtok, p.long_output_per_mtok
    return round((input_tokens / 1e6) * rate_in + (output_tokens / 1e6) * rate_out, 8)


def max_cost_usd(model: str, prompt_chars: int, max_tokens: int) -> float:
    """An upper-bound estimate of one call's cost, before it is made: a token is
    almost never shorter than one character, and output stops at max_tokens."""
    return cost_usd(model, prompt_chars, max_tokens)
