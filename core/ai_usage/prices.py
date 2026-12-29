"""What an AI answer costs. Copied by hand from https://ai.google.dev/gemini-api/docs/pricing (paid, standard)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timezone
from decimal import Decimal
from typing import Optional

from core.ai_usage.recorder import Use

CHECKED_ON = date(2026, 12, 29)
LONG_PROMPT = 200_000
_MILLION = Decimal(1_000_000)
_NEW_YEAR = date(2027, 1, 1)


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens. Without a price for cached tokens they cost as much as others."""

    tokens_in: Decimal
    tokens_out: Decimal
    cached: Optional[Decimal] = None
    audio_in: Optional[Decimal] = None
    since: date = date.min
    long_prompt: bool = False  # only for prompts above LONG_PROMPT


def _price(tokens_in: str, tokens_out: str, cached: str = "", audio_in: str = "", since: date = date.min, long_prompt: bool = False) -> Price:
    return Price(
        Decimal(tokens_in), Decimal(tokens_out), Decimal(cached) if cached else None,
        Decimal(audio_in) if audio_in else None, since, long_prompt,
    )


# The last price that fits is the one used.
PRICES: dict[str, tuple[Price, ...]] = {
    "gemini-3.1-flash-lite": (_price("0.25", "1.50", "0.025", "0.50"),),
    "gemini-3.5-flash-lite": (_price("0.30", "2.50", "0.03"),),
    "gemini-3.8-flash": (_price("0.75", "3.75", "0.075"), _price("1.50", "7.50", "0.15", since=_NEW_YEAR)),
    "gemini-3.1-pro-preview": (_price("2.00", "12.00", "0.20"), _price("4.00", "18.00", "0.40", long_prompt=True)),
    "gemini-3.8-flash-lite-tts": (_price("0.50", "6.00"), _price("1.00", "12.00", since=_NEW_YEAR)),
    "gemini-3.8-flash-tts": (_price("0.50", "9.00"), _price("1.00", "18.00", since=_NEW_YEAR)),
}


def cost_of(use: Use) -> Optional[Decimal]:
    """US dollars, or None when the price or the number of tokens is not known."""
    if use.model.endswith(":free"):
        return Decimal(0)
    if use.tokens_in is None or use.tokens_out is None:
        return None
    day = use.at.astimezone(timezone.utc).date()
    fitting = [p for p in PRICES.get(use.model, ()) if p.since <= day and (use.tokens_in > LONG_PROMPT or not p.long_prompt)]
    if not fitting:
        return None
    price = fitting[-1]
    cached = min(use.cached, use.tokens_in)
    audio = min(use.audio_in, use.tokens_in - cached)
    return (
        (use.tokens_in - cached - audio) * price.tokens_in
        + cached * (price.tokens_in if price.cached is None else price.cached)
        + audio * (price.tokens_in if price.audio_in is None else price.audio_in)
        + use.tokens_out * price.tokens_out
    ) / _MILLION
