"""The time that counts, and what kind of trade one row of Yahoo is."""
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Optional

import pandas as pd

INSIDER_WINDOW_DAYS = 90
_HEADS = ("ceo", "cfo", "coo", "chief", "president")


def as_utc(as_of: Optional[datetime | date]) -> datetime:
    if as_of is None:
        return datetime.now(timezone.utc)
    if callable(getattr(as_of, "astimezone", None)):
        return as_of.astimezone(timezone.utc) if as_of.tzinfo is not None else as_of.replace(tzinfo=timezone.utc)
    return datetime.combine(as_of, time.min, tzinfo=timezone.utc)


def classify_yahoo_row(
    transaction_str: str,
    text_str: str,
    price_per_share: float,
) -> str:
    """Classify yfinance insider row into Form 4 transaction code (P/S/M/F/G/A/O) without mislabelling grants."""
    combined = f"{transaction_str} {text_str}".lower().strip()
    is_award_or_grant = any(k in combined for k in ("award", "grant", "rsu", "restricted", "vest", "compensation"))
    is_exercise = any(k in combined for k in ("exercise", "conversion", "option"))
    is_tax_withhold = any(k in combined for k in ("tax", "withhold", "surrender"))
    is_gift = "gift" in combined
    is_sale = any(k in combined for k in ("sale", "sold", "sell", "dispose"))
    is_open_buy = any(k in combined for k in ("purchase", "buy")) and not is_award_or_grant and not is_exercise

    if is_sale:
        return "S"
    if is_tax_withhold:
        return "F"
    if is_gift:
        return "G"
    if is_exercise:
        return "M"
    if is_award_or_grant:
        return "A"
    if is_open_buy:
        # Reject $0 open-market buy anomalies unless price is strictly positive
        if price_per_share <= 0.0:
            return "A"
        return "P"
    return "O"


def start_of_window(as_of: Optional[datetime | date]) -> datetime:
    return as_utc(as_of) - timedelta(days=INSIDER_WINDOW_DAYS)


def is_head(title: Any) -> bool:
    """CEO, CFO, COO and the like."""
    return any(word in str(title).lower() for word in _HEADS)


def number(value: Any, otherwise: float = 0.0) -> float:
    return float(value) if value is not None and pd.notna(value) else otherwise
