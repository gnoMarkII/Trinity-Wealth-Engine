"""How old a holding's price may be before nothing should be traded on it.

A price is dated by the source (its last trade, or the NAV day), in Bangkok days, not by when it was
fetched. The limits cover the longest ordinary gaps: a US long weekend, the Thai New Year, and funds
that publish a NAV days later.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional

from core.market_calendar import BANGKOK_TZ, count_business_days_between

US_AND_GOLD_DAYS = 3
THAI_STOCK_DAYS = 7
FUND_DAYS = 10


def max_price_age_days(asset_type: str, currency: str) -> int:
    kind = (asset_type or "").lower()
    if any(name in kind for name in ("fund", "rmf", "ssf", "thaiesg")):
        return FUND_DAYS
    return THAI_STOCK_DAYS if currency == "THB" and kind != "gold" else US_AND_GOLD_DAYS


def bangkok_day(value: object) -> Optional[date]:
    """The Bangkok day of a source's timestamp (seconds or a datetime), or of a YYYY-MM-DD text."""
    try:
        if isinstance(value, str):
            return date.fromisoformat(value[:10])
        seconds = value.timestamp() if hasattr(value, "timestamp") else float(value)  # type: ignore[arg-type]
        return datetime.fromtimestamp(seconds, BANGKOK_TZ).date()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def session_missed_before(price_day: date, analysis_day: date) -> bool:
    """Whether a weekday session lies between the two, not counting the day of the analysis itself."""
    before = analysis_day - timedelta(days=1)
    return before > price_day and count_business_days_between(price_day, before) > 0
