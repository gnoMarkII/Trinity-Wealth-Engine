"""Cross-currency FX quotes for normalising equity fundamentals.

Unlike the portfolio USDTHB adapter there is deliberately no fallback rate:
a missing or stale quote returns None so callers fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Callable, Optional

import pandas as pd

from core.logger import get_logger
from tools.market.quant_engine import _extract_col_series, _get_price_history

log = get_logger(__name__)

FX_MAX_AGE_DAYS = 5


@dataclass(frozen=True)
class FxQuote:
    from_currency: str
    to_currency: str
    rate: Decimal  # units of to_currency per 1 from_currency
    as_of: str  # YYYY-MM-DD of the close used
    symbol: str


def fetch_fx_close(
    from_currency: str,
    to_currency: str,
    today: Optional[date] = None,
    history_getter: Callable[[str, str], pd.DataFrame] = _get_price_history,
) -> Optional[FxQuote]:
    """Latest daily close of ``{FROM}{TO}=X``, or None when missing, invalid or stale.

    Args:
        from_currency: ISO code of the currency being converted (e.g. ``TWD``).
        to_currency: ISO code to convert into (e.g. ``USD``).
        today: Reference date for the staleness check (defaults to UTC today).
        history_getter: Price-history source (injected in tests).

    Returns:
        FxQuote with the rate as Decimal, or None — never a fallback value.
    """
    src = (from_currency or "").strip().upper()
    dst = (to_currency or "").strip().upper()
    if not src or not dst:
        return None
    if src == dst:
        ref = (today or datetime.now(timezone.utc).date()).isoformat()
        return FxQuote(src, dst, Decimal("1"), ref, f"{src}{dst}=X")

    symbol = f"{src}{dst}=X"
    try:
        df = history_getter(symbol, "5d")
    except Exception as exc:
        log.warning("[FX QUOTE] | %s unavailable | %s", symbol, exc)
        return None

    close = _extract_col_series(df, "Close")
    if df is None or df.empty or close is None:
        return None
    close = pd.to_numeric(close, errors="coerce").dropna()
    if close.empty:
        return None

    try:
        rate = Decimal(str(float(close.iloc[-1])))
    except (InvalidOperation, ValueError):
        return None
    if not rate.is_finite() or rate <= 0:
        return None

    last_idx = close.index[-1]
    try:
        last_day = pd.Timestamp(last_idx).date()
    except Exception:
        return None
    ref_day = today or datetime.now(timezone.utc).date()
    if last_day > ref_day or (ref_day - last_day).days > FX_MAX_AGE_DAYS:
        log.warning("[FX QUOTE] | %s stale | last close %s", symbol, last_day)
        return None

    return FxQuote(src, dst, rate, last_day.isoformat(), symbol)
