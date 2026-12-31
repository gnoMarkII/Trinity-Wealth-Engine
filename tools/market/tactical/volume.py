"""How busy the last whole day was, compared with the days before it."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time as dt_time
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

_SESSION_CLOSE = {"US": ("America/New_York", dt_time(16, 0)), "TH": ("Asia/Bangkok", dt_time(16, 30))}


@dataclass(frozen=True)
class Volume:
    usual: Optional[float]  # the average of the 20 days before
    latest: Optional[float]
    ratio: Optional[float]
    flags: Tuple[str, ...]

    def is_confirmed(self) -> Optional[bool]:
        """None: not known."""
        if self.usual is None or self.latest is None or self.usual <= 0:
            return None
        return bool(self.latest >= 1.5 * self.usual)


def _last_bar_is_unclosed(index_last: object, market: str, now: Optional[datetime] = None) -> bool:
    """True when the latest daily bar is today's session and the exchange has not closed yet."""
    tz_name, close_at = _SESSION_CLOSE.get(market, _SESSION_CLOSE["US"])
    tz = ZoneInfo(tz_name)
    local_now = (now or datetime.now(tz)).astimezone(tz)
    try:
        bar_day = pd.Timestamp(index_last)
        bar_day = bar_day.tz_convert(tz).date() if bar_day.tzinfo is not None else bar_day.date()
    except (TypeError, ValueError):
        return False
    return bar_day == local_now.date() and local_now.time() < close_at


def read_volume(prices: pd.DataFrame, market: str) -> Volume:
    if "Volume" not in prices.columns:
        return Volume(None, None, None, ())
    days, flags = prices["Volume"].dropna(), ()
    if len(days) > 1 and _last_bar_is_unclosed(days.index[-1], market):
        # Intraday partial bar: its volume is a fraction of a day, so confirm on the last full session.
        days, flags = days.iloc[:-1], ("partial_session_bar_excluded:volume",)
    if len(days) < 2:
        return Volume(None, None, None, flags)
    usual, latest = float(days.iloc[-21:-1].mean()), float(days.iloc[-1])
    return Volume(usual, latest, round(latest / usual, 2) if usual > 0 else None, flags)
