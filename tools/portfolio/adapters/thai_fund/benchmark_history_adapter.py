"""Adapter fetching dividend-adjusted master ETF prices and daily USD/THB FX series.

Architecture Layer: tools/portfolio/adapters/thai_fund/ (Driven Adapter).
Uses YFinanceOhlcvAdapter with auto_adjust=True and a thread-safe 6-hour in-memory TTL cache.
Strictly fail-open: returns an empty tuple on any upstream error.
"""
from __future__ import annotations

import logging
import threading
import time
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

_DEFAULT_CACHE_TTL_SECONDS = 6 * 3600.0
_FOUR_DP = Decimal("0.0001")


class YFinanceBenchmarkHistoryAdapter:
    """Implements BenchmarkHistoryPort using YFinanceOhlcvAdapter(auto_adjust=True)."""

    def __init__(
        self,
        ohlcv_adapter: Optional[object] = None,
        cache_ttl_seconds: float = _DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self._ohlcv_adapter = ohlcv_adapter
        self._cache_ttl = cache_ttl_seconds
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, Tuple[Tuple[str, Decimal], ...]]] = {}

    def _get_ohlcv_adapter(self) -> object:
        if self._ohlcv_adapter is None:
            from tools.market.ohlcv.adapters.yfinance_adapter import YFinanceOhlcvAdapter

            self._ohlcv_adapter = YFinanceOhlcvAdapter(request_timeout=8.0, retry_attempts=1)
        return self._ohlcv_adapter

    def _fetch_close_series(self, symbol: str, period: str = "max") -> Tuple[Tuple[str, Decimal], ...]:
        clean_sym = (symbol or "").strip().upper()
        if not clean_sym:
            return ()

        cache_key = f"{clean_sym}::{period}"
        now = time.time()
        with self._lock:
            hit = self._cache.get(cache_key)
            if hit is not None and (now - hit[0]) < self._cache_ttl:
                return hit[1]

        try:
            adapter = self._get_ohlcv_adapter()
            df = adapter.fetch_history(clean_sym, period=period, interval="1d", auto_adjust=True)  # type: ignore[attr-defined]
            if df is None or getattr(df, "empty", True) or "Close" not in df.columns:
                return ()

            by_date: Dict[str, Decimal] = {}
            for ts, row_val in df["Close"].items():
                if row_val is None:
                    continue
                try:
                    if row_val != row_val:  # NaN check
                        continue
                    dec_val = Decimal(str(float(row_val))).quantize(_FOUR_DP, rounding=ROUND_HALF_UP)
                except (InvalidOperation, ValueError, TypeError):
                    continue
                if dec_val <= Decimal("0"):
                    continue
                date_str = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)[:10]
                by_date[date_str] = dec_val

            series: List[Tuple[str, Decimal]] = [(d, by_date[d]) for d in sorted(by_date.keys())]
            result = tuple(series)
            if result:
                with self._lock:
                    self._cache[cache_key] = (now, result)
            return result
        except Exception as exc:
            log.warning("Failed to fetch benchmark/FX history for %s: %s", clean_sym, exc)
            return ()

    def fetch_adjusted_benchmark_series(
        self, ticker: str, period: str = "max"
    ) -> Tuple[Tuple[str, Decimal], ...]:
        """Fetch dividend/split-adjusted daily close series for a master fund ETF."""
        return self._fetch_close_series(ticker, period=period)

    def fetch_daily_fx_series(
        self, pair: str = "THB=X", period: str = "max"
    ) -> Tuple[Tuple[str, Decimal], ...]:
        """Fetch daily USD/THB FX rate series (e.g., pair='THB=X')."""
        return self._fetch_close_series(pair, period=period)
