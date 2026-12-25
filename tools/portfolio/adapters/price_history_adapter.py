"""Daily closing prices: Yahoo for listed assets, gold and USD/THB; Finnomena for Thai funds."""
from __future__ import annotations

from decimal import Decimal

import yfinance as yf

from core.data_health import watched
from core.retry import with_retry
from tools.portfolio.adapters.price_yfinance_adapter import _USDTHB_TICKER, _yf_symbol
from tools.portfolio.domain.history_rebuild import PriceHistory
from tools.portfolio.ports.price_history_port import PriceHistoryPort
from tools.portfolio.ports.thai_fund_port import ThaiFundPricePort

_GOLD_TICKER = "GC=F"


class PriceHistoryAdapter(PriceHistoryPort):
    def __init__(self, fund_provider: ThaiFundPricePort) -> None:
        self._funds = fund_provider

    def fetch_closes(self, symbol: str, currency: str, start: str) -> PriceHistory:
        if currency == "THB" and self._funds.has_fund(symbol):
            # NAVs come out at any hour, so a copy read earlier today may be missing the latest one
            history = self._funds.fetch_nav_history(symbol, refresh=True)
            if history.status != "OK" or not history.series:
                raise ValueError(f"no NAV history for {symbol} ({history.status})")
            return PriceHistory("Fund", history.series)
        ticker = _yf_symbol(symbol, currency)
        closes, splits = self._yahoo(ticker, start)
        return PriceHistory("Gold" if ticker == _GOLD_TICKER else "Stock", closes, splits)

    def fetch_usd_thb(self, start: str) -> tuple[tuple[str, Decimal], ...]:
        return self._yahoo(_USDTHB_TICKER, start)[0]

    @staticmethod
    @watched("portfolio.price_history", item="ticker")
    def _yahoo(ticker: str, start: str) -> tuple[tuple[tuple[str, Decimal], ...], tuple[tuple[str, Decimal], ...]]:
        frame = with_retry(lambda: yf.Ticker(ticker).history(start=start, auto_adjust=False, actions=True))
        if frame is None or frame.empty:
            raise ValueError(f"no price history for {ticker}")
        closes = tuple(
            (day.date().isoformat(), Decimal(str(round(float(close), 4))))
            for day, close in frame["Close"].items()
            if close == close and close > 0
        )
        splits = tuple(
            (day.date().isoformat(), Decimal(str(ratio))) for day, ratio in frame["Stock Splits"].items() if ratio
        )
        return closes, splits
