"""Ports used by the stock screener."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Collection, Dict, Iterable, List, Optional, Protocol, Sequence

from core.equity_screener.buzz import ListedNow, Mentions
from core.equity_screener.models import AnnualHistory, DividendHistory, MarketData
from core.opportunity_finder.models import FundHeldStocks, ListedStock, PortfolioFit


class ScreenerDataError(RuntimeError):
    """A provider failed or returned data too incomplete to rank with."""


class ScreenerMarketPort(Protocol):
    def fetch_market_data(self) -> MarketData:
        """Today's listings and provider rankings. Raises ScreenerDataError when incomplete."""
        ...


class AnnualHistoryPort(Protocol):
    def fetch_histories(self, symbols: Iterable[str], as_of: date) -> Dict[str, AnnualHistory]:
        """Yearly accounts for the symbols the source knows. Raises ScreenerDataError when it cannot answer."""
        ...


class DividendHistoryPort(Protocol):
    def fetch_payments(self, symbols: Iterable[str], as_of: date) -> Dict[str, DividendHistory]:
        """Dividends paid, for the symbols that could be read now or not long ago."""
        ...


class ExchangeRatePort(Protocol):
    def fetch_usd_rates(self, currencies: Iterable[str]) -> Dict[str, Decimal]:
        """Dollar value of one unit of each currency; a currency without a current rate is left out."""
        ...


class ScreenerSnapshotPort(Protocol):
    def load_latest(self) -> Optional[Dict[str, Any]]: ...

    def save(self, snapshot: Dict[str, Any]) -> None: ...


class StockBuzzPort(Protocol):
    def fetch_mentions(self) -> List[Mentions]:
        """Posts per ticker over the last day, funds included. Raises ScreenerDataError when it cannot answer."""
        ...

    def fetch_listed(self, symbols: Sequence[str]) -> Dict[str, ListedNow]:
        """What each ticker is, with today's price. Raises ScreenerDataError when it cannot answer."""
        ...

    def fetch_trending(self) -> Optional[Collection[str]]:
        """Tickers looked up most now, None when that list could not be read."""
        ...


class ScreenedStocksPort(Protocol):
    def find(self, symbols: Iterable[str]) -> Dict[str, Dict[str, Any]]: ...


class PortfolioFitPort(Protocol):
    def evaluate_listed(self, stocks: Sequence[ListedStock], portfolio_id: str = "default") -> PortfolioFit: ...

    def fund_held(self, stocks: Sequence[ListedStock], portfolio_id: str = "default") -> FundHeldStocks:
        """Raises when the funds could not be read, so an empty answer always means none are held."""
        ...


class WatchlistItemsPort(Protocol):
    def load_watchlist(self, portfolio_id: str = "default") -> Any:
        """State whose `items` carry `symbol` and `source_refs`."""
        ...
