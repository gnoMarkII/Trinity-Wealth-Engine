"""Protocol ports and domain errors for Mutual Fund Performance use cases.

Architecture Layer: application/portfolio/ (Ports).
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Optional, Protocol, Tuple

from core.portfolio.fund_performance_models import FundFacts, FundNavHistory


class FundNotFoundError(Exception):
    """Raised when a mutual fund symbol cannot be resolved in the catalog."""


class FundDataUnavailableError(Exception):
    """Raised when the upstream fund data provider is unreachable with no cached fallback."""


class FundCompareValidationError(ValueError):
    """Raised when a compare request fails business validation (count, duplicates, same fund_id)."""


class FundPerformanceDataPort(Protocol):
    """Port for retrieving mutual fund catalog search, NAV history, names, and constituents."""

    def fetch_nav_history(self, symbol: str) -> FundNavHistory:
        """Fetch full NAV history with explicit status and resolution provenance."""
        ...

    def fetch_fund_facts(self, fund_id: str) -> FundFacts:
        """Fetch dividend policy, currency, hedging, and distributions (unknown parts are None)."""
        ...

    def get_fund_name(self, symbol: str) -> Optional[str]:
        """Look up full Thai/English display name for a fund symbol."""
        ...

    def search_funds(self, query: str, limit: int = 20) -> List[Dict[str, str]]:
        """Search mutual fund catalog by code or name."""
        ...

    def fetch_constituents(self, symbol: str) -> Optional[Any]:
        """Fetch look-through constituents for overlap comparison (fail-open)."""
        ...


class BenchmarkHistoryPort(Protocol):
    """Port for fetching dividend-adjusted master ETF prices and daily FX series."""

    def fetch_adjusted_benchmark_series(
        self, ticker: str, period: str = "max"
    ) -> Tuple[Tuple[str, Decimal], ...]:
        """Fetch sorted ascending (YYYY-MM-DD, Decimal_adj_close) series for an ETF."""
        ...

    def fetch_daily_fx_series(
        self, pair: str = "THB=X", period: str = "max"
    ) -> Tuple[Tuple[str, Decimal], ...]:
        """Fetch sorted ascending (YYYY-MM-DD, Decimal_fx_rate) series for daily FX."""
        ...

