"""Protocol Ports for Opportunity Finder Application Boundary.

Architecture Layer: application/portfolio/ (Ports)
Defines abstract typed protocols for snapshot retrieval, candidate discovery,
macro alignment, confirmed investment principles, and watchlist tracking.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Protocol

from core.equity_analytics.analysis_view import AnalysisView
from core.portfolio.stock_cap import DEFAULT_STOCK_CAP, StockCap, resolve_stock_cap

log = logging.getLogger(__name__)


class PortfolioSnapshotReaderPort(Protocol):
    """Port for retrieving consistent portfolio holdings, cash balances, and NAV."""
    def get_current_portfolio_state(self, refresh_prices: bool = False, portfolio_id: str = "default") -> Any:
        ...


class FundConstituentsReaderPort(Protocol):
    """Port for fetching mutual fund constituents and look-through metadata."""
    def fetch_constituents(self, symbol: str) -> Optional[Any]:
        ...


class EquityResearchReaderPort(Protocol):
    """Port for discovering and retrieving quantitative equity analysis sidecars."""
    def get_all_equity_sidecars(self) -> Dict[str, AnalysisView]:
        ...


class ConfirmedPolicyReaderPort(Protocol):
    """Port for reading confirmed Investor Axis constraints and Applied Bucket Policies."""
    def get_confirmed_investment_axis(self, portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
        ...

    def get_applied_bucket_policy(self, portfolio_id: str = "default") -> List[Dict[str, Any]]:
        ...


def read_stock_cap(policy_reader: Optional[ConfirmedPolicyReaderPort], portfolio_id: str) -> StockCap:
    """The single-stock cap in force now; the system default when no confirmed rules can be read."""
    if policy_reader is None:
        return DEFAULT_STOCK_CAP
    try:
        return resolve_stock_cap(policy_reader.get_confirmed_investment_axis(portfolio_id=portfolio_id))
    except Exception as e:
        log.warning("Could not read the investor's rules for '%s', using the default stock cap: %s", portfolio_id, e)
        return DEFAULT_STOCK_CAP


class MacroSnapshotReaderPort(Protocol):
    """Port for retrieving latest Macro Strategy and Sector Rotation analysis."""
    def get_latest_macro_strategy(self) -> Optional[Any]:
        ...

    def get_latest_sector_rotation(self) -> Optional[Any]:
        ...


class WatchlistReaderPort(Protocol):
    """Port for retrieving confirmed watchlist items for the portfolio."""
    def load_watchlist(self, portfolio_id: str = "default") -> Any:
        ...
