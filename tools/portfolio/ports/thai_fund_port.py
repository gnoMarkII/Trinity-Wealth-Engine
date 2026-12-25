from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Optional, Dict, List, Tuple
from pydantic import BaseModel, Field

from core.portfolio.fund_performance_models import FundFacts, FundNavHistory


class FundNavData(BaseModel):
    """Normalized NAV data for a mutual fund."""
    symbol: str = Field(description="Fund ticker / short code, e.g. 'PRINCIPAL VNEQ-A'")
    nav: float = Field(description="Net Asset Value per unit")
    nav_date: str = Field(description="Date of the NAV (YYYY-MM-DD)")
    percent_change: Optional[float] = Field(default=None, description="Daily NAV change percentage")
    currency: str = Field(default="THB", description="Currency of the NAV")
    name_th: Optional[str] = Field(default=None, description="Full Thai or display name of the mutual fund")


class FundHoldingItem(BaseModel):
    """Individual holding item within a fund's portfolio."""
    name: str = Field(description="Holding security or asset name")
    percent: Decimal = Field(description="Weight percentage in the fund (0-100)")
    ticker: Optional[str] = Field(default=None, description="Resolved stock ticker symbol if available")
    asset_type: str = Field(default="EQUITY", description="Asset type classification (EQUITY, CASH, BOND, etc.)")


class FundSectorItem(BaseModel):
    """Sector allocation breakdown item within a fund."""
    sector_name_th: str = Field(description="Original sector name in Thai or report currency")
    sector_name_en: str = Field(description="Mapped GICS English sector name")
    percent: Decimal = Field(description="Weight percentage in the fund (0-100)")


class FundConstituentsData(BaseModel):
    """Detailed look-through constituent breakdown of a mutual fund."""
    fund_id: str = Field(description="Internal or provider fund ID")
    symbol: str = Field(description="Fund symbol / short code")
    as_of_date: str = Field(description="Portfolio date (YYYY-MM-DD)")
    master_fund_name: Optional[str] = Field(default=None, description="Underlying master fund name if feeder fund")
    master_fund_ticker: Optional[str] = Field(default=None, description="Master fund ticker (e.g. IVV, JEPQ) if identified")
    master_price_symbol: Optional[str] = Field(default=None, description="Yahoo price symbol of the master fund, if any")
    top_holdings: List[FundHoldingItem] = Field(default_factory=list, description="Top holdings in the fund")
    sector_breakdown: List[FundSectorItem] = Field(default_factory=list, description="Sector breakdown")
    asset_allocation: Dict[str, Decimal] = Field(default_factory=dict, description="Asset class allocation weights")
    is_curated: bool = Field(default=False, description="True if constituents originate from curated master catalog")
    fetched_at: Optional[str] = Field(default=None, description="ISO timestamp of when data was fetched")


class ThaiFundPricePort(ABC):
    """Port interface for Thai mutual fund prices and fund directory lookups."""

    @abstractmethod
    def has_fund(self, symbol: str) -> bool:
        """Check if fund symbol exists in the fund catalog."""
        ...

    @abstractmethod
    def fetch_nav(self, symbol: str) -> Optional[FundNavData]:
        """Fetch the latest NAV data for a given Thai mutual fund symbol."""
        ...

    @abstractmethod
    def refresh_catalog(self, force: bool = False) -> int:
        """Refresh the fund catalog index. Returns number of funds indexed."""
        ...

    @abstractmethod
    def fetch_historical_nav(self, symbol: str, target_date: str) -> Optional[float]:
        """Fetch historical NAV for a fund on a specific date (YYYY-MM-DD)."""
        ...

    def fetch_constituents(self, symbol: str) -> Optional[FundConstituentsData]:
        """Fetch constituent holdings, sector breakdown, and asset allocation for a fund."""
        return None

    def get_fund_name(self, symbol: str) -> Optional[str]:
        """Look up full display/Thai name for a mutual fund symbol."""
        return None

    def search_funds(self, query: str, limit: int = 20) -> List[Dict[str, str]]:
        """Search mutual fund catalog by code or name. Returns list of {symbol, name, fund_id}."""
        return []

    def fetch_nav_series(self, symbol: str, lookback_days: int = 756) -> List[Tuple[str, Decimal]]:
        """Fetch sorted ascending (YYYY-MM-DD, Decimal_nav) history series for a fund."""
        return []

    def fetch_nav_history(self, symbol: str, *, refresh: bool = False) -> FundNavHistory:
        """Fetch full NAV history with explicit status and resolution provenance.

        Args:
            refresh: Ask the provider even when a copy less than a day old is at hand.
        """
        return FundNavHistory(status="NOT_FOUND", requested_symbol=symbol)

    def fetch_fund_facts(self, fund_id: str) -> FundFacts:
        """Fetch provider-published dividend policy, currency, hedging, and distributions."""
        return FundFacts()

