"""Value objects shared by the screener rules."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

FINANCIAL_SECTOR = "Financial Services"
UTILITIES_SECTOR = "Utilities"


@dataclass(frozen=True)
class UniverseMember:
    """One listing as the market data provider describes it today."""

    symbol: str
    name: str
    sector: str
    price: Optional[Decimal]
    market_cap: Optional[Decimal]
    avg_daily_volume: Optional[Decimal]
    reporting_currency: Optional[str] = None
    is_reit: bool = False
    is_asset_manager: bool = False
    has_earnings_date: bool = False
    next_earnings: Optional[date] = None
    trailing_pe: Optional[Decimal] = None
    dividend_yield_pct: Optional[Decimal] = None
    change_52w_pct: Optional[Decimal] = None
    avg_price_50d: Optional[Decimal] = None
    first_trade: Optional[date] = None

    @property
    def is_financial(self) -> bool:
        return self.sector == FINANCIAL_SECTOR

    @property
    def pays_dividends_from_profit(self) -> bool:
        """Utilities borrow to build regulated assets, so cash after investment is negative in a healthy one."""
        return self.is_financial or self.sector == UTILITIES_SECTOR

    @property
    def dollar_volume(self) -> Optional[Decimal]:
        if self.price is None or self.avg_daily_volume is None:
            return None
        return self.price * self.avg_daily_volume


@dataclass(frozen=True)
class AnnualRow:
    """One fiscal year of company accounts, all amounts in the same currency."""

    fiscal_end: date
    assets: Decimal
    net_income: Decimal
    operating_income: Optional[Decimal] = None
    revenue: Optional[Decimal] = None
    gross_profit: Optional[Decimal] = None
    equity: Optional[Decimal] = None
    operating_cash_flow: Optional[Decimal] = None
    capex: Optional[Decimal] = None
    dividends_paid: Optional[Decimal] = None


@dataclass(frozen=True)
class AnnualHistory:
    rows: Tuple[AnnualRow, ...]
    source: str  # "sec" or "yahoo"
    currency: Optional[str] = None  # of every row; None when the source does not say
    gross_is_derived: bool = False  # revenue less a cost line, which some companies fill with only a part of their costs
    latest_assets: Optional[Decimal] = None  # in dollars, from the newest report of any kind
    dividend_rows: Tuple[AnnualRow, ...] = ()  # second source's years for dividend cover, when these rows cannot give it
    profit_rows: Tuple[AnnualRow, ...] = ()  # the same for profit before interest and tax
    operating_is_adjusted: bool = False  # operating profit leaves out special charges, unlike the reported one
    is_new_filer: bool = False  # SEC has no yearly accounts under the company's present id


@dataclass(frozen=True)
class DividendPayment:
    """One cash payment per share in dollars, adjusted for later splits."""

    paid_on: date
    amount: Decimal


@dataclass(frozen=True)
class DividendHistory:
    payments: Tuple[DividendPayment, ...]
    fetched_on: date


@dataclass(frozen=True)
class MarketData:
    """Today's listings plus, for each provider-ranked factor, symbols from best to worst."""

    members: List[UniverseMember]
    factor_order: Dict[str, List[str]]


@dataclass
class RecipeResult:
    score: Decimal
    sector_percentile: Decimal
    rank: int = 0
    is_member: bool = False
    member_since: Optional[str] = None
    factors_used_pct: Decimal = Decimal("100")


@dataclass
class ScreenedStock:
    member: UniverseMember
    metrics: Dict[str, Decimal] = field(default_factory=dict)
    percentiles: Dict[str, Decimal] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)
    recipes: Dict[str, RecipeResult] = field(default_factory=dict)
    not_ranked: Dict[str, str] = field(default_factory=dict)  # recipe -> why it is left out
    fundamentals_source: Optional[str] = None
    accounts_currency: Optional[str] = None
    fiscal_end: Optional[date] = None
    latest_revenue: Optional[Decimal] = None  # of the year ending at fiscal_end, in accounts_currency
    latest_net_income: Optional[Decimal] = None
    years_used: int = 0


@dataclass(frozen=True)
class Membership:
    """Who is on a recipe's list and who left it lately, by symbol with an ISO date."""

    members: Dict[str, str] = field(default_factory=dict)
    dropped: Dict[str, str] = field(default_factory=dict)


@dataclass
class ScreenResult:
    stocks: List[ScreenedStock]
    excluded: Dict[str, int]
    factor_coverage: Dict[str, int]
    not_ranked: Dict[str, Dict[str, int]]
    membership: Dict[str, Membership]
