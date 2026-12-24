"""Pure domain models for mutual fund NAV history, performance, and risk metrics.

Architecture Layer: core/portfolio/ (Pure Domain — zero framework/adapter/I/O imports).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Optional, Tuple

NavHistoryStatus = Literal["OK", "STALE", "NO_DATA", "NOT_FOUND", "UNAVAILABLE"]
NavResolutionSource = Literal["EXACT", "PLAN_OVERRIDE", "BUILTIN_PVD"]
DividendPolicy = Literal["PAYING", "NON_PAYING", "UNKNOWN"]
ReturnBasis = Literal["TOTAL_RETURN", "NAV_PRICE_ONLY"]
DividendDataQuality = Literal["COMPLETE", "PARTIAL", "UNAVAILABLE"]
FxHedgingPolicy = Literal["HEDGED", "UNHEDGED", "VARIABLE", "UNKNOWN"]
DataQuality = Literal["FULL", "LIMITED", "INSUFFICIENT"]
CurrencySource = Literal["PROVIDER", "INFERRED", "DEFAULT"]
FundTimeframe = Literal["3M", "6M", "YTD", "1Y", "3Y", "5Y", "MAX"]
BenchmarkOverlayStatus = Literal["AVAILABLE", "UNAVAILABLE_NO_FX", "UNAVAILABLE_NO_DATA"]


@dataclass(frozen=True)
class FundNavHistory:
    """NAV history result carrying explicit status and resolution provenance."""

    status: NavHistoryStatus
    requested_symbol: str
    resolved_symbol: Optional[str] = None
    fund_id: Optional[str] = None
    resolution_source: Optional[NavResolutionSource] = None
    series: Tuple[Tuple[str, Decimal], ...] = ()
    fetched_at: Optional[str] = None


@dataclass(frozen=True)
class FundFacts:
    """Provider-published fund facts. ``None`` means the value could not be obtained."""

    dividend_policy: Optional[DividendPolicy] = None
    currency: Optional[str] = None
    fx_hedging: FxHedgingPolicy = "UNKNOWN"
    # False when the provider leaves the currency-risk label empty, which it does for funds without foreign assets
    has_currency_risk: Optional[bool] = None
    # (xd_date, cash per unit); an empty tuple means the provider confirmed no distributions.
    dividends: Optional[Tuple[Tuple[str, Decimal], ...]] = None
    # (calendar year, provider total return %), used only to cross-check completeness.
    annual_returns_pct: Tuple[Tuple[int, Decimal], ...] = ()
    category: Optional[str] = None
    # Thai regulator scale: 1 (money market) to 8 (alternative assets)
    risk_level: Optional[int] = None
    investment_strategy: Optional[str] = None


@dataclass(frozen=True)
class FundReturnSeries:
    """Series used for return/risk math, with the basis and dividend completeness it carries."""

    series: Tuple[Tuple[str, Decimal], ...]
    return_basis: ReturnBasis
    dividend_data_quality: DividendDataQuality
    removed_duplicate_dates: Tuple[str, ...] = ()
    mismatched_years: Tuple[int, ...] = ()


@dataclass(frozen=True)
class FundReturnMetrics:
    """Fixed-horizon trailing return percentages computed from the full return series."""

    return_1m_pct: Optional[Decimal] = None
    return_3m_pct: Optional[Decimal] = None
    return_6m_pct: Optional[Decimal] = None
    return_ytd_pct: Optional[Decimal] = None
    return_1y_pct: Optional[Decimal] = None
    cagr_3y_pct: Optional[Decimal] = None
    cagr_5y_pct: Optional[Decimal] = None
    since_inception_cagr_pct: Optional[Decimal] = None


@dataclass(frozen=True)
class FundRiskMetrics:
    """Risk metrics computed over the selected timeframe window before downsampling."""

    annualized_vol_pct: Optional[Decimal] = None
    max_drawdown_pct: Optional[Decimal] = None
    max_drawdown_peak_date: Optional[str] = None
    max_drawdown_trough_date: Optional[str] = None
    recovery_days: Optional[int] = None
    sharpe_proxy: Optional[Decimal] = None
    risk_free_rate_pct: Decimal = Decimal("2.0")


@dataclass(frozen=True)
class FundNavPoint:
    """Single point on a fund's NAV and underwater drawdown curve."""

    date: str
    nav: Decimal
    drawdown_pct: Decimal


@dataclass(frozen=True)
class FundPerformanceDomain:
    """Deterministic single-fund performance and risk summary."""

    symbol: str
    name_th: Optional[str]
    resolved_proxy_symbol: Optional[str]
    resolution_source: Optional[NavResolutionSource]
    latest_nav: Optional[Decimal]
    latest_nav_date: Optional[str]
    daily_percent_change: Optional[Decimal]
    currency: str
    currency_source: CurrencySource
    timeframe: FundTimeframe
    effective_start_date: Optional[str]
    effective_end_date: Optional[str]
    observations: int
    data_quality: DataQuality
    is_stale: bool
    fetched_at: Optional[str]
    return_basis: ReturnBasis
    dividend_data_quality: DividendDataQuality
    dividend_policy: DividendPolicy
    caveat_message_th: Optional[str]
    returns: FundReturnMetrics
    risk: FundRiskMetrics
    nav_series: Tuple[FundNavPoint, ...]


@dataclass(frozen=True)
class FundNormalizedPoint:
    """Single point on a Base-100 aligned multi-fund comparison series."""

    date: str
    values: Tuple[Tuple[str, Decimal], ...]


@dataclass(frozen=True)
class FundPairwiseCorrelation:
    """Weekly ISO-week Pearson correlation between two funds."""

    symbol_a: str
    symbol_b: str
    correlation: Optional[Decimal]
    common_weeks: int
    warning_th: Optional[str] = None


@dataclass(frozen=True)
class FundOverlapItem:
    """Underlying constituent holding held across two or more compared funds."""

    name: str
    ticker: Optional[str]
    weights_by_symbol: Tuple[Tuple[str, Decimal], ...]
    overlap_weight_pct: Decimal


@dataclass(frozen=True)
class FundCompareItemDomain:
    """Per-fund summary inside a multi-fund comparison response."""

    symbol: str
    status: NavHistoryStatus
    name_th: Optional[str]
    resolved_proxy_symbol: Optional[str]
    resolution_source: Optional[NavResolutionSource]
    currency: str
    is_stale: bool
    dividend_policy: DividendPolicy
    data_quality: DataQuality
    returns: FundReturnMetrics
    risk: FundRiskMetrics
    return_basis: ReturnBasis = "NAV_PRICE_ONLY"
    dividend_data_quality: DividendDataQuality = "UNAVAILABLE"
    caveat_message_th: Optional[str] = None
    master_fund_ticker: Optional[str] = None


@dataclass(frozen=True)
class FundCompareDomain:
    """Multi-fund comparison payload with aligned Base-100 series, correlations, and overlap."""

    timeframe: FundTimeframe
    correlation_window: FundTimeframe
    aligned_start_date: Optional[str]
    aligned_end_date: Optional[str]
    currency_warning_th: Optional[str]
    funds: Tuple[FundCompareItemDomain, ...]
    normalized_series: Tuple[FundNormalizedPoint, ...]
    correlations: Tuple[FundPairwiseCorrelation, ...]
    overlapping_holdings: Tuple[FundOverlapItem, ...]


@dataclass(frozen=True)
class FundBenchmarkPoint:
    """Aligned Base-100 point comparing a mutual fund against its master ETF."""

    date: str
    fund_base100: Decimal
    benchmark_base100: Decimal


@dataclass(frozen=True)
class MasterBenchmarkOverlayDomain:
    """Dividend-adjusted and FX-aligned master fund benchmark overlay result."""

    master_ticker: str
    master_name: Optional[str]
    status: BenchmarkOverlayStatus
    target_currency: str
    fx_converted: bool
    price_basis: Literal["DIVIDEND_ADJUSTED_CLOSE"]
    aligned_start_date: Optional[str]
    aligned_end_date: Optional[str]
    fund_window_return_pct: Optional[Decimal]
    benchmark_window_return_pct: Optional[Decimal]
    tracking_difference_pct: Optional[Decimal]
    note_th: str
    aligned_series: Tuple[FundBenchmarkPoint, ...]

