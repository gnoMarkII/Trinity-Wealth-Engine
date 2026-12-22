"""Pydantic DTO schemas for Mutual Fund Performance & Risk API.

Architecture Layer: schemas/ (Shared DTO Contracts).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

FundTimeframeLiteral = Literal["3M", "6M", "YTD", "1Y", "3Y", "5Y", "MAX"]
NavResolutionSourceLiteral = Literal["EXACT", "PLAN_OVERRIDE", "BUILTIN_PVD"]
DividendPolicyLiteral = Literal["PAYING", "NON_PAYING", "UNKNOWN"]
ReturnBasisLiteral = Literal["TOTAL_RETURN", "NAV_PRICE_ONLY"]
DividendDataQualityLiteral = Literal["COMPLETE", "PARTIAL", "UNAVAILABLE"]
DataQualityLiteral = Literal["FULL", "LIMITED", "INSUFFICIENT"]
CurrencySourceLiteral = Literal["PROVIDER", "INFERRED", "DEFAULT"]


class FundReturnMetricsDTO(BaseModel):
    """Fixed-horizon trailing return percentages computed on the full return series (see return_basis)."""

    return_1m_pct: Optional[float] = Field(default=None, description="1-month return (%)")
    return_3m_pct: Optional[float] = Field(default=None, description="3-month return (%)")
    return_6m_pct: Optional[float] = Field(default=None, description="6-month return (%)")
    return_ytd_pct: Optional[float] = Field(default=None, description="Year-to-date return (%)")
    return_1y_pct: Optional[float] = Field(default=None, description="1-year return (%)")
    cagr_3y_pct: Optional[float] = Field(default=None, description="3-year annualized return CAGR (%)")
    cagr_5y_pct: Optional[float] = Field(default=None, description="5-year annualized return CAGR (%)")
    since_inception_cagr_pct: Optional[float] = Field(
        default=None, description="Since-inception CAGR (%) when span >= 365 days"
    )


class FundRiskMetricsDTO(BaseModel):
    """Risk metrics calculated over the selected timeframe window."""

    annualized_vol_pct: Optional[float] = Field(default=None, description="Annualized volatility (%)")
    max_drawdown_pct: Optional[float] = Field(default=None, description="Maximum peak-to-trough drawdown (%)")
    max_drawdown_peak_date: Optional[str] = Field(default=None, description="Peak date before max drawdown")
    max_drawdown_trough_date: Optional[str] = Field(default=None, description="Trough date of max drawdown")
    recovery_days: Optional[int] = Field(
        default=None, description="Calendar days from trough to recover prior peak (null if unrecovered)"
    )
    sharpe_proxy: Optional[float] = Field(
        default=None, description="Annualized return minus risk-free rate divided by annualized volatility"
    )
    risk_free_rate_pct: float = Field(default=2.0, description="Assumed risk-free rate (%) used for Sharpe proxy")


class FundNavPointDTO(BaseModel):
    """Single downsampled point on the fund NAV and underwater drawdown curve."""

    date: str = Field(description="Date (YYYY-MM-DD)")
    nav: float = Field(description="NAV per unit")
    drawdown_pct: float = Field(description="Drawdown from running peak (%), on the return_basis series")


BenchmarkOverlayStatusLiteral = Literal["AVAILABLE", "UNAVAILABLE_NO_FX", "UNAVAILABLE_NO_DATA"]


class FundBenchmarkPointDTO(BaseModel):
    """Aligned Base-100 point comparing a Thai mutual fund against its master ETF."""

    date: str
    fund_base100: float
    benchmark_base100: float


class MasterBenchmarkOverlayDTO(BaseModel):
    """Dividend-adjusted master fund overlay (USD for hedged funds, else converted to fund currency)."""

    master_ticker: str
    master_name: Optional[str] = None
    status: BenchmarkOverlayStatusLiteral
    target_currency: str = "THB"
    fx_converted: bool = False
    price_basis: Literal["DIVIDEND_ADJUSTED_CLOSE"] = "DIVIDEND_ADJUSTED_CLOSE"
    aligned_start_date: Optional[str] = None
    aligned_end_date: Optional[str] = None
    fund_window_return_pct: Optional[float] = None
    benchmark_window_return_pct: Optional[float] = None
    tracking_difference_pct: Optional[float] = None
    note_th: str = ""
    aligned_series: list[FundBenchmarkPointDTO] = Field(default_factory=list)


class FundPerformanceDTO(BaseModel):
    """Complete single-fund performance, risk, provenance, and chart payload."""

    symbol: str = Field(description="Requested fund or PVD symbol")
    name_th: Optional[str] = Field(default=None, description="Full Thai/English display name")
    resolved_proxy_symbol: Optional[str] = Field(
        default=None, description="Underlying proxy fund symbol when resolved via PVD mapping"
    )
    resolution_source: Optional[NavResolutionSourceLiteral] = Field(
        default=None, description="How the symbol was resolved (EXACT, PLAN_OVERRIDE, BUILTIN_PVD)"
    )
    latest_nav: Optional[float] = Field(default=None, description="Latest NAV per unit from history series")
    latest_nav_date: Optional[str] = Field(default=None, description="Date of latest NAV (YYYY-MM-DD)")
    daily_percent_change: Optional[float] = Field(
        default=None, description="Daily percent change derived from the last two NAV points"
    )
    currency: str = Field(default="THB", description="Fund share-class currency")
    currency_source: CurrencySourceLiteral = Field(default="DEFAULT", description="Where the currency came from")
    timeframe: FundTimeframeLiteral = Field(default="3Y", description="Selected timeframe for risk metrics and chart")
    effective_start_date: Optional[str] = Field(default=None, description="First NAV date in selected timeframe")
    effective_end_date: Optional[str] = Field(default=None, description="Last NAV date in selected timeframe")
    observations: int = Field(default=0, description="Number of NAV observations in selected timeframe")
    data_quality: DataQualityLiteral = Field(default="INSUFFICIENT", description="Data coverage quality level")
    is_stale: bool = Field(default=False, description="True if served from expired cache during upstream failure")
    fetched_at: Optional[str] = Field(default=None, description="ISO UTC timestamp of cached/fetched history")
    return_basis: ReturnBasisLiteral = Field(
        default="NAV_PRICE_ONLY", description="Whether returns and risk include reinvested cash dividends"
    )
    dividend_data_quality: DividendDataQualityLiteral = Field(
        default="UNAVAILABLE", description="Completeness of the dividend history behind the returns"
    )
    dividend_policy: DividendPolicyLiteral = Field(
        default="UNKNOWN", description="Dividend distribution policy classification"
    )
    caveat_message_th: Optional[str] = Field(default=None, description="Thai disclaimer message if applicable")
    is_held_in_portfolio: Optional[bool] = Field(
        default=None, description="True if requested symbol is held in portfolio_id (null when omitted)"
    )
    portfolio_weight_pct: Optional[float] = Field(
        default=None, description="Holding weight (%) in portfolio_id (null when omitted or not held)"
    )
    returns: FundReturnMetricsDTO = Field(default_factory=FundReturnMetricsDTO)
    risk: FundRiskMetricsDTO = Field(default_factory=FundRiskMetricsDTO)
    nav_series: list[FundNavPointDTO] = Field(default_factory=list)
    benchmark_overlay: Optional[MasterBenchmarkOverlayDTO] = None


NavHistoryStatusLiteral = Literal["OK", "STALE", "NO_DATA", "NOT_FOUND", "UNAVAILABLE"]


class FundSearchItemDTO(BaseModel):
    """Search result item from the Thai mutual fund catalog."""

    symbol: str = Field(description="Fund short code / symbol")
    name: str = Field(description="Thai/English display name")
    fund_id: str = Field(description="Provider fund ID")


class FundCompareRequestDTO(BaseModel):
    """Request payload for comparing 2-4 Thai mutual funds or PVD symbols."""

    symbols: list[str] = Field(min_length=2, max_length=4, description="2 to 4 unique fund symbols")
    timeframe: FundTimeframeLiteral = Field(default="3Y", description="Comparison window timeframe")
    portfolio_id: Optional[str] = Field(default=None, description="Optional portfolio ID for PVD proxy overrides")


class FundCompareSeriesPointDTO(BaseModel):
    """Single point on an aligned Base-100 multi-fund comparison series."""

    date: str = Field(description="Date (YYYY-MM-DD)")
    values: dict[str, float] = Field(default_factory=dict, description="Base-100 value per fund symbol")


class FundCompareItemDTO(BaseModel):
    """Per-fund summary inside a multi-fund comparison response."""

    symbol: str
    status: NavHistoryStatusLiteral
    name_th: Optional[str] = None
    resolved_proxy_symbol: Optional[str] = None
    resolution_source: Optional[NavResolutionSourceLiteral] = None
    currency: str = "THB"
    is_stale: bool = False
    dividend_policy: DividendPolicyLiteral = "UNKNOWN"
    return_basis: ReturnBasisLiteral = "NAV_PRICE_ONLY"
    dividend_data_quality: DividendDataQualityLiteral = "UNAVAILABLE"
    caveat_message_th: Optional[str] = None
    data_quality: DataQualityLiteral = "INSUFFICIENT"
    returns: FundReturnMetricsDTO = Field(default_factory=FundReturnMetricsDTO)
    risk: FundRiskMetricsDTO = Field(default_factory=FundRiskMetricsDTO)
    master_fund_ticker: Optional[str] = None


class FundPairwiseCorrelationDTO(BaseModel):
    """ISO-week Pearson correlation between a pair of funds."""

    symbol_a: str
    symbol_b: str
    correlation: Optional[float] = None
    common_weeks: int = 0
    warning_th: Optional[str] = None


class FundOverlapItemDTO(BaseModel):
    """Constituent holding held across 2+ compared funds."""

    name: str
    ticker: Optional[str] = None
    weights_by_symbol: dict[str, float] = Field(default_factory=dict)
    overlap_weight_pct: float = 0.0


class FundCompareResponseDTO(BaseModel):
    """Multi-fund comparison payload with aligned Base-100 chart, weekly correlations, and overlaps."""

    timeframe: FundTimeframeLiteral
    correlation_window: FundTimeframeLiteral
    aligned_start_date: Optional[str] = None
    aligned_end_date: Optional[str] = None
    currency_warning_th: Optional[str] = None
    funds: list[FundCompareItemDTO] = Field(default_factory=list)
    normalized_series: list[FundCompareSeriesPointDTO] = Field(default_factory=list)
    correlations: list[FundPairwiseCorrelationDTO] = Field(default_factory=list)
    overlapping_holdings: list[FundOverlapItemDTO] = Field(default_factory=list)

