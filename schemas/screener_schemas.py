"""Transport DTOs for the stock screener (/api/screener)."""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

RecipeName = Literal["quality", "value", "growth", "dividend"]


class ScreenerFactorDTO(BaseModel):
    name: str
    weight: int = Field(description="Share of the recipe in percent")
    percentile: Optional[float] = Field(default=None, description="0-100 within the sector, 100 is best; null when unknown")


class ScreenerStockDTO(BaseModel):
    symbol: str
    name: str
    sector: str
    rank: int
    score: float
    sector_percentile: float
    is_member: bool = Field(description="On the recipe's list: enters in the top 20% of its sector, leaves below the top 35%")
    member_since: Optional[str] = None
    factors_used_pct: float = Field(description="Share of the recipe weight that had data")
    factors: List[ScreenerFactorDTO]
    quality_score: Optional[float] = Field(default=None, description="Quality recipe score, 100 is best in the sector")
    cheapness_score: Optional[float] = Field(default=None, description="Value recipe score, 100 is cheapest in the sector")
    metrics: Dict[str, Optional[float]]
    flags: List[str]
    price: Optional[float] = None
    market_cap: Optional[float] = None
    trailing_pe: Optional[float] = None
    dividend_yield_pct: Optional[float] = None
    reporting_currency: Optional[str] = None
    next_earnings: Optional[str] = None
    fundamentals_source: Optional[Literal["sec", "yahoo"]] = None
    fiscal_end: Optional[str] = None
    years_used: int = 0
    tracking_ref: str = Field(description="Store with a watchlist item so later changes can be told apart from today's state")


class ScreenerRankingDTO(BaseModel):
    status: Literal["ready", "building"]
    recipe: RecipeName
    recipe_version: str
    returns_proven: bool = Field(default=False, description="False until the recipe passes the survivorship-free backtest")
    as_of: Optional[str] = None
    built_at: Optional[str] = None
    dividend_growth_as_of: Optional[str] = Field(
        default=None, description="Date of the dividends paid; earlier than as_of when some are saved ones, None while the recipe is paused"
    )
    refreshing: bool = False
    refresh_error: Optional[str] = None
    sectors: List[str] = Field(default_factory=list)
    universe_size: int = 0
    ranked_count: int = 0
    excluded: Dict[str, int] = Field(default_factory=dict)
    not_ranked: Dict[str, int] = Field(default_factory=dict)
    dropped: Dict[str, str] = Field(default_factory=dict, description="Symbols that left the list in the last 30 days, with the date")
    stocks: List[ScreenerStockDTO] = Field(default_factory=list)


class TalkedAboutStockDTO(BaseModel):
    rank: int
    symbol: str
    name: str
    mentions: int = Field(description="Reddit posts and comments that name it over the last 24 hours, share classes together")
    mentions_day_before: Optional[int] = Field(default=None, description="The 24 hours before that; null when it was not on the list")
    is_rising: bool = Field(description="At least 10 mentions and twice the day before")
    is_trending: bool = Field(description="Also among the tickers looked up most on Yahoo Finance")
    price: Optional[float] = None
    change_pct: Optional[float] = Field(default=None, description="Price change of the latest trading day")
    in_screener: bool
    on_lists: List[RecipeName] = Field(description="Recipes that have the stock on their list")


class StockBuzzDTO(BaseModel):
    updated_at: str
    is_old: bool = Field(description="The latest update failed, so this is an earlier answer")
    trending_known: bool
    stocks: List[TalkedAboutStockDTO] = Field(description="The 50 stocks talked about most; funds are left out")
    doubtful: List[TalkedAboutStockDTO] = Field(description="Tickers that are also common words, so the count means little")


class FundStockLeftOutDTO(BaseModel):
    symbol: str
    name: str
    through_funds: List[str]
    reason: str = Field(description="Rule of the recipe, or outside_universe when the stock is not among those compared")


class FundHeldRankingDTO(ScreenerRankingDTO):
    has_funds: bool = True
    funds_read_pct: Optional[float] = Field(default=None, description="Share of fund money whose fund data could be fetched")
    fund_holdings_known_pct: Optional[float] = Field(default=None, description="Share of fund money whose stocks are disclosed")
    left_out: List[FundStockLeftOutDTO] = Field(default_factory=list, description="Held through funds but not in this ranking")


class ScreenerRefreshDTO(BaseModel):
    started: bool = Field(description="False when a refresh was already running")


class StockFitDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    symbol: str
    policy_fit: Literal["pass", "fail", "needs_review"] = Field(description="Only names and sectors in the investor's rules are checked")
    policy_reasons: List[str]
    capacity_status: Literal["available", "constrained", "unknown", "not_applicable"]
    issuer_room_thb: Optional[float] = Field(default=None, description="Room under the single-stock cap; at most this much")
    sector_room_thb: Optional[float] = Field(default=None, description="Room under the sector cap")
    direct_value_thb: float
    indirect_value_thb: float = Field(description="Held through funds; at least this much, because funds disclose only main holdings")
    weight_pct: float
    through_funds: List[str]


class PortfolioFitDTO(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    portfolio_id: str
    has_confirmed_policy: bool
    written_exclusions: List[str] = Field(description="Exclusions in the investor's own words, for the reader to judge")
    fund_holdings_known_pct: Optional[float] = Field(default=None, description="Share of fund money whose stocks are disclosed")
    single_stock_cap_pct: float
    cap_is_investors_own: bool = Field(description="True when the investor wrote this limit; false for the system default")
    sector_cap_pct: float
    stocks: List[StockFitDTO]


class WatchlistChangeDTO(BaseModel):
    symbol: str
    status: Literal["on_list", "off_list", "left_list", "not_ranked", "not_compared", "recipe_changed"]
    needs_attention: bool
    recipe: RecipeName
    picked_on: str
    picked_rank: int
    rank: Optional[int] = None
    reason: Optional[str] = Field(default=None, description="Rule of the recipe that leaves the stock out now")
    new_warnings: List[str] = Field(description="Warnings that were not there when it was picked")


class WatchlistChangesDTO(BaseModel):
    status: Literal["ready", "building"]
    as_of: Optional[str] = None
    refreshing: bool = Field(default=False, description="A newer ranking is being built; ask again")
    stocks: List[WatchlistChangeDTO] = Field(description="Only stocks that were added from a ranking")


class FigureCheckDTO(BaseModel):
    name: Literal["revenue", "net_income"]
    used: Optional[float] = None
    filed: Optional[float] = None
    gap_pct: Optional[float] = None
    matches: Optional[bool] = Field(default=None, description="Within 5%; null when the two cannot be compared")


class LatestQuarterDTO(BaseModel):
    end: date
    revenue: Optional[float] = None
    net_income: Optional[float] = None
    revenue_change_pct: Optional[float] = Field(default=None, description="Against the same quarter a year before")
    net_income_change_pct: Optional[float] = None


class AccountsCheckDTO(BaseModel):
    symbol: str
    status: Literal["matches", "differs", "not_comparable", "no_sec_data"]
    fiscal_end: Optional[str] = Field(default=None, description="Fiscal year the rank used")
    used_source: Optional[Literal["sec", "yahoo"]] = None
    is_financial: bool
    newer_fiscal_end: Optional[date] = Field(default=None, description="A later fiscal year is filed but not in the rank yet")
    figures: List[FigureCheckDTO]
    latest_quarter: Optional[LatestQuarterDTO] = None
