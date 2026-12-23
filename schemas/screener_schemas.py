"""Transport DTOs for the stock screener (/api/screener)."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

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
    metrics: Dict[str, Optional[float]]
    flags: List[str]
    price: Optional[float] = None
    market_cap: Optional[float] = None
    trailing_pe: Optional[float] = None
    price_to_book: Optional[float] = None
    dividend_yield_pct: Optional[float] = None
    reporting_currency: Optional[str] = None
    next_earnings: Optional[str] = None
    fundamentals_source: Optional[Literal["sec", "yahoo"]] = None
    fiscal_end: Optional[str] = None
    years_used: int = 0


class ScreenerRankingDTO(BaseModel):
    status: Literal["ready", "building"]
    recipe: RecipeName
    recipe_version: str
    returns_proven: bool = Field(default=False, description="False until the recipe passes the survivorship-free backtest")
    as_of: Optional[str] = None
    built_at: Optional[str] = None
    refreshing: bool = False
    refresh_error: Optional[str] = None
    sectors: List[str] = Field(default_factory=list)
    universe_size: int = 0
    ranked_count: int = 0
    excluded: Dict[str, int] = Field(default_factory=dict)
    not_ranked: Dict[str, int] = Field(default_factory=dict)
    dropped: Dict[str, str] = Field(default_factory=dict, description="Symbols that left the list in the last 30 days, with the date")
    stocks: List[ScreenerStockDTO] = Field(default_factory=list)


class ScreenerRefreshDTO(BaseModel):
    started: bool = Field(description="False when a refresh was already running")
