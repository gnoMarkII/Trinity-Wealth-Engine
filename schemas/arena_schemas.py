"""Transport DTOs for the simulated stock league (/api/arena). All money is simulated."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

SeasonStatus = Literal["active", "finished", "stopped"]
ContestantKind = Literal["formula", "monkey", "benchmark"]


class ArenaNextStartDTO(BaseModel):
    practice: date = Field(description="First day of a practice season started now")
    season: date = Field(description="First day of a real season started now")


class ArenaSeasonDTO(BaseModel):
    id: int
    status: SeasonStatus
    practice: bool = Field(description="A rehearsal whose result does not count")
    start_cash: float
    round_count: int
    rounds_finished: int
    rounds_to_rank: int = Field(description="Finished rounds needed before the ranking says anything")
    too_early: bool
    random_books: int
    picks: int
    per_sector: int
    cost_pct: float = Field(description="Cost of each side of a trade, in percent")
    half_at_pct: float = Field(description="Fall from the peak at which half is sold")
    cash_at_pct: float = Field(description="Fall from the peak at which all is sold")
    created_at: datetime
    last_run_at: Optional[datetime] = Field(default=None, description="Last visit of the scheduled job; null when it has never run")
    last_error: Optional[str] = None
    booked_to: Optional[date] = None
    next_round_on: Optional[date] = None


class ArenaRoundDTO(BaseModel):
    number: int
    month: str
    fill_on: date
    list_as_of: date
    champion: Optional[str] = Field(default=None, description="Contestant that beat the index by most in a finished round")


class ArenaStandingDTO(BaseModel):
    id: str
    name: str
    kind: ContestantKind
    place: Optional[int] = Field(default=None, description="Null for benchmarks")
    value: float
    gain_pct: float
    excess_pct: Optional[float] = Field(default=None, description="Gain above the index, in percentage points; null for the index")
    round_gain_pct: Optional[float] = None
    worst_fall_pct: float
    beats_random_pct: Optional[float] = Field(default=None, description="Share of the random books that did worse")
    costs: float
    cash_pct: float
    rounds_won: int
    behind_monkey: bool


class ArenaChartDTO(BaseModel):
    days: List[date]
    lines: Dict[str, List[float]] = Field(description="Gain in percent since the start, by contestant")
    random: Dict[Literal["low", "middle", "high"], List[float]] = Field(
        description="10th, 50th and 90th percentile of the random books"
    )


class ArenaHaltedDTO(BaseModel):
    symbol: str
    name: str
    last_price: float
    missing_sessions: int
    settling: bool = Field(description="A price was confirmed and will be used at the next session")


class ArenaOverviewDTO(BaseModel):
    enabled: bool
    season: Optional[ArenaSeasonDTO] = None
    next_start: ArenaNextStartDTO
    rounds: List[ArenaRoundDTO]
    standings: List[ArenaStandingDTO]
    chart: Optional[ArenaChartDTO] = None
    halted: List[ArenaHaltedDTO]


class ArenaHoldingDTO(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    shares: float
    price: float
    value: float
    weight_pct: float
    missing_sessions: int
    reason: str


class ArenaOrderDTO(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    weight_pct: float
    reason: str


class ArenaTradeDTO(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    day: date
    side: Literal["buy", "sell"]
    why: Literal["rebalance", "drawdown", "settlement"]
    shares: float
    price: float
    cost: float


class ArenaContestantDTO(BaseModel):
    id: str
    name: str
    kind: ContestantKind
    value: float
    cash: float
    dividends: float
    costs: float
    stop_level_pct: Optional[float] = Field(default=None, description="Loss limit that was reached this round")
    stop_sold_all: bool
    holdings: List[ArenaHoldingDTO]
    ordered: List[ArenaOrderDTO] = Field(description="Chosen but not bought yet")
    trades: List[ArenaTradeDTO] = Field(description="Newest first")


class ArenaStartRequest(BaseModel):
    practice: bool = False


class ArenaStartedDTO(BaseModel):
    season_id: int
    practice: bool
    first_month: str


class ArenaSettlementRequest(BaseModel):
    symbol: str = Field(pattern=r"^[A-Z0-9.\-]{1,12}$")
    price: Decimal = Field(ge=0, max_digits=16, decimal_places=4, description="US dollars a share; zero when it became worthless")
    source: str = Field(min_length=3, max_length=300, description="Where the price was announced")


class ArenaSettlementDTO(BaseModel):
    symbol: str
    effective_on: date
