"""Transport DTOs for the simulated stock league (/api/arena). All money is simulated."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

SeasonStatus = Literal["active", "finished", "stopped"]
ContestantKind = Literal["ai", "formula", "monkey", "benchmark"]

AiStatus = Literal["debated", "undebated", "kept"]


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
    picks: int = Field(description="Stocks of the formulas, the monkey and the random books")
    per_sector: int
    min_picks: int = Field(description="Fewest stocks of an AI contestant")
    max_picks: int
    shortlist: int = Field(description="Length of the own list each AI makes its portfolio from")
    max_borrowed: int = Field(description="Stocks an AI may take over from others after the debate")
    max_weight_pct: float
    max_sector_pct: float
    ai_model: Optional[str] = Field(default=None, description="Model asked all season; null for a season without AI")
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


class ArenaPlayerDTO(BaseModel):
    id: str
    name: str
    kind: ContestantKind


class ArenaRivalsDTO(BaseModel):
    """The same idea with AI and as a formula, over the finished rounds."""

    ai: str
    formula: str
    won: int = Field(description="Rounds in which the AI did better")
    lost: int
    drawn: int


class ArenaGuessDTO(BaseModel):
    champion: str
    below_monkey: Optional[str] = Field(default=None, description="Null: nobody does worse than the monkey")


class ArenaGuessRoundDTO(BaseModel):
    number: int
    closes_at: datetime
    mine: Optional[ArenaGuessDTO] = None


class ArenaGuessResultDTO(ArenaGuessDTO):
    number: int
    who: Literal["you", "monkey"]
    champion_right: bool
    below_right: bool


class ArenaGuessingDTO(BaseModel):
    round: Optional[ArenaGuessRoundDTO] = Field(default=None, description="The round that can be guessed now")
    history: List[ArenaGuessResultDTO]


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
    players: List[ArenaPlayerDTO] = Field(description="Everybody except the benchmarks")
    rivals: List[ArenaRivalsDTO]
    guessing: Optional[ArenaGuessingDTO] = None
    standings: List[ArenaStandingDTO]
    chart: Optional[ArenaChartDTO] = None
    halted: List[ArenaHaltedDTO]


class ArenaCiteDTO(BaseModel):
    name: str
    value: float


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
    cites: List[ArenaCiteDTO] = Field(description="Values the reason rests on, checked against the data")


class ArenaOrderDTO(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    weight_pct: float
    reason: str
    cites: List[ArenaCiteDTO]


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
    ai_status: Optional[AiStatus] = Field(default=None, description="How an AI contestant came to its latest portfolio")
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


class ArenaCommentDTO(BaseModel):
    symbol: str
    stance: Literal["for", "against"]
    text: str
    cites: List[ArenaCiteDTO]


class ArenaMoveDTO(BaseModel):
    symbol: str
    from_pct: float
    to_pct: float


class ArenaBecauseDTO(BaseModel):
    symbol: str
    contestant: str = Field(description="Whose comment changed the mind")
    why: str


class ArenaTalkerDTO(BaseModel):
    id: str
    name: str
    status: AiStatus
    model: Optional[str] = Field(default=None, description="As reported by the provider")
    favourite: Optional[str] = None
    tease: Optional[str] = None
    comments: List[ArenaCommentDTO]
    moves: List[ArenaMoveDTO] = Field(description="Weights that differ between draft and final portfolio")
    because: List[ArenaBecauseDTO]


class ArenaTalkStockDTO(BaseModel):
    symbol: str
    name: str


class ArenaTalkDTO(BaseModel):
    number: int
    month: str
    stocks: List[ArenaTalkStockDTO] = Field(description="What was debated")
    players: List[ArenaTalkerDTO]
    overlap_before_pct: Optional[float] = Field(default=None, description="Weight two portfolios share, average of all pairs")
    overlap_after_pct: Optional[float] = None
    too_alike: bool = Field(description="The portfolios share more than the season's targets")
    economy_report_on: Optional[date] = Field(default=None, description="Date of the macro report they saw; null when it was too old")


class ArenaGuessRequest(BaseModel):
    round_number: int = Field(ge=1, le=100, description="The round shown when guessing, so a late guess is not taken for the next one")
    champion: str = Field(pattern=r"^[a-z\-]{1,40}$")
    below_monkey: Optional[str] = Field(default=None, pattern=r"^[a-z\-]{1,40}$")


class ArenaGuessedDTO(ArenaGuessDTO):
    round_number: int
