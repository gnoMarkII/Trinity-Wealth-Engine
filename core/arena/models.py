"""What the league is made of. Money, shares and prices are Decimal throughout."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Dict, Mapping, Optional, Tuple

BENCHMARK = "SPY"


@dataclass(frozen=True)
class Rules:
    """Every number that may be changed before a season; a season keeps the values it started with."""

    start_cash: Decimal = Decimal("100000")
    cost_rate: Decimal = Decimal("0.001")  # of the value traded, each side
    max_weight: Decimal = Decimal("0.10")  # of one stock when bought
    max_sector: Decimal = Decimal("0.30")
    picks: int = 12
    per_sector: int = 3
    pool_per_recipe: int = 40
    random_books: int = 1000
    half_at: Decimal = Decimal("0.15")  # below the peak: sell half
    cash_at: Decimal = Decimal("0.25")  # below the peak: sell all
    halt_after: int = 5  # sessions without a price
    max_list_age: int = 3  # sessions, when the stock list could not be refreshed
    rounds: int = 6
    first_round_sessions: int = 10  # with fewer left in the month, a season that counts waits for the next
    rounds_to_rank: int = 3
    # The house formula: percentiles within the sector to buy, and lower ones to keep
    buy_quality: int = 70
    buy_value: int = 50
    buy_dividend_years: int = 5
    keep_quality: int = 60
    keep_value: int = 30
    # Contestants that use AI
    min_picks: int = 10
    max_picks: int = 15
    proposals: int = 25  # stocks each names, best first; its own list is drafted from them
    shortlist: int = 15
    shortlist_shared: int = 3  # names two own lists may have in common
    shortlist_per_sector: int = 4
    card_groups: int = 4
    topics: int = 10  # full data each may ask to open
    debate_stocks: int = 6
    max_borrowed: int = 3  # stocks proposed by others that may be taken over after the debate
    # Percent of weight the AI portfolios have in common, above which the page warns
    alike_before: int = 25
    alike_after: int = 35
    macro_max_age: int = 7  # days, for the report; older ones leave only the raw numbers
    # Events during the month
    usual_days: int = 60  # sessions that say how much a stock normally moves against the index
    unusual_move: Decimal = Decimal("3")  # times the normal move
    market_move: Decimal = Decimal("0.03")  # of the index in one session
    vix_level: Decimal = Decimal("30")
    market_quiet: int = 10  # sessions between two market events
    event_max_age: int = 3  # sessions; what is found later is only noted as missed
    stock_answers: int = 10  # a round, for events of single stocks
    stock_turnover: Decimal = Decimal("0.25")  # of the portfolio, over all of them
    wide_answers: int = 4  # a round, for events of the market and the world
    wide_turnover: Decimal = Decimal("0.25")  # each
    reveal_after: int = 5  # sessions until the page says what an answer was worth
    # Points from which a finished round brings a medal
    medal_answer: Decimal = Decimal("0.2")  # all answers together added to the portfolio
    medal_hold: Decimal = Decimal("1")  # after an event, what was kept did better than the index, on average
    medal_month: Decimal = Decimal("3")  # stocks others spoke against did better than the index over the round, on average

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: v if isinstance(v := getattr(self, f.name), int) else str(v) for f in fields(self)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Rules":
        return cls(**{name: v if isinstance(v, int) else Decimal(v) for name, v in raw.items()})


@dataclass(frozen=True)
class Contestant:
    id: str
    name: str
    kind: str  # ai, formula, monkey or benchmark
    recipe: Optional[str] = None  # for an AI, its school

    @property
    def is_benchmark(self) -> bool:
        return self.kind == "benchmark"


OURS = "formula-ours"

CONTESTANTS: Tuple[Contestant, ...] = (
    Contestant("ai-value", "AI Value", "ai", "value"),
    Contestant("ai-growth", "AI Growth", "ai", "growth"),
    Contestant("ai-quality", "AI Quality", "ai", "quality"),
    Contestant("ai-macro", "AI Macro", "ai", "macro"),
    Contestant(OURS, "สูตรของเรา", "formula"),
    Contestant("monkey", "ลิงปาเป้า", "monkey"),
    Contestant("spy", "S&P 500 (SPY)", "benchmark"),
    Contestant("equal-weight", "ทุกตัวในรายชื่อ น้ำหนักเท่ากัน", "benchmark"),
)

# The house formula looks for both quality and value.
RIVALS: Tuple[Tuple[str, str], ...] = (("ai-value", OURS), ("ai-quality", OURS))


@dataclass(frozen=True)
class Stock:
    symbol: str
    name: str
    sector: str
    ranks: Mapping[str, int]  # by recipe
    member_of: Tuple[str, ...]  # recipes whose bar it passes


@dataclass(frozen=True)
class Pick:
    symbol: str
    weight: Decimal
    reason: str = ""
    hold: bool = False  # may shrink or stay, never be bought
    untouched: bool = False  # keeps its shares, wherever it opens


@dataclass(frozen=True)
class Bar:
    """One session as traded that day: prices are not adjusted for later splits or dividends."""

    open: Optional[Decimal]
    close: Decimal
    dividend: Decimal = Decimal(0)  # per share after the split of the same day
    split: Decimal = Decimal(1)  # new shares per old share


@dataclass(frozen=True)
class Session:
    day: date
    bars: Mapping[str, Bar]


@dataclass(frozen=True)
class Rebalance:
    """A whole new portfolio, traded at the first open on or after `fill_on`."""

    fill_on: date
    picks: Tuple[Pick, ...]
    keep: bool = False  # a new round without a new portfolio: nothing is traded


@dataclass(frozen=True)
class Change:
    """One stock in an answer to an event. Weights are shares of the whole portfolio."""

    symbol: str
    from_weight: Decimal  # when it was decided
    to_weight: Decimal
    reason: str = ""


@dataclass(frozen=True)
class Adjustment:
    """Trades in single stocks between two rounds, at the first open on or after `fill_on`."""

    fill_on: date
    changes: Tuple[Change, ...]


@dataclass(frozen=True)
class Correction:
    """A dividend or split the source published after its session had been booked."""

    symbol: str
    ex_day: date
    kind: str  # dividend or split
    amount: Decimal
    booked_on: date


@dataclass(frozen=True)
class Settlement:
    """Last price of a stock that no longer trades, confirmed by the user."""

    symbol: str
    price: Decimal
    source: str
    confirmed_at: datetime
    effective_on: date


@dataclass(frozen=True)
class Trade:
    day: date
    symbol: str
    side: str  # buy or sell
    reason: str  # rebalance, event, drawdown or settlement
    shares: Decimal
    price: Decimal
    cost: Decimal


@dataclass(frozen=True)
class DayValue:
    day: date
    value: Decimal
    cash: Decimal


@dataclass(frozen=True)
class Holding:
    symbol: str
    shares: Decimal
    price: Decimal  # last known close
    missing: int  # sessions in a row without a price


@dataclass(frozen=True)
class BookResult:
    days: Tuple[DayValue, ...]
    trades: Tuple[Trade, ...]
    cash: Decimal
    holdings: Tuple[Holding, ...]
    waiting: Tuple[str, ...]  # symbols with an order that has no price yet
    paid: Mapping[str, Decimal]  # dividends by stock
    stop_level: Optional[Decimal] = field(default=None)  # drawdown rule that fired this round
    selling: Mapping[str, Decimal] = field(default_factory=dict)  # part of each stock the drawdown rule sells next

    @property
    def dividends(self) -> Decimal:
        return sum(self.paid.values(), Decimal(0))

    @property
    def costs(self) -> Decimal:
        return sum((t.cost for t in self.trades), Decimal(0))
