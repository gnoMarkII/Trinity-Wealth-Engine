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
    rounds_to_rank: int = 3

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: v if isinstance(v := getattr(self, f.name), int) else str(v) for f in fields(self)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Rules":
        return cls(**{name: v if isinstance(v, int) else Decimal(v) for name, v in raw.items()})


@dataclass(frozen=True)
class Contestant:
    id: str
    name: str
    kind: str  # formula, monkey or benchmark
    recipe: Optional[str] = None

    @property
    def is_benchmark(self) -> bool:
        return self.kind == "benchmark"


CONTESTANTS: Tuple[Contestant, ...] = (
    Contestant("formula-quality", "สูตร Quality", "formula", "quality"),
    Contestant("formula-value", "สูตร Value", "formula", "value"),
    Contestant("monkey", "ลิงปาเป้า", "monkey"),
    Contestant("spy", "S&P 500 (SPY)", "benchmark"),
    Contestant("equal-weight", "ทุกตัวในรายชื่อ น้ำหนักเท่ากัน", "benchmark"),
)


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
    reason: str  # rebalance, drawdown or settlement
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
    dividends: Decimal
    stop_level: Optional[Decimal] = field(default=None)  # drawdown rule that fired this round

    @property
    def costs(self) -> Decimal:
        return sum((t.cost for t in self.trades), Decimal(0))
