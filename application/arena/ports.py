"""What the league needs from storage and from outside."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Collection, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from core.arena.models import Bar, Contestant, Correction, DayValue, Pick, Rules, Session, Settlement, Stock, Trade


class ArenaError(RuntimeError):
    """Something the page should say; the message is in Thai."""


class SeasonConflictError(ArenaError):
    """The request does not fit the state of the season."""


class PricesUnavailableError(ArenaError):
    pass


class StockListUnavailableError(ArenaError):
    pass


@dataclass(frozen=True)
class Season:
    id: int
    status: str  # active, finished or stopped
    practice: bool
    first_month: str  # YYYY-MM
    rules: Rules
    created_at: datetime
    last_run_at: Optional[datetime] = None
    last_error: Optional[str] = None


@dataclass(frozen=True)
class Round:
    number: int
    month: str
    submitted_at: datetime
    fill_on: date
    list_as_of: date
    recipe_version: str


@dataclass(frozen=True)
class Decision:
    round_number: int
    contestant_id: str
    picks: Tuple[Pick, ...]
    seed: Optional[int]


@dataclass(frozen=True)
class RoundPacket:
    """What was frozen when the round opened."""

    pool: Sequence[Stock]
    outside_pool: Sequence[Stock]  # chosen by the monkey from the whole market
    random_books: Sequence[Sequence[str]]
    random_seed: int


@dataclass(frozen=True)
class Booking:
    """Finished sessions and what they did to every book; saved together or not at all."""

    sessions: Sequence[Session]
    corrections: Sequence[Correction] = ()
    values: Mapping[str, Sequence[DayValue]] = field(default_factory=dict)
    trades: Mapping[str, Sequence[Trade]] = field(default_factory=dict)
    random_values: Mapping[date, Sequence[Decimal]] = field(default_factory=dict)


@dataclass(frozen=True)
class StockList:
    as_of: date
    built_at: datetime
    recipe_version: str
    stocks: Sequence[Stock]


class ArenaStorePort(Protocol):
    """Every method is one transaction."""

    def latest_season(self) -> Optional[Season]: ...

    def create_season(
        self, practice: bool, first_month: str, rules: Rules, contestants: Sequence[Contestant], now: datetime
    ) -> Season:
        """Raises SeasonConflictError while another season is active."""
        ...

    def end_season(self, season_id: int, status: str, now: datetime) -> bool:
        """False when the season had already ended."""
        ...

    def note_run(self, season_id: int, now: datetime, error: Optional[str]) -> None: ...

    def contestants(self, season_id: int) -> List[Contestant]: ...

    def rounds(self, season_id: int) -> List[Round]: ...

    def open_round(self, season_id: int, opened: Round, packet: RoundPacket, decisions: Sequence[Decision]) -> bool:
        """False when the round was opened by another run or the season has ended."""
        ...

    def decisions(self, season_id: int) -> List[Decision]: ...

    def packets(self, season_id: int) -> Dict[int, RoundPacket]:
        """By round number."""
        ...

    def sessions(self, season_id: int) -> List[Session]: ...

    def corrections(self, season_id: int) -> List[Correction]: ...

    def settlements(self, season_id: int) -> List[Settlement]: ...

    def add_settlement(self, season_id: int, settlement: Settlement) -> bool:
        """False when the stock was settled before."""
        ...

    def book(self, season_id: int, after: Optional[date], booking: Booking) -> bool:
        """Append sessions that follow `after`. False when another run got there first or the season has ended."""
        ...

    def values(self, season_id: int) -> Dict[str, List[DayValue]]: ...

    def trades(self, season_id: int) -> Dict[str, List[Trade]]: ...

    def random_values(self, season_id: int) -> Dict[date, List[Decimal]]:
        """Values of the random books on each day, lowest first."""
        ...


class ArenaPricesPort(Protocol):
    def fetch(self, symbols: Collection[str], since: date) -> Dict[str, Dict[date, Bar]]:
        """Bars as traded, up to now; symbols without any are left out. Raises PricesUnavailableError."""
        ...


class StockListPort(Protocol):
    def latest(self) -> Optional[StockList]: ...

    def refresh(self) -> StockList:
        """Build a new list and wait for it. Raises StockListUnavailableError."""
        ...
