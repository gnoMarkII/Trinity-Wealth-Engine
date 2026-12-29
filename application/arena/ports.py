"""What the league needs from storage and from outside."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from core.arena.events import Happening
from core.arena.models import Bar, Change, Contestant, Correction, DayValue, Pick, Rules, Session, Settlement, Stock, Trade
from core.arena.our_formula import Facts
from core.arena.stock_card import Research


class ArenaError(RuntimeError):
    """Something the page should say; the message is in Thai."""


class SeasonConflictError(ArenaError):
    """The request does not fit the state of the season."""


class PricesUnavailableError(ArenaError):
    pass


class StockListUnavailableError(ArenaError):
    pass


class ResearchUnavailableError(ArenaError):
    """The source of the full data is failing, not single stocks."""


class AiUnavailableError(ArenaError):
    """No answer came: the provider is down, slow or refusing. Worth asking again later."""

    def __init__(self, code: str, advice: str = "") -> None:
        super().__init__(code)
        self.advice = advice  # what the user can do about it, in Thai; empty when waiting is all


class AiNotReadyError(ArenaError):
    """The contestants that use AI need another run before the round can open."""

    def __init__(self, message: str, trouble: str = "") -> None:
        super().__init__(message)
        self.trouble = trouble  # what went wrong, in a word; empty when the work only goes on in the next run


class LeaseLostError(AiNotReadyError):
    """Another run has taken over."""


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
    ai: Optional["AiSetup"] = None


@dataclass(frozen=True)
class AiSetup:
    """The model and the instructions, kept for the whole season."""

    model: str
    prompts: Mapping[str, str]


@dataclass(frozen=True)
class AiAnswer:
    """One answer, never changed. The last attempt of a step says how it ended."""

    contestant_id: str
    step: str
    attempt: int
    status: str  # ok, rejected or gave_up
    answered_at: datetime
    model: Optional[str] = None  # as reported by the provider
    content: Mapping[str, Any] = field(default_factory=dict)
    problems: Sequence[str] = ()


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
    status: str = "chosen"  # for an AI: debated, undebated, or kept when it has no new portfolio


@dataclass(frozen=True)
class Prediction:
    """A guess about one round, for fun: it changes nothing in the contest."""

    round_number: int
    who: str  # you or monkey
    champion: str
    below_monkey: Optional[str]  # None: nobody does worse than the monkey
    made_at: datetime


@dataclass(frozen=True)
class Announcement:
    """News the user brings to everybody."""

    number: int
    title: str
    detail: str
    link: str
    made_at: datetime


@dataclass(frozen=True)
class EventBatch:
    """What was found at one time; everybody it concerns answers all of it at once."""

    number: int
    round_number: int
    day: date  # the Thai day under which its data and answers are kept
    found_at: datetime
    happenings: Tuple[Happening, ...]
    missed: bool = False  # found too late to be answered

    @property
    def is_wide(self) -> bool:
        return any(h.is_wide for h in self.happenings)


@dataclass(frozen=True)
class EventAnswer:
    event_number: int
    contestant_id: str
    # changed, kept, failed (no valid answer), quota, stopped (sold out by the drawdown rule), missed or
    # unconcerned (holds none of the stocks)
    status: str
    answered_at: datetime
    changes: Tuple[Change, ...] = ()
    why: str = ""
    fill_on: Optional[date] = None  # only with changes
    cites: Mapping[str, Sequence[Any]] = field(default_factory=dict)  # by stock
    seed: Optional[int] = None  # of the monkey
    model: Optional[str] = None
    stocks: Tuple[Stock, ...] = ()  # bought by the monkey from outside the round's lists

    @property
    def was_asked(self) -> bool:
        return self.status in {"changed", "kept", "failed"}


@dataclass(frozen=True)
class Report:
    """Results a company has published."""

    day: date
    eps: Decimal
    expected: Optional[Decimal]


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
    rows: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)  # name, sector, values, flags, next_earnings
    facts: Mapping[str, Facts] = field(default_factory=dict)  # for the house formula


class ArenaStorePort(Protocol):
    """Every method is one transaction."""

    def latest_season(self) -> Optional[Season]: ...

    def seasons(self) -> List[Season]:
        """Oldest first."""
        ...

    def create_season(
        self, practice: bool, first_month: str, rules: Rules, contestants: Sequence[Contestant], now: datetime,
        ai: Optional[AiSetup] = None,
    ) -> Season:
        """Raises SeasonConflictError while another season is active."""
        ...

    def end_season(self, season_id: int, status: str, now: datetime) -> bool:
        """False when the season had already ended."""
        ...

    def note_run(self, season_id: int, now: datetime, error: Optional[str]) -> None: ...

    def contestants(self, season_id: int) -> List[Contestant]: ...

    def rounds(self, season_id: int) -> List[Round]: ...

    def open_round(self, season_id: int, opened: Round, packet: RoundPacket, decisions: Sequence[Decision], guess: Prediction) -> bool:
        """`guess` is the monkey's. False when the round was opened by another run or the season has ended."""
        ...

    def predictions(self, season_id: int) -> List[Prediction]: ...

    def add_prediction(self, season_id: int, prediction: Prediction) -> bool:
        """False when the same one has guessed for that round before."""
        ...

    # The day a round opens, before it is open. Everything here is kept; nothing is written twice.

    def take_lease(self, season_id: int, holder: str, now: datetime, until: datetime) -> bool:
        """Take or extend the right to prepare a round. False while another run has it."""
        ...

    def end_lease(self, season_id: int, holder: str) -> None: ...

    def preparation(self, season_id: int, day: date, part: Optional[str] = None) -> Dict[str, Any]:
        """Parts frozen on that day, by name; with `part` only that one is read."""
        ...

    def parts_named(self, season_id: int, day: date, prefix: str) -> Dict[str, Any]:
        """Those parts whose name begins so, in the order they were saved."""
        ...

    def add_request(self, season_id: int, day: date, part: str, payload: Mapping[str, Any]) -> bool:
        """Kept with the preparations without the right to work on them: it is the user's. False when it was there before."""
        ...

    def save_preparation(self, season_id: int, holder: str, day: date, part: str, payload: Mapping[str, Any]) -> None:
        """Raises LeaseLostError."""
        ...

    def answers(self, season_id: int, day: date) -> List[AiAnswer]:
        """In the order of contestant, step and attempt."""
        ...

    def save_answer(self, season_id: int, holder: str, day: date, answer: AiAnswer) -> None:
        """Raises LeaseLostError, also when this attempt was saved before."""
        ...

    def decisions(self, season_id: int) -> List[Decision]: ...

    def announcements(self, season_id: int) -> List[Announcement]: ...

    def add_announcement(self, season_id: int, title: str, detail: str, link: str, now: datetime) -> Optional[Announcement]:
        """None when the season is not active."""
        ...

    def events(self, season_id: int) -> List[EventBatch]: ...

    def add_event(self, season_id: int, holder: str, batch: EventBatch) -> None:
        """Raises LeaseLostError."""
        ...

    def event_answers(self, season_id: int) -> List[EventAnswer]:
        """In the order of event."""
        ...

    def add_event_answer(self, season_id: int, holder: str, answer: EventAnswer) -> None:
        """Raises LeaseLostError, also when the day it fills on has been booked."""
        ...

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


class ResearchPort(Protocol):
    def fetch(self, symbols: Sequence[str]) -> Dict[str, Research]:
        """Full data of the stocks it could get. Raises ResearchUnavailableError."""
        ...

    def economy_written_on(self) -> Optional[date]:
        """The Thai day of the latest report on the economy."""
        ...

    def refresh_economy(self, still_here: Callable[[], None]) -> None:
        """Write a new report from fresh data, which takes minutes; `still_here` is called all the while.

        Raises ResearchUnavailableError.
        """
        ...

    def reports(self, symbols: Sequence[str], since: date) -> Dict[str, List[Report]]:
        """Results published on or after `since`, once their figures are out. Raises ResearchUnavailableError."""
        ...

    def background(self, symbol: str, has_report: bool) -> Dict[str, Any]:
        """Headlines about a stock and, after results, what it did after earlier ones. Empty when nothing is found."""
        ...

    def macro(self, today: date, max_age: int) -> Dict[str, Any]:
        """The economy, the same for everybody; parts that cannot be read are left empty."""
        ...


class ContestantAiPort(Protocol):
    def setup(self) -> AiSetup:
        """The model and instructions a season starting now would use."""
        ...

    def ask(
        self, setup: AiSetup, school: str, task: str, data: Mapping[str, Any], rejected: Optional[AiAnswer] = None
    ) -> Tuple[Mapping[str, Any], Optional[str]]:
        """The answer and the model that gave it. `rejected` is the answer to correct. Raises AiUnavailableError.

        An answer that cannot be read is an empty one.
        """
        ...
