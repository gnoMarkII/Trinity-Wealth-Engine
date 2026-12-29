"""The books of a season, worked out from what was decided and the prices that were booked.

Besides the real portfolios there are two shadows of every round, which are never stored because they follow from
the same input: the twin, which holds on to what was chosen at the start of the round, and the draft book, which
bought what an AI wanted before the debate.
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from functools import cached_property
from math import prod
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from application.arena.ports import ArenaStorePort, EventAnswer, EventBatch, Round, Season
from application.arena.readiness import WITHOUT, event_lacking
from core.arena.ledger import replay
from core.arena.models import Adjustment, Bar, BookResult, Correction, Pick, Rebalance, Session
from core.arena.pickers import book_picks
from core.arena.rules import next_session
from core.arena.stock_card import shown

HUNDRED = Decimal(100)
YEAR_BACK, MONTH_BACK = timedelta(days=365), timedelta(days=30)


class SeasonBooks:
    """Reads the season once; make a new one after something was written."""

    def __init__(self, store: ArenaStorePort, season: Season, rounds: Optional[Sequence[Round]] = None) -> None:
        self._store = store
        self.season = season
        self.rounds = list(store.rounds(season.id) if rounds is None else rounds)
        self.contestants = store.contestants(season.id)
        self.sessions = store.sessions(season.id)
        self.corrections = store.corrections(season.id)
        self.settlements = store.settlements(season.id)
        self.decisions = store.decisions(season.id)
        self.answers = store.event_answers(season.id)
        fills = {r.number: r.fill_on for r in self.rounds}
        self.orders: Dict[str, List[Rebalance]] = {c.id: [] for c in self.contestants}
        for d in self.decisions:
            self.orders[d.contestant_id].append(Rebalance(fills[d.round_number], d.picks, keep=d.status == "kept"))
        self._benchmarks = {c.id for c in self.contestants if c.is_benchmark}

    @cached_property
    def random_orders(self) -> List[Tuple[Rebalance, ...]]:
        fills = {r.number: r.fill_on for r in self.rounds}
        drawn = [
            [Rebalance(fills[number], book_picks(symbols, self.season.rules)) for symbols in packet.random_books]
            for number, packet in sorted(self._store.packets(self.season.id).items())
        ]
        return list(zip(*drawn))

    @cached_property
    def now(self) -> Dict[str, BookResult]:
        """Every contestant after the last booked session."""
        return {name: self.work_out(name) for name in self.orders}

    def adjustments(self, name: str) -> List[Tuple[EventAnswer, Adjustment]]:
        return [
            (a, Adjustment(a.fill_on, a.changes)) for a in self.answers if a.contestant_id == name and a.fill_on is not None
        ]

    def work_out(
        self,
        name: str,
        sessions: Optional[Sequence[Session]] = None,
        corrections: Optional[Sequence[Correction]] = None,
        orders: Optional[Sequence[Rebalance]] = None,
        adjustments: Optional[Sequence[Adjustment]] = None,
    ) -> BookResult:
        return replay(
            self.orders[name] if orders is None else orders,
            self.sessions if sessions is None else sessions,
            self.season.rules,
            drawdown_rule=name not in self._benchmarks,
            adjustments=[a for _, a in self.adjustments(name)] if adjustments is None else adjustments,
            corrections=self.corrections if corrections is None else corrections,
            settlements=self.settlements,
        )

    def random_book(self, orders: Sequence[Rebalance], sessions: Sequence[Session], corrections: Sequence[Correction]) -> BookResult:
        return replay(
            orders, sessions, self.season.rules, drawdown_rule=True, corrections=corrections, settlements=self.settlements,
        )

    def bought(self, name: str) -> Dict[str, Dict[str, Any]]:
        """Of every stock: why it was last chosen, when that was traded, and what the price has done since."""
        fills = {r.number: r.fill_on for r in self.rounds}
        why = [(fills[d.round_number], p.symbol, p.reason) for d in self.decisions if d.contestant_id == name for p in d.picks]
        # An event that only trims or adds to a stock leaves the reason for holding it as it was
        why += [
            (order.fill_on, c.symbol, c.reason) for _, order in self.adjustments(name) for c in order.changes
            if not c.from_weight and c.to_weight
        ]
        found = {}
        for day, symbol, reason in sorted(why):
            change = change_since({s.day: s.bars[symbol] for s in self.sessions if symbol in s.bars}, day)
            late = [c.amount for c in self.corrections if (c.symbol, c.kind) == (symbol, "split") and c.ex_day > day]
            if change is not None and late:
                change = shown((prod(late) * (change / 100 + 1) - 1) * 100)
            found[symbol] = {"bought_because": reason, "decided_on": day.isoformat(), "change_since_pct": change}
        return found

    # --- shadows ---------------------------------------------------------------------------------

    def sessions_of(self, index: int) -> List[Session]:
        """From the start of the season to the end of that round."""
        end = self.rounds[index + 1].fill_on if index + 1 < len(self.rounds) else date.max
        return [s for s in self.sessions if s.day < end]

    def lacking_at(self, event: EventBatch) -> Dict[str, Any]:
        """What new data did not come when the event was answered."""
        kept = self._store.parts_named(self.season.id, event.day, f"{WITHOUT}{event.number}-")
        return event_lacking(kept, event.number)

    def draft_order(self, name: str, index: int) -> Optional[Rebalance]:
        """What an AI wanted before the debate. None when it did not take part."""
        opened = self.rounds[index]
        status = next((d.status for d in self.decisions if (d.round_number, d.contestant_id) == (opened.number, name)), None)
        if status != "debated":
            return None
        saved = self._store.preparation(self.season.id, opened.fill_on, "drafts").get("drafts", {}).get(name)
        if saved is None:
            return None
        return Rebalance(opened.fill_on, tuple(Pick(symbol, Decimal(weight), hold=hold) for symbol, weight, hold in saved))

    def twin(self, name: str, index: int, order: Optional[Rebalance] = None) -> BookResult:
        """The portfolio had no event of that round been answered. `order` replaces what was chosen for it."""
        opened = self.rounds[index]
        orders = [r for r in self.orders[name] if r.fill_on <= opened.fill_on]
        if order is not None:
            orders[-1] = order
        earlier = [a for _, a in self.adjustments(name) if a.fill_on < opened.fill_on]
        return self.work_out(name, self.sessions_of(index), orders=orders, adjustments=earlier)

    def _running(self) -> List[int]:
        """Rounds with sessions still to be booked: the last, and the one before when booking is behind."""
        last = self.sessions[-1].day if self.sessions else date.min
        return [
            i for i in range(len(self.rounds))
            if i + 1 == len(self.rounds) or next_session(last) < self.rounds[i + 1].fill_on
        ]

    def shadows_now(self) -> List[BookResult]:
        """Those of the running round, whose stocks need prices as well."""
        found = []
        for index in self._running():
            for name in self.orders:
                if any(a.fill_on >= self.rounds[index].fill_on for _, a in self.adjustments(name)):
                    found.append(self.twin(name, index))
                if (order := self.draft_order(name, index)) is not None:
                    found.append(self.twin(name, index, order))
        return found

    def shadow_symbols(self) -> Set[str]:
        """What the drafts want to buy, and the stocks traded because of an event. The latter stay priced after they
        were sold, so that the page can tell what an answer was worth."""
        running = self._running()
        drafts = [self.draft_order(name, index) for index in running for name in self.orders]
        numbers = {self.rounds[index].number for index in running}
        events = {e.number for e in self._store.events(self.season.id) if e.round_number in numbers}
        return {
            *(p.symbol for order in drafts if order is not None for p in order.picks),
            *(c.symbol for a in self.answers if a.event_number in events for c in a.changes),
        }

    def effects_by_round(self, name: str) -> List[Tuple[Optional[Decimal], Optional[Decimal]]]:
        """Percentage points gained by answering events and by the debate, for every round that has begun.

        None when there was nothing of the kind to measure.
        """
        found = []
        real = {d.day: d.value for d in self.now[name].days}
        for index, opened in enumerate(self.rounds):
            days = [s.day for s in self.sessions_of(index)]
            if not days or days[-1] < opened.fill_on:
                break
            by_events: Optional[Decimal] = None
            by_debate: Optional[Decimal] = None
            base = next((real[d] for d in reversed(days) if d < opened.fill_on), self.season.rules.start_cash)
            twin = real[days[-1]]
            if any(opened.fill_on <= a.fill_on <= days[-1] for _, a in self.adjustments(name)):
                twin = self.twin(name, index).days[-1].value
                by_events = (real[days[-1]] - twin) / base * HUNDRED
            if (order := self.draft_order(name, index)) is not None:
                by_debate = (twin - self.twin(name, index, order).days[-1].value) / base * HUNDRED
            found.append((by_events, by_debate))
        return found

    def effects(self, name: str) -> Tuple[Optional[Decimal], Optional[Decimal]]:
        """The same, added up over the rounds."""
        rounds = self.effects_by_round(name)
        events, debates = ([part for r in rounds if (part := r[i]) is not None] for i in (0, 1))
        return sum(events, Decimal(0)) if events else None, sum(debates, Decimal(0)) if debates else None

    def worth_of(self, answer: EventAnswer) -> Optional[Decimal]:
        """Points the portfolio gained by this one answer after the season's number of sessions, or by the end of
        its round when that comes first. None while it is too early."""
        if answer.fill_on is None:
            return None
        index = max(i for i, r in enumerate(self.rounds) if r.fill_on <= answer.fill_on)
        within = self.sessions_of(index)
        since = [s.day for s in within if s.day >= answer.fill_on]
        over = index + 1 < len(self.rounds) or self.season.status == "finished"
        wanted = self.season.rules.reveal_after
        if len(since) < wanted and not (over and since):
            return None
        until = since[min(wanted, len(since)) - 1]
        name = answer.contestant_id
        sessions = [s for s in within if s.day <= until]
        without = [a for other, a in self.adjustments(name) if other.event_number != answer.event_number]
        with_it = self.work_out(name, sessions).days
        base = next((d.value for d in reversed(with_it) if d.day < answer.fill_on), self.season.rules.start_cash)
        return (with_it[-1].value - self.work_out(name, sessions, adjustments=without).days[-1].value) / base * HUNDRED


def change_since(bars: Mapping[date, Bar], opened: date) -> Optional[Decimal]:
    """Gain in percent, dividends included, from the open at which it was bought."""
    days = [d for d in sorted(bars) if d >= opened]
    if not days or bars[days[0]].open is None:
        return None
    first = bars[days[0]]
    return shown((first.close / first.open * _growth(bars, days) - 1) * 100)


def _growth(bars: Mapping[date, Bar], days: Sequence[date]) -> Decimal:
    grown = Decimal(1)
    for before, day in zip(days, days[1:]):
        grown *= (bars[day].close + bars[day].dividend) * bars[day].split / bars[before].close
    return grown


def momentum(bars: Mapping[date, Bar]) -> Optional[Decimal]:
    """Gain in percent, dividends included, from a year before the last session to a month before it."""
    if not bars:
        return None
    last = max(bars)
    days = [d for d in sorted(bars) if d <= last - MONTH_BACK]
    earlier = [d for d in days if d <= last - YEAR_BACK]
    return shown((_growth(bars, days[len(earlier) - 1 :]) - 1) * 100) if earlier else None


def held_symbols(books: Iterable[BookResult]) -> Set[str]:
    return {h.symbol for book in books for h in book.holdings}


def order_symbols(orders: Mapping[str, Sequence[Rebalance]], after: Optional[date]) -> Set[str]:
    return {p.symbol for some in orders.values() for r in some if after is None or r.fill_on > after for p in r.picks}
