"""One portfolio, worked out from its orders and the booked prices. The same input always gives the same books."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import date
from decimal import ROUND_DOWN, Decimal
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

from core.arena.models import (
    Adjustment,
    Bar,
    BookResult,
    Change,
    Correction,
    DayValue,
    Holding,
    Rebalance,
    Rules,
    Session,
    Settlement,
    Trade,
)

SHARE_STEP = Decimal("0.000001")
ZERO = Decimal(0)
ONE = Decimal(1)


def replay(
    rebalances: Sequence[Rebalance],
    sessions: Iterable[Session],
    rules: Rules,
    *,
    drawdown_rule: bool,
    adjustments: Sequence[Adjustment] = (),
    corrections: Sequence[Correction] = (),
    settlements: Sequence[Settlement] = (),
) -> BookResult:
    book = _Book(rules, drawdown_rule, {c.ex_day for c in corrections})
    waiting = sorted(rebalances, key=lambda r: r.fill_on)
    between = sorted(adjustments, key=lambda a: a.fill_on)
    for session in sessions:
        started = False
        while waiting and waiting[0].fill_on <= session.day:
            started = True
            order = waiting.pop(0)
        changes = []
        while between and between[0].fill_on <= session.day:
            changes += between.pop(0).changes
        for settlement in settlements:
            if settlement.effective_on <= session.day:
                book.settle(session.day, settlement)
        book.start_day(session, [c for c in corrections if c.booked_on == session.day])
        if started:
            book.rebalance(order, session.bars)
        elif changes:  # a new round replaces them
            book.adjust(_merged(changes))
        book.trade(session)
        book.close(session)
    return book.result()


class _Book:
    def __init__(self, rules: Rules, drawdown_rule: bool, days_to_remember: Set[date]) -> None:
        self._rules = rules
        self._drawdown_rule = drawdown_rule
        self._days_to_remember = days_to_remember
        self._cash = rules.start_cash
        self._shares: Dict[str, Decimal] = {}
        self._price: Dict[str, Decimal] = {}
        self._missing: Dict[str, int] = defaultdict(int)
        self._targets: Dict[str, Decimal] = {}  # weights still to be traded
        self._never_buy: Set[str] = set()
        self._never_sell: Set[str] = set()
        self._by_event: Set[str] = set()  # targets set by an answer to an event
        self._sales: Dict[str, Decimal] = {}  # shares the drawdown rule still has to sell, as a fraction
        self._peak = rules.start_cash
        self._stop_level: Optional[Decimal] = None
        self._held_on: Dict[date, Dict[str, Decimal]] = {}
        self._settled: Set[str] = set()
        self._paid: Dict[str, Decimal] = defaultdict(Decimal)
        self._days: List[DayValue] = []
        self._trades: List[Trade] = []

    # --- one session, in this order --------------------------------------------------------------

    def settle(self, day: date, settlement: Settlement) -> None:
        symbol = settlement.symbol
        if symbol in self._settled:
            return
        self._settled.add(symbol)
        self._targets.pop(symbol, None)
        self._sales.pop(symbol, None)
        if shares := self._shares.pop(symbol, ZERO):
            self._cash += shares * settlement.price
            self._trades.append(Trade(day, symbol, "sell", "settlement", shares, settlement.price, ZERO))

    def start_day(self, session: Session, corrections: Sequence[Correction]) -> None:
        """Splits, then dividends, on the shares held overnight."""
        for symbol, shares in list(self._shares.items()):
            bar = session.bars.get(symbol)
            if bar is None:
                continue
            if bar.split != ONE:
                shares = self._shares[symbol] = _whole_steps(shares * bar.split)
                self._price[symbol] /= bar.split
            if bar.dividend:
                self._pay(symbol, shares * bar.dividend)
        for c in corrections:
            then = self._held_on.get(c.ex_day, {}).get(c.symbol, ZERO)
            if c.kind == "dividend":
                self._pay(c.symbol, then * c.amount)
            elif now := self._shares.get(c.symbol):
                self._shares[c.symbol] = _whole_steps(now + min(then, now) * (c.amount - 1))
                if self._missing[c.symbol]:  # the last price is still from before the split
                    self._price[c.symbol] /= c.amount
        if session.day in self._days_to_remember:
            self._held_on[session.day] = dict(self._shares)

    def rebalance(self, order: Rebalance, bars: Mapping[str, Bar]) -> None:
        """Replaces whatever was still waiting. The peak starts again if the drawdown rule had fired."""
        if not order.keep:
            self._sales = {}
            untouched = {p.symbol for p in order.picks if p.untouched}
            self._targets = {symbol: ZERO for symbol in self._shares if symbol not in untouched}
            self._targets.update({
                p.symbol: p.weight for p in order.picks if p.symbol not in self._settled and p.symbol not in untouched
            })
            self._never_buy = {p.symbol for p in order.picks if p.hold}
            self._never_sell, self._by_event = set(), set()
        self._missing = defaultdict(int, {s: n for s, n in self._missing.items() if s in self._shares})
        if self._stop_level is not None:
            self._peak = self._worth_at_open(bars)
            self._stop_level = None

    def adjust(self, changes: Sequence[Change]) -> None:
        """Only the named stocks are traded, each in the direction that was decided, wherever it opens."""
        for c in changes:
            grows = c.to_weight > c.from_weight
            if c.symbol in self._settled or (grows and self._stop_level == self._rules.cash_at):
                continue
            if not grows and c.symbol not in self._shares:
                self._targets.pop(c.symbol, None)  # the order it takes back was never filled
                continue
            self._targets[c.symbol] = c.to_weight
            self._by_event.add(c.symbol)
            (self._never_sell if grows else self._never_buy).add(c.symbol)
            (self._never_buy if grows else self._never_sell).discard(c.symbol)

    def trade(self, session: Session) -> None:
        if not self._targets and not self._sales:
            return
        opens = {
            symbol: bar.open
            for symbol in (*self._targets, *self._sales)
            if (bar := session.bars.get(symbol)) is not None and bar.open is not None
        }
        for symbol in [s for s in self._sales if s in opens]:
            shares = self._shares[symbol]
            part = self._sales.pop(symbol)
            self._sell(session.day, symbol, shares if part == ONE else _whole_steps(shares * part), opens[symbol], "drawdown")
        if self._targets:
            self._fill_targets(session, opens)

    def _fill_targets(self, session: Session, opens: Mapping[str, Decimal]) -> None:
        worth = self._worth_at_open(session.bars)
        to_buy: Dict[str, Decimal] = {}
        sold = ZERO
        for symbol, weight in self._targets.items():
            price = opens.get(symbol) or self._price.get(symbol)
            gap = worth * weight - (self._shares.get(symbol, ZERO) * price if price else ZERO)
            if gap > 0:
                if symbol not in self._never_buy:
                    to_buy[symbol] = gap
            elif symbol in opens and symbol in self._shares and symbol not in self._never_sell:
                held = self._shares[symbol]
                before = self._cash
                self._sell(session.day, symbol, held if weight == 0 else _whole_steps(-gap / opens[symbol]), opens[symbol], self._why(symbol))
                sold += self._cash - before
        # Orders without a price keep their share of the cash, so later ones are not left out.
        wanted = sum(to_buy.values(), ZERO) * (ONE + self._rules.cost_rate)
        # Once the drawdown rule has fired, stocks may be swapped but their share may not grow again.
        can_spend = self._cash if self._stop_level is None else sold
        scale = min(ONE, can_spend / wanted) if wanted else ONE
        for symbol, amount in to_buy.items():
            if symbol in opens:
                self._buy(session.day, symbol, _whole_steps(amount * scale / opens[symbol]), opens[symbol], self._why(symbol))
        self._targets = {symbol: weight for symbol, weight in self._targets.items() if symbol not in opens}

    def close(self, session: Session) -> None:
        for symbol in {*self._shares, *self._targets}:
            bar = session.bars.get(symbol)
            if bar is None:
                self._missing[symbol] += 1
            else:
                self._missing[symbol] = 0
                self._price[symbol] = bar.close
        # A stock that never came to be priced is not bought; one that is held waits for a settlement.
        for symbol in [s for s in self._targets if s not in self._shares and self._missing[s] >= self._rules.halt_after]:
            del self._targets[symbol]
        value = self._cash + sum((n * self._price[s] for s, n in self._shares.items()), ZERO)
        self._days.append(DayValue(session.day, value, self._cash))
        self._peak = max(self._peak, value)
        if self._drawdown_rule:
            self._check_drawdown(value)

    def _check_drawdown(self, value: Decimal) -> None:
        fall = ONE - value / self._peak
        level = next((x for x in (self._rules.cash_at, self._rules.half_at) if fall >= x), None)
        if level is None or (self._stop_level is not None and level <= self._stop_level):
            return
        self._stop_level = level
        part = ONE if level == self._rules.cash_at else Decimal("0.5")
        self._sales = {s: ONE if self._targets.get(s) == ZERO else part for s in self._shares}
        self._targets = {}

    # --- cash and shares -------------------------------------------------------------------------

    def _pay(self, symbol: str, amount: Decimal) -> None:
        self._cash += amount
        self._paid[symbol] += amount

    def _sell(self, day: date, symbol: str, shares: Decimal, price: Decimal, reason: str) -> None:
        if not shares:
            return
        cost = shares * price * self._rules.cost_rate
        self._cash += shares * price - cost
        left = self._shares[symbol] - shares
        if left:
            self._shares[symbol] = left
        else:
            del self._shares[symbol]
        self._trades.append(Trade(day, symbol, "sell", reason, shares, price, cost))

    def _why(self, symbol: str) -> str:
        return "event" if symbol in self._by_event else "rebalance"

    def _buy(self, day: date, symbol: str, shares: Decimal, price: Decimal, reason: str) -> None:
        if not shares:
            return
        cost = shares * price * self._rules.cost_rate
        self._cash -= shares * price + cost
        self._shares[symbol] = self._shares.get(symbol, ZERO) + shares
        self._price[symbol] = price
        self._trades.append(Trade(day, symbol, "buy", reason, shares, price, cost))

    def _worth_at_open(self, bars: Mapping[str, Bar]) -> Decimal:
        total = self._cash
        for symbol, shares in self._shares.items():
            bar = bars.get(symbol)
            total += shares * (bar.open if bar is not None and bar.open is not None else self._price[symbol])
        return total

    def result(self) -> BookResult:
        return BookResult(
            days=tuple(self._days),
            trades=tuple(self._trades),
            cash=self._cash,
            holdings=tuple(
                Holding(s, n, self._price[s], self._missing[s]) for s, n in sorted(self._shares.items())
            ),
            waiting=tuple(sorted({*self._targets, *self._sales})),
            paid=dict(self._paid),
            stop_level=self._stop_level,
            selling=dict(self._sales),
        )


def _merged(changes: Sequence[Change]) -> List[Change]:
    """Two answers may fill at the same open. What counts is where the first began and where the last ended."""
    found: Dict[str, Change] = {}
    for c in changes:
        found[c.symbol] = replace(c, from_weight=found[c.symbol].from_weight) if c.symbol in found else c
    return [c for c in found.values() if c.from_weight != c.to_weight]


def _whole_steps(shares: Decimal) -> Decimal:
    return shares.quantize(SHARE_STEP, ROUND_DOWN)


def halted(books: Iterable[BookResult], rules: Rules) -> Dict[str, Holding]:
    """Held stocks that have had no price for so long that the user must confirm the last one."""
    return {h.symbol: h for book in books for h in book.holdings if h.missing >= rules.halt_after}
