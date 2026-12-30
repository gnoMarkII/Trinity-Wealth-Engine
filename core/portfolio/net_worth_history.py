"""Net worth at the end of each month, from the amounts known on different days."""
from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Iterable, Optional, Sequence

from core.portfolio.net_worth import DatedAmount, ItemKind, NetWorthItem

_ZERO = Decimal("0")


@dataclass(frozen=True)
class Track:
    """One portfolio, asset or debt over time. Before its first amount its value is not known."""

    name: str
    kind: ItemKind
    amounts: Sequence[DatedAmount]  # oldest first

    def at(self, day: date) -> Optional[Decimal]:
        """The latest amount known on a day."""
        return next((a.amount_thb for a in reversed(self.amounts) if a.day <= day), None)


@dataclass(frozen=True)
class MonthPoint:
    day: date  # the last day of the month, or today
    assets_thb: Decimal
    debts_thb: Decimal
    # Counted from this month on: the total moves by them without anything gained or lost
    started: list[str] = field(default_factory=list)

    @property
    def net_thb(self) -> Decimal:
        return self.assets_thb - self.debts_thb


@dataclass(frozen=True)
class MonthlyWorth:
    points: list[MonthPoint]
    # Since the end of the month before, over what was known then; None without a month before
    change_thb: Optional[Decimal]


def item_track(item: NetWorthItem) -> Track:
    end = [DatedAmount(item.closed_on, _ZERO)] if item.closed_on else []
    # Closed on the day of its last amount: that day it no longer counts
    return Track(item.name, item.kind, [a for a in item.worth_by_day if a.day != item.closed_on] + end)


def coop_amounts(trades: Iterable[tuple[date, str, Decimal, Decimal]], before: date) -> list[DatedAmount]:
    """What cooperative shares were worth after each trade before a day; their price never moves.

    Args:
        trades: Day, symbol, units (negative when given back) and price of each trade.
    """
    held: dict[str, Decimal] = {}
    price: dict[str, Decimal] = {}
    worth: dict[date, Decimal] = {}
    for day, symbol, units, paid in sorted(trades, key=lambda trade: trade[0]):
        if day >= before:
            break
        held[symbol] = held.get(symbol, _ZERO) + units
        price[symbol] = paid
        worth[day] = sum((held[s] * price[s] for s in held), _ZERO)
    return [DatedAmount(day, amount) for day, amount in worth.items()]


def _month_ends(start: date, today: date) -> list[date]:
    days = []
    day = start
    while (day.year, day.month) < (today.year, today.month):
        end = day.replace(day=monthrange(day.year, day.month)[1])
        days.append(end)
        day = end + timedelta(days=1)
    return [*days, today]


def by_month(tracks: Sequence[Track], start: date, today: date) -> MonthlyWorth:
    """The worth at each month's end from the month of ``start`` on, and today's."""
    points: list[MonthPoint] = []
    change: Optional[Decimal] = None
    previous: Optional[date] = None
    for day in _month_ends(start, today):
        total = {"asset": _ZERO, "debt": _ZERO}
        started: list[str] = []
        change = None if previous is None else _ZERO
        for track in tracks:
            value = track.at(day)
            if value is None:
                continue
            total[track.kind] += value
            if previous is None or change is None:
                continue
            earlier = track.at(previous)
            if earlier is None:
                # One that began at zero was really new; any other was there before it was entered
                if track.amounts[0].amount_thb:
                    started.append(track.name)
                    continue
                earlier = _ZERO
            change += value - earlier if track.kind == "asset" else earlier - value
        points.append(MonthPoint(day, total["asset"], total["debt"], started))
        previous = day
    return MonthlyWorth(points, change)
