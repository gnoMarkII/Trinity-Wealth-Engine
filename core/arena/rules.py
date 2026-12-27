"""When orders fill, when a round may open, and what a portfolio may hold."""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Collection, Dict, List, Mapping, Sequence

from core.arena.models import Pick, Rules
from core.market_calendar import BANGKOK_TZ, NY_TZ, is_us_trading_day

OPEN_TIME = time(9, 30)
# Thai time. The previous US session has closed by 05:00; 20:00 is before the open all year round.
ENTRY_FROM = time(6, 0)
ENTRY_UNTIL = time(20, 0)
USE_OLD_LIST_FROM = time(18, 0)


def next_session(day: date) -> date:
    day += timedelta(days=1)
    while not is_us_trading_day(day):
        day += timedelta(days=1)
    return day


def fill_day(submitted_at: datetime) -> date:
    """The first session whose open comes after the order."""
    there = submitted_at.astimezone(NY_TZ)
    if is_us_trading_day(there.date()) and there.time() < OPEN_TIME:
        return there.date()
    return next_session(there.date())


def month_of(day: date) -> str:
    return day.strftime("%Y-%m")


def entry_day(now: datetime) -> date | None:
    """The session that orders sent now would fill in, when this is a time to open a round."""
    here = now.astimezone(BANGKOK_TZ)
    if not is_us_trading_day(here.date()) or not ENTRY_FROM <= here.time() < ENTRY_UNTIL:
        return None
    return here.date()


def next_entry_day(now: datetime) -> date:
    """The coming day on which a round can open."""
    here = now.astimezone(BANGKOK_TZ)
    if is_us_trading_day(here.date()) and here.time() < ENTRY_UNTIL:
        return here.date()
    return next_session(here.date())


def first_month(now: datetime) -> str:
    """The first month whose opening session can still be entered."""
    day = next_entry_day(now)
    while month_of(previous_session(day)) == month_of(day):
        day = next_session(day)
    return month_of(day)


def previous_session(day: date) -> date:
    day -= timedelta(days=1)
    while not is_us_trading_day(day):
        day -= timedelta(days=1)
    return day


def sessions_between(older: date, newer: date) -> int:
    """Sessions after `older` up to and including `newer`."""
    count = 0
    while older < newer:
        older += timedelta(days=1)
        count += is_us_trading_day(older)
    return count


def violations(
    picks: Sequence[Pick], sectors: Mapping[str, str], allowed: Collection[str], rules: Rules
) -> List[str]:
    """Rules a contestant's new portfolio breaks; empty when it may be traded."""
    found = []
    symbols = [p.symbol for p in picks]
    if len(set(symbols)) != len(symbols):
        found.append("same stock twice")
    if outside := sorted(set(symbols) - set(allowed)):
        found.append(f"not on the list: {', '.join(outside)}")
    if any(p.weight <= 0 for p in picks):
        found.append("weight must be above zero")
    if heavy := [p.symbol for p in picks if p.weight > rules.max_weight]:
        found.append(f"above the limit of one stock: {', '.join(heavy)}")
    if sum((p.weight for p in picks), Decimal(0)) > 1:
        found.append("weights add up to more than the portfolio")
    by_sector: Dict[str, Decimal] = defaultdict(Decimal)
    for p in picks:
        by_sector[sectors.get(p.symbol, "")] += p.weight
    if full := sorted(name for name, weight in by_sector.items() if weight > rules.max_sector):
        found.append(f"above the limit of one sector: {', '.join(full)}")
    return found
