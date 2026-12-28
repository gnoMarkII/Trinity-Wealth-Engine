"""When orders fill, when a round may open, and what a portfolio may hold."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
from typing import Collection, Dict, List, Mapping, Sequence

from core.arena.models import Pick, Rules
from core.market_calendar import BANGKOK_TZ, NY_TZ, is_us_trading_day

OPEN_TIME = time(9, 30)
WEIGHT_STEP = Decimal("0.0001")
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


def _sector_weights(picks: Sequence[Pick], sectors: Mapping[str, str]) -> Dict[str, Decimal]:
    total: Dict[str, Decimal] = defaultdict(Decimal)
    for p in picks:
        total[sectors.get(p.symbol, "")] += p.weight
    return total


def must_not_buy(
    picks: Sequence[Pick], sectors: Mapping[str, str], buyable: Collection[str], rules: Rules
) -> Dict[str, str]:
    """Picks that may only stay or shrink, and why: a price that rose may leave them above a limit."""
    by_sector = _sector_weights(picks, sectors)
    found = {}
    for p in picks:
        sector = sectors.get(p.symbol, "")
        if p.symbol not in buyable:
            found[p.symbol] = "not on the list"
        elif p.weight > rules.max_weight:
            found[p.symbol] = f"above the limit of one stock, {rules.max_weight * 100:f}%"
        elif by_sector[sector] > rules.max_sector:
            found[p.symbol] = f"{sector} adds up to {by_sector[sector] * 100:f}%, limit {rules.max_sector * 100:f}%"
    return found


def cut_to_limits(
    picks: Sequence[Pick], sectors: Mapping[str, str], buyable: Collection[str], rules: Rules, held: Mapping[str, Decimal]
) -> List[Pick]:
    """The same stocks with every weight above a limit brought down to it. What is cut stays in cash."""
    def least(p: Pick) -> Decimal:
        now = held.get(p.symbol, Decimal(0))
        return min(p.weight, max(now, rules.max_weight) if p.symbol in buyable else now)

    cut = [replace(p, weight=least(p)) for p in picks]
    for sector, total in _sector_weights(cut, sectors).items():
        if total > rules.max_sector:
            cut = [
                replace(p, weight=(p.weight * rules.max_sector / total).quantize(WEIGHT_STEP, ROUND_DOWN))
                if sectors.get(p.symbol, "") == sector else p
                for p in cut
            ]
    total = sum((p.weight for p in cut), Decimal(0))
    return [replace(p, weight=(p.weight / total).quantize(WEIGHT_STEP, ROUND_DOWN)) for p in cut] if total > 1 else cut


def violations(
    picks: Sequence[Pick],
    sectors: Mapping[str, str],
    buyable: Collection[str],
    rules: Rules,
    held: Mapping[str, Decimal] = {},
) -> List[str]:
    """Rules a contestant's new portfolio breaks; empty when it may be traded. `held` are its weights today."""
    found = []
    symbols = [p.symbol for p in picks]
    if twice := sorted({s for s in symbols if symbols.count(s) > 1}):
        found.append(f"same stock twice: {', '.join(twice)}")
    if any(p.weight <= 0 for p in picks):
        found.append("weight must be above zero")
    if (total := sum((p.weight for p in picks), Decimal(0))) > 1:
        found.append(f"weights add up to {total * 100:f}%, more than the portfolio")
    weights = {p.symbol: p.weight for p in picks}
    found += [
        f"{symbol}: {why}"
        for symbol, why in must_not_buy(picks, sectors, buyable, rules).items()
        if weights[symbol] > held.get(symbol, Decimal(0))
    ]
    return found
