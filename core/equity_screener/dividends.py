"""What a company's own payments say about its dividend: years of growth, and whether it was cut lately."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from statistics import median
from typing import Dict, List, Optional, Sequence

from core.equity_screener.models import DividendPayment

PER_YEAR = (1, 2, 4, 12)
YEAR = timedelta(days=365)
# Payments move by some weeks from one year to the next.
SAME_SEASON = timedelta(days=45)
SPECIAL_RATIO = 2
MIN_RISE = Decimal("0.001")  # split-adjusted amounts are rounded
CUT_TOLERANCE = Decimal("0.05")
# The exchange rate alone can move the dollar amount this much when a company decides in another currency.
CURRENCY_TOLERANCE = Decimal("0.10")


@dataclass(frozen=True)
class DividendRecord:
    years_of_growth: int  # finished calendar years in a row
    was_cut: bool


def _frequency(gaps: Sequence[int]) -> Optional[int]:
    """Payments a year; the middle gap ignores an extra payment between two regular ones."""
    if not gaps:
        return None
    per_year = Decimal(365) / max(Decimal(median(gaps)), Decimal(1))
    return min(PER_YEAR, key=lambda n: max(per_year / n, n / per_year))


def _regular(amounts: Sequence[Decimal]) -> Decimal:
    """Average payment without special ones; an interim and a final payment both count."""
    kept = [a for a in amounts if len(amounts) < 3 or a <= SPECIAL_RATIO * median(amounts)]
    return sum(kept, Decimal(0)) / len(kept)


def _yearly_rates(payments: Sequence[DividendPayment]) -> Dict[int, Decimal]:
    amounts: Dict[int, List[Decimal]] = defaultdict(list)
    gaps: Dict[int, List[int]] = defaultdict(list)
    for before, p in zip((None, *payments), payments):
        amounts[p.paid_on.year].append(p.amount)
        if before is not None:
            gaps[p.paid_on.year].append((p.paid_on - before.paid_on).days)
    rates = {year: (_regular(paid), _frequency(gaps[year])) for year, paid in amounts.items()}
    return {year: amount * frequency for year, (amount, frequency) in rates.items() if frequency is not None}


def _was_cut(payments: Sequence[DividendPayment], gaps: Sequence[int], usual: int, tolerance: Decimal) -> bool:
    """True when the latest payment is below the one of the same season a year earlier."""
    last = payments[-1].paid_on
    before = [i for i, p in enumerate(payments) if abs(last - YEAR - p.paid_on) <= SAME_SEASON]
    earlier_usual = _frequency(gaps[max(0, before[0] - 4) : before[0]]) if before else None
    if earlier_usual is None:
        return False
    now = max(p.amount for p in payments if last - p.paid_on <= SAME_SEASON) * usual
    then = min(payments[i].amount for i in before)
    around = [p.amount for p in payments[max(0, before[-1] + 1 - earlier_usual) : before[-1] + 1]]
    if len(around) >= 3 and then > SPECIAL_RATIO * median(around):  # the payment a year ago held a special one
        then = median(a for a in around if a <= SPECIAL_RATIO * median(around))
    return now < then * earlier_usual * (1 - tolerance)


def dividend_record(payments: Sequence[DividendPayment], as_of: date, in_dollars: bool) -> Optional[DividendRecord]:
    """None when the payments known are too few or stopped, which the source also shows for some that still pay.

    A company that decides in another currency may slip a little in any one year, but must have risen over the run.
    """
    known = sorted((p for p in payments if p.amount > 0 and p.paid_on <= as_of), key=lambda p: p.paid_on)
    gaps = [(b.paid_on - a.paid_on).days for a, b in zip(known, known[1:])]
    usual = _frequency(gaps[-4:])
    if usual is None or (as_of - known[-1].paid_on).days > 365 / usual + 2 * SAME_SEASON.days:
        return None
    rates = _yearly_rates(known)
    newest = as_of.year - 1
    run = 0
    while newest - run in rates and newest - run - 1 in rates:
        needed = 1 + MIN_RISE if in_dollars else 1 - CURRENCY_TOLERANCE
        if rates[newest - run] < rates[newest - run - 1] * needed:
            break
        run += 1
    while run and rates[newest] < rates[newest - run] * (1 + MIN_RISE):
        run -= 1
    return DividendRecord(run, _was_cut(known, gaps, usual, CUT_TOLERANCE if in_dollars else CURRENCY_TOLERANCE))
