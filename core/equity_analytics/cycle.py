"""Is the margin of today the peak of a cycle that has ended in a loss before?

Architecture Layer: core/equity_analytics/ (Pure Domain)

Makers of memory chips earn three quarters of their revenue in one year and lose a third of it in another. A valuation
that carries the good year on forever is far too high, and three or four years of accounts can show only the way up.
The limits come from two such companies (MU and SK Hynix in 2026), and of some 200 others none met them: a guard
against the worst case, not a forecast of when the cycle turns.
"""
from __future__ import annotations

from decimal import Decimal
from statistics import median
from typing import Optional, Sequence

FALL = Decimal(30)  # points of margin from one year to the next, from a profit to a loss
HIGH = Decimal("1.5")  # times the middle of the years
YEARS = 10
FEWEST_YEARS = 4


def is_high(margins: Sequence[Decimal], now: Decimal) -> bool:
    return len(margins) >= FEWEST_YEARS and now > 0 and now >= median(margins[-YEARS:]) * HIGH


def margin_after_the_peak(margins: Sequence[Decimal], now: Decimal) -> Optional[Decimal]:
    """The middle of the last ten years, in percent, or None when today is no such peak. `margins` are of full years,
    oldest first."""
    years = margins[-YEARS:]
    if not is_high(years, now):
        return None
    fell_into_a_loss = any(before > 0 > after and before - after >= FALL for before, after in zip(years, years[1:]))
    middle = median(years)
    return middle if fell_into_a_loss and middle > 0 else None
