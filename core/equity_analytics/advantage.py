"""Whether the figures of a company look like those of one with an advantage over its competitors.

A lasting advantage shows as a high return on the money put to work, year after year. The return is on assets less
current liabilities and not on equity, because buying back shares can leave a strong company with next to no equity.
A low return is no proof that there is no advantage: a company may be spending on its growth.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from statistics import median
from typing import Optional, Sequence, Tuple

MOST_YEARS = 10
FEWEST_YEARS = 7
RECENT = 3  # years that are compared with those before them
# Since the end of the latest year. The SEC can lag a year behind with the figures of a company abroad, which matters
# little over ten years, so whoever shows a level has to say up to which year it goes.
OLDEST = timedelta(days=920)
HIGH, GOOD = Decimal(15), Decimal(10)  # percent a year, before tax
NEARLY_ALWAYS, HALF = Decimal("0.8"), Decimal("0.5")  # of the years
WORSE_BY, WORSE_SHARE = Decimal(5), Decimal("0.7")  # points lost, and what is left of the return before
_TENTH = Decimal("0.1")


@dataclass(frozen=True)
class YearOfAccounts:
    """All amounts in one currency."""

    end: date
    operating_profit: Optional[Decimal]
    assets: Decimal
    current_liabilities: Optional[Decimal]
    revenue: Optional[Decimal] = None
    goodwill: Optional[Decimal] = None  # paid for other companies above the value of what they own
    fiscal_year: Optional[int] = None  # as the company calls it, where that is not the year of `end`
    is_estimate: bool = False  # the operating profit, worked out from other lines because the company does not report it


@dataclass(frozen=True)
class YearlyReturn:
    end: date
    fiscal_year: int
    return_pct: Decimal
    margin_pct: Optional[Decimal]


@dataclass(frozen=True)
class Advantage:
    level: str  # "clear", "some", "not_seen", "few_years", or "no_measure" for accounts without the lines it takes, such as those of a bank
    years: Tuple[YearlyReturn, ...] = ()  # oldest first
    high_years: int = 0  # with a return of at least HIGH
    is_falling: bool = False
    # The same count for the business alone. Shown beside the level and never part of it: the money was really spent.
    high_years_without_goodwill: int = 0
    is_estimate: bool = False  # rests on an operating profit that the company did not report itself

    def middle_and_lowest_margin(self) -> Optional[Tuple[Decimal, Decimal]]:
        margins = [y.margin_pct for y in self.years if y.margin_pct is not None]
        return (median(margins).quantize(_TENTH), min(margins)) if len(margins) == len(self.years) and margins else None


def advantage(accounts: Sequence[YearOfAccounts], today: date) -> Advantage:
    rows = sorted(accounts, key=lambda a: a.end)
    if not rows or today - rows[-1].end > OLDEST:
        return Advantage("few_years")
    if rows[-1].current_liabilities is None or all(a.operating_profit is None for a in rows):
        return Advantage("no_measure")
    rows = [a for a in rows if (rows[-1].end - a.end).days < MOST_YEARS * 365.25 - 180]
    returns, years, alone = [], [], 0
    for a in rows:
        capital = a.assets - a.current_liabilities if a.current_liabilities is not None else Decimal(0)
        if a.operating_profit is None or capital <= 0:
            continue
        returns.append(a.operating_profit / capital * 100)
        margin = (a.operating_profit / a.revenue * 100).quantize(_TENTH) if a.revenue and a.revenue > 0 else None
        alone += a.operating_profit > 0 and a.operating_profit * 100 >= HIGH * (capital - (a.goodwill or 0))
        years.append(YearlyReturn(a.end, a.fiscal_year or a.end.year, returns[-1].quantize(_TENTH), margin))
    if len(returns) < FEWEST_YEARS or years[-1].end != rows[-1].end:
        return Advantage("few_years", tuple(years))
    high, good = (sum(r >= least for r in returns) for least in (HIGH, GOOD))
    if high >= NEARLY_ALWAYS * len(returns):
        level = "clear"
    elif high >= HALF * len(returns) or good >= NEARLY_ALWAYS * len(returns):
        level = "some"
    else:
        level = "not_seen"
    before, now = median(returns[:-RECENT]), median(returns[-RECENT:])
    return Advantage(level, tuple(years), high, before > 0 and before - now > WORSE_BY and now < before * WORSE_SHARE, alone, any(a.is_estimate for a in rows))
