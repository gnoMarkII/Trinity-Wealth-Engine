"""Where the margin of a company stands against its own past, and what its share price did after earlier highs.

Architecture Layer: core/equity_analytics/ (Pure Domain)

A high is known only after the margin has fallen, so the present is never called one. Few companies have more than four
such falls since 2009: this is a record, not a forecast.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from statistics import median
from typing import List, Literal, Mapping, Optional, Sequence, Tuple

FALL = Decimal(15)  # points from the highest margin
LASTING = 3  # quarters in a row that far down: one large charge (BA, NVDA) is no cycle
LASTING_OF_YEARS = 5  # the same where each point covers four quarters, as one charge is then in four of them
REGAINED = Decimal("0.5")  # this part of the fall, and it is over: a smaller rebound is a pause in the same fall
SAME_LOW = Decimal(1)  # points; of two such lows in one fall the first counts
FAR_FROM_USUAL = Decimal("1.5")  # times between the two prices for the profit; of 42 stocks tried, 3 with cycles are above it
FEWEST_QUARTERS = 20
CYCLES_OF_A_CYCLICAL = 2
SEASONAL = 3  # times; 7.7 for a tax preparer and 6.2 for a garden brand, at most 1.2 for 30 stocks with cycles
NEXT_QUARTER_DAYS = 140  # a longer step between two quarters means that one is missing
YEAR, FIVE_YEARS, TEN_YEARS = 4, 20, 40  # in quarters

Month = Tuple[int, int]  # year and month
ProfitNow = Literal["above_usual", "near_usual", "below_usual", "loss"]


@dataclass(frozen=True)
class Quarter:
    end: date
    known_on: Optional[date]  # when the company announced its results
    revenue: Decimal
    gross_profit: Optional[Decimal] = None
    net_income: Optional[Decimal] = None
    operating_profit: Optional[Decimal] = None


@dataclass(frozen=True)
class Margin:
    end: date
    known_on: Optional[date]  # when the company announced its results
    pct: Decimal


@dataclass(frozen=True)
class Cycle:
    high: Margin
    low: Margin  # the lowest so far when the fall is not over
    is_over: bool


@dataclass(frozen=True)
class PriceResult:
    after_year_pct: Optional[Decimal]
    lowest_pct: Optional[Decimal]


@dataclass(frozen=True)
class NormalEarnings:
    """P/E at the profit of the last four quarters and at two ideas of a usual one. None where that is no profit."""
    now: Optional[Decimal]
    at_average_profit: Optional[Decimal]  # of five years: too high a P/E for a company that has grown much
    at_usual_margin: Optional[Decimal]  # of ten years on today's revenue: too low where the revenue is high for now too

    @property
    def profit_now(self) -> Optional[ProfitNow]:
        """Only far from both ideas of a usual profit is far. None when there is nothing to hold it against."""
        if self.now is None:
            return "loss"
        usual = [value for value in (self.at_average_profit, self.at_usual_margin) if value is not None]
        if not usual:
            return None
        if min(usual) >= self.now * FAR_FROM_USUAL:
            return "above_usual"
        return "below_usual" if self.now >= max(usual) * FAR_FROM_USUAL else "near_usual"


def margins(quarters: Sequence[Quarter]) -> List[Margin]:
    """Oldest first. A margin above 100% comes from two reports that do not count the same things."""
    found = []
    for quarter in sorted(quarters, key=lambda item: item.end):
        if quarter.gross_profit is not None and quarter.revenue > 0 and quarter.gross_profit <= quarter.revenue:
            found.append(Margin(quarter.end, quarter.known_on, quarter.gross_profit / quarter.revenue * 100))
    return found


def is_seasonal(points: Sequence[Margin]) -> bool:
    """Whether the margin comes back every year, so that it is far from that of half a year ago and near that of a year ago."""
    def change(quarters: int) -> Decimal:
        return median([abs(after.pct - before.pct) for before, after in zip(points, points[quarters:])] or [Decimal(0)])

    return change(YEAR // 2) > change(YEAR) * SEASONAL


def yearly_operating_margins(quarters: Sequence[Quarter]) -> List[Margin]:
    """Of the four quarters to each end, for companies without a gross profit or with a season: a single quarter moves with the season
    (airlines) and with every write-off (oil)."""
    known = sorted((item for item in quarters if item.operating_profit is not None and item.revenue > 0), key=lambda item: item.end)
    found = []
    for year in zip(known, known[1:], known[2:], known[3:]):
        if len(_without_a_gap(year)) == YEAR:
            revenue = sum(item.revenue for item in year)
            found.append(Margin(year[-1].end, year[-1].known_on, sum(item.operating_profit for item in year) / revenue * 100))
    return found


def cycles(points: Sequence[Margin], lasting: int = LASTING) -> List[Cycle]:
    found: List[Cycle] = []
    high: Optional[Margin] = None
    fall: List[Margin] = []  # every quarter since the high, once the margin has fallen enough
    lowest = Decimal(0)
    for index, point in enumerate(points):
        if high is None or not fall and point.pct > high.pct:
            high = point
        elif fall or _has_fallen(high, points[index:index + lasting], lasting):
            lowest = min(lowest, point.pct) if fall else point.pct
            fall.append(point)
            if point.pct - lowest >= (high.pct - lowest) * REGAINED:
                found.append(Cycle(high, _first_low(fall, lowest), True))
                high, fall = point, []
    if high is not None and fall:
        found.append(Cycle(high, _first_low(fall, lowest), False))
    return found


def _has_fallen(high: Margin, quarters: Sequence[Margin], lasting: int) -> bool:
    return len(quarters) == lasting and all(high.pct - quarter.pct >= FALL for quarter in quarters)


def _first_low(fall: Sequence[Margin], lowest: Decimal) -> Margin:
    return next(point for point in fall if point.pct - lowest <= SAME_LOW)


def follows_a_gap(before: Margin, after: Margin) -> bool:
    return (after.end - before.end).days > NEXT_QUARTER_DAYS


def beats_pct(points: Sequence[Margin]) -> Optional[Decimal]:
    """The percent of the earlier quarters that had a lower margin than the newest."""
    *before, now = points
    return Decimal(sum(point.pct < now.pct for point in before)) / len(before) * 100 if before else None


def price_result(cycle: Cycle, closes: Mapping[Month, Decimal]) -> PriceResult:
    """From the close of the month in which the highest margin was announced: to a year later, and to the lowest close
    of a month until then or until the lowest margin was announced, whichever is later."""
    if cycle.high.known_on is None:
        return PriceResult(None, None)
    begin = (cycle.high.known_on.year, cycle.high.known_on.month)
    start, year_later = closes.get(begin), (begin[0] + 1, begin[1])
    if not start:
        return PriceResult(None, None)
    low_known_on = cycle.low.known_on
    until = max(year_later, (low_known_on.year, low_known_on.month)) if low_known_on else year_later
    later = closes.get(year_later)
    between = [close for month, close in closes.items() if begin < month <= until]
    return PriceResult(
        None if later is None else (later / start - 1) * 100,
        (min(between) / start - 1) * 100 if between else None,
    )


def normal_earnings(quarters: Sequence[Quarter], market_value: Decimal) -> Optional[NormalEarnings]:
    """`market_value` is in the currency of the accounts. None without four quarters in a row."""
    known = _without_a_gap([item for item in quarters if item.net_income is not None and item.revenue > 0])
    if len(known) < YEAR:
        return None

    def at(profit: Decimal) -> Optional[Decimal]:
        return market_value / profit if profit > 0 else None

    profits = [item.net_income for item in known]
    usual = median(item.net_income / item.revenue for item in known[-TEN_YEARS:])
    revenue = sum((item.revenue for item in known[-YEAR:]), Decimal(0))
    return NormalEarnings(
        at(sum(profits[-YEAR:], Decimal(0))),
        at(sum(profits[-FIVE_YEARS:], Decimal(0)) / 5) if len(known) >= FIVE_YEARS else None,
        at(revenue * usual) if len(known) >= FIVE_YEARS else None,
    )


def _without_a_gap(quarters: Sequence[Quarter]) -> List[Quarter]:
    """The newest quarters, back to the first one that is missing."""
    ordered = sorted(quarters, key=lambda item: item.end)
    start = 0
    for index, (before, after) in enumerate(zip(ordered, ordered[1:]), 1):
        if (after.end - before.end).days > NEXT_QUARTER_DAYS:
            start = index
    return ordered[start:]
