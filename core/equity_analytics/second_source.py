"""Whether two sources that do not copy each other agree on a company's revenue, profits, operating cash flow and share count.

Architecture Layer: core/equity_analytics/ (Pure Domain)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import List, Literal, Mapping, Optional, Tuple

from core.equity_analytics.company_facts import EARNINGS_TOLERANCE

# Of 40 companies compared in December 2026, definitions explain up to 4 % of revenue; the next one, 8 %, was wrong.
AMOUNT_TOLERANCE = Decimal("0.05")
# A company can buy back or issue up to a tenth of its shares between two reports.
SHARES_TOLERANCE = Decimal("0.10")
SAME_YEAR = timedelta(days=10)  # one source rounds a year that ends on a Saturday to the end of the month

Figure = Literal["revenue", "operating_profit", "profit", "cash_flow", "shares"]
Yearly = Mapping[date, Decimal]
# Sources need a few days for a new report
DAYS_TO_CATCH_UP = timedelta(days=7)


@dataclass(frozen=True)
class FiledFigures:
    """What the company itself filed: the amounts of a full year or of four quarters, by the day they end."""

    currency: str
    revenue: Yearly
    net_income: Yearly
    # The newest count of each kind: the cover page, the balance sheet, the average of the last quarter.
    # Empty when they count ordinary shares while an ADR is what trades.
    share_counts: Tuple[Decimal, ...] = ()
    operating_profit: Yearly = field(default_factory=dict)
    operating_cash_flow: Yearly = field(default_factory=dict)
    newest_period_end: Optional[date] = None
    newest_filed_on: Optional[date] = None


@dataclass(frozen=True)
class FourQuartersInUse:
    end: date
    revenue: Optional[Decimal] = None
    net_income: Optional[Decimal] = None
    operating_profit: Optional[Decimal] = None  # see FiguresInUse
    operating_cash_flow: Optional[Decimal] = None


@dataclass(frozen=True)
class FiguresInUse:
    """What the app calculates with."""

    currency: Optional[str] = None
    year_end: Optional[date] = None
    revenue: Optional[Decimal] = None
    net_income: Optional[Decimal] = None
    # Only when it is meant to be the filed one: some companies file none, and the source works one out.
    operating_profit: Optional[Decimal] = None
    operating_cash_flow: Optional[Decimal] = None
    last_four_quarters: Optional[FourQuartersInUse] = None
    shares: Optional[Decimal] = None
    # The profit divided by the profit per share, which gives the count behind the source's own per-share figures.
    shares_by_earnings: Optional[Decimal] = None


@dataclass(frozen=True)
class Difference:
    figure: Figure
    percent: int  # how far the figure in use is above (+) or below (-) the filed one


@dataclass(frozen=True)
class Comparison:
    compared: Tuple[Figure, ...]
    differences: Tuple[Difference, ...]


def _filed_for(filed: Yearly, end: date) -> Optional[Decimal]:
    near = [day for day in filed if abs(day - end) <= SAME_YEAR]
    return filed[min(near, key=lambda day: abs(day - end))] if near else None


def _off(used: Decimal, filed: Decimal) -> Decimal:
    return (used - filed) / abs(filed)


def compare(used: FiguresInUse, filed: FiledFigures) -> Comparison:
    """Compare the newest year and the last four quarters in use, and the share count of today. An earlier year proves
    nothing: after a business is sold, one source restates it and the other keeps what was filed then."""
    compared: List[Figure] = []
    differences: List[Difference] = []

    def note(figure: Figure, off: Decimal, tolerance: Decimal) -> None:
        compared.append(figure)
        if abs(off) > tolerance:
            differences.append(Difference(figure, int((off * 100).to_integral_value())))

    if used.year_end and used.currency and used.currency == filed.currency:
        year = FourQuartersInUse(used.year_end, used.revenue, used.net_income, used.operating_profit, used.operating_cash_flow)
        periods = [year, used.last_four_quarters] if used.last_four_quarters else [year]
        amounts: Tuple[Tuple[Figure, List[Optional[Decimal]], Yearly], ...] = (
            ("revenue", [p.revenue for p in periods], filed.revenue),
            ("operating_profit", [p.operating_profit for p in periods], filed.operating_profit),
            ("profit", [p.net_income for p in periods], filed.net_income),
            ("cash_flow", [p.operating_cash_flow for p in periods], filed.operating_cash_flow),
        )
        for figure, in_use, filed_amounts in amounts:
            offs = [
                _off(amount, reported) for period, amount in zip(periods, in_use)
                if amount is not None and (reported := _filed_for(filed_amounts, period.end))
            ]
            if offs:
                note(figure, max(offs, key=abs), AMOUNT_TOLERANCE)

    counts = [count for count in filed.share_counts if count > 0]
    if used.shares and counts:
        nearest = min((_off(used.shares, count) for count in counts), key=abs)
        by_earnings = used.shares_by_earnings
        # After a split, or when an ADR stands for several shares, the filed count is in another unit.
        # The profit per share is in the unit that trades, so it can tell that from a wrong count.
        if by_earnings and abs(_off(used.shares, by_earnings)) <= EARNINGS_TOLERANCE:
            nearest = Decimal(0)
        note("shares", nearest, SHARES_TOLERANCE)
    return Comparison(tuple(compared), tuple(differences))


def newer_filed_period(used: FiguresInUse, filed: FiledFigures, today: date) -> Optional[date]:
    """The end of a period that the company filed some time ago and that is not in use yet."""
    if used.year_end is None or filed.newest_period_end is None or filed.newest_filed_on is None:
        return None
    in_use = max(used.year_end, used.last_four_quarters.end) if used.last_four_quarters else used.year_end
    is_late = filed.newest_period_end - in_use > SAME_YEAR and today - filed.newest_filed_on >= DAYS_TO_CATCH_UP
    return filed.newest_period_end if is_late else None
