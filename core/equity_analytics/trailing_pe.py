"""Trailing twelve-month EPS and P/E history from quarterly reported EPS.

Architecture Layer: core/equity_analytics (pure domain).

Each figure uses only the quarters already announced on that day, so past P/E ratios are what an
investor could have seen then. A missing quarter makes the figure unavailable; it is never estimated.
"""
from bisect import bisect_left
from datetime import date
from decimal import Decimal
from typing import Optional, Sequence, Tuple

from core.portfolio.open_position import OpenPurchase

_QUARTERS = 4
# Announcements of consecutive quarters are about 91 days apart. Outside this range a quarter is
# missing or repeated, or the company does not report quarterly.
_MIN_REPORT_GAP_DAYS = 45
_MAX_REPORT_GAP_DAYS = 140
_FIVE_YEARS_MIN_DAYS = 1735  # 4.75 years: allows for the provider starting its window late
_MIN_COVERAGE = Decimal("0.9")


class ReportedEpsHistory:
    """Quarterly reported EPS by announcement date; None marks a quarter without a figure."""

    def __init__(self, reports: Sequence[Tuple[date, Optional[Decimal]]]) -> None:
        self._reports = sorted(reports, key=lambda report: report[0])
        self._dates = [day for day, _ in self._reports]

    def trailing_eps(self, as_of: date) -> Optional[Decimal]:
        """Sum of the last four quarters announced before `as_of`, or None if any is missing."""
        end = bisect_left(self._dates, as_of)
        window = self._reports[max(0, end - _QUARTERS):end]
        if len(window) < _QUARTERS or (as_of - window[-1][0]).days > _MAX_REPORT_GAP_DAYS:
            return None
        for (earlier, _), (later, _) in zip(window, window[1:]):
            if not _MIN_REPORT_GAP_DAYS <= (later - earlier).days <= _MAX_REPORT_GAP_DAYS:
                return None
        values = [eps for _, eps in window if eps is not None]
        return sum(values, Decimal("0")) if len(values) == _QUARTERS else None

    def trailing_pe(self, as_of: date, price: Decimal) -> Optional[Decimal]:
        """P/E on that day; None when trailing EPS is unknown or not positive."""
        eps = self.trailing_eps(as_of)
        return price / eps if eps is not None and eps > 0 else None

    def purchase_pe(self, purchases: Sequence[OpenPurchase], average_cost: Decimal) -> Optional[Decimal]:
        """P/E paid: average cost over the unit-weighted trailing EPS known at each purchase."""
        weighted = Decimal("0")
        for purchase in purchases:
            eps = self.trailing_eps(purchase.day)
            if eps is None:
                return None
            weighted += eps * purchase.units
        if weighted <= 0:
            return None
        return average_cost * sum((p.units for p in purchases), Decimal("0")) / weighted

    def five_year_pe_high(self, closes: Sequence[Tuple[date, Decimal]]) -> Optional[Decimal]:
        """Highest daily P/E over five years of closes, or None when the history is too incomplete."""
        if not closes or (closes[-1][0] - closes[0][0]).days < _FIVE_YEARS_MIN_DAYS:
            return None
        known = sum(1 for day, _ in closes if self.trailing_eps(day) is not None)
        if Decimal(known) < _MIN_COVERAGE * len(closes):
            return None
        ratios = [self.trailing_pe(day, close) for day, close in closes]
        return max((ratio for ratio in ratios if ratio is not None), default=None)
