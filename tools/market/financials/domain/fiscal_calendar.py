"""Fiscal year and quarter of a reporting period, derived from the company's own year-end dates."""
from datetime import date, timedelta
from typing import Iterable, Optional

_QUARTER_DAYS = 365.25 / 4


def parse_period_date(value: object) -> Optional[date]:
    """Return the date in the first ten characters of an ISO value, or None."""
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def fiscal_year_of(year_end: date) -> int:
    """Name a fiscal year after the year it ends in.

    A 52/53-week year can close in the first days of January; it still belongs to the year before.
    """
    return (year_end - timedelta(days=7)).year


def _in_year(day: date, year: int) -> date:
    try:
        return day.replace(year=year)
    except ValueError:  # 29 February
        return day.replace(year=year, day=28)


def resolve_fiscal_period(period_end: date, year_ends: Iterable[date]) -> Optional[tuple[int, int]]:
    """Return (fiscal_year, quarter 1-4) for a quarter's end date, or None without any known year end.

    ``year_ends`` are the period ends of the company's annual reports. A quarter outside the
    reported years is measured against the nearest known year end moved by whole years.
    """
    known = sorted(year_ends)
    if not known:
        return None
    following = next((end for end in known if end > period_end), None)
    if following is None or (following - period_end).days > 366:
        anchor = following or known[-1]
        following = next(
            end
            for end in (_in_year(anchor, period_end.year + offset) for offset in range(3))
            if end > period_end
        )
    quarter = 4 - round((following - period_end).days / _QUARTER_DAYS)
    if quarter == 0:  # a full year is left: this quarter closed the year before
        return fiscal_year_of(period_end), 4
    return fiscal_year_of(following), quarter


def resolve_fiscal_quarter(period_end: date, year_ends: Iterable[date]) -> Optional[tuple[int, int]]:
    """Return (fiscal_year, quarter 1-3) for a 10-Q period, or None when it fits no fiscal year."""
    resolved = resolve_fiscal_period(period_end, year_ends)
    return resolved if resolved and resolved[1] != 4 else None
