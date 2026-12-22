"""Quarters follow the company's own fiscal year, not the calendar."""
from datetime import date

import pytest

from tools.market.financials.domain.fiscal_calendar import fiscal_year_of, resolve_fiscal_quarter

JANUARY = [date(2025, 1, 26), date(2026, 1, 25)]
MAY = [date(2025, 5, 31), date(2026, 5, 31)]
JUNE = [date(2026, 6, 30)]
DECEMBER = [date(2025, 12, 31)]
LAST_SATURDAY = [date(2022, 12, 31), date(2023, 12, 30)]
SIXTEEN_WEEK_Q4 = [date(2025, 12, 27)]


@pytest.mark.parametrize(("year_ends", "period_end", "expected"), [
    (JANUARY, date(2025, 10, 26), (2026, 3)),
    (JANUARY, date(2026, 10, 25), (2027, 3)),  # its annual report does not exist yet
    (JANUARY, date(2024, 4, 28), (2025, 1)),
    (JANUARY, date(2023, 10, 29), (2024, 3)),  # before the oldest annual report
    (MAY, date(2026, 2, 28), (2026, 3)),
    (MAY, date(2026, 8, 31), (2027, 1)),
    (MAY, date(2026, 11, 30), (2027, 2)),
    (JUNE, date(2026, 3, 31), (2026, 3)),
    (DECEMBER, date(2026, 9, 30), (2026, 3)),
    (LAST_SATURDAY, date(2023, 4, 1), (2023, 1)),
    (SIXTEEN_WEEK_Q4, date(2025, 9, 6), (2025, 3)),
    ([date(2024, 2, 29)], date(2024, 5, 31), (2025, 1)),
])
def test_quarter_and_year(year_ends, period_end, expected):
    assert resolve_fiscal_quarter(period_end, year_ends) == expected


def test_period_that_is_not_an_interim_quarter_is_refused():
    assert resolve_fiscal_quarter(date(2026, 1, 20), JANUARY) is None
    assert resolve_fiscal_quarter(date(2026, 1, 20), []) is None


def test_year_closing_in_the_first_days_of_january_keeps_the_old_year():
    assert fiscal_year_of(date(2027, 1, 2)) == 2026
    assert fiscal_year_of(date(2026, 1, 25)) == 2026
