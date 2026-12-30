from datetime import date
from decimal import Decimal

import pytest

from core.equity_analytics.filed_facts import FiledAmount, balance_at, last_four_quarters, latest_filed

END = date(2026, 9, 30)


def _amount(start, end, amount, tag="A", filed=""):
    return FiledAmount(tag, date.fromisoformat(start) if start else None, date.fromisoformat(end), Decimal(amount), filed)


YEAR = _amount("2025-01-01", "2025-12-31", 400)
NINE_MONTHS = _amount("2026-01-01", "2026-09-30", 360)
YEAR_AGO = _amount("2025-01-01", "2025-09-30", 290)
QUARTER = _amount("2026-07-01", "2026-09-30", 130)
QUARTER_YEAR_AGO = _amount("2025-07-01", "2025-09-30", 100)


def _totals(line, end=END):
    return [total.amount for total in last_four_quarters(line, end)]


def test_the_last_year_plus_the_new_part_less_the_same_part_a_year_before():
    total, = last_four_quarters({"A": [QUARTER, QUARTER_YEAR_AGO, YEAR, NINE_MONTHS, YEAR_AGO]}, END)
    assert (total.amount, total.parts) == (470, (YEAR, NINE_MONTHS, YEAR_AGO))


def test_a_full_year_to_that_day_is_used_as_it_is():
    assert _totals({"A": [YEAR, NINE_MONTHS, YEAR_AGO]}, date(2025, 12, 31)) == [400]
    twelve_months = _amount("2025-10-01", "2026-09-30", 471)
    assert _totals({"A": [YEAR, NINE_MONTHS, YEAR_AGO, twelve_months]}) == [471]


@pytest.mark.parametrize("missing", [YEAR, NINE_MONTHS, YEAR_AGO])
def test_no_total_without_every_part(missing):
    assert _totals({"A": [part for part in (YEAR, NINE_MONTHS, YEAR_AGO) if part is not missing]}) == []


def test_weeks_instead_of_calendar_months():
    line = {"A": [
        _amount("2025-01-26", "2026-01-31", 400),  # 53 weeks
        _amount("2026-02-01", "2026-10-31", 360), _amount("2025-01-26", "2025-10-25", 290),
    ]}
    assert _totals(line, date(2026, 10, 31)) == [470]


@pytest.mark.parametrize("same_part, expected", [(290, [470]), (300, [])])
def test_a_year_under_another_name_counts_only_when_both_names_mean_the_same(same_part, expected):
    line = {
        "A": [NINE_MONTHS, YEAR_AGO],
        "B": [_amount("2025-01-01", "2025-12-31", 400, "B"), _amount("2025-01-01", "2025-09-30", same_part, "B")],
    }
    assert _totals(line) == expected


def test_a_later_report_has_the_last_word():
    first, corrected = (_amount("2025-01-01", "2025-12-31", n, filed=f) for n, f in ((400, "2026-02-01"), (390, "2026-05-01")))
    assert latest_filed([corrected, first]) == [corrected]


def test_a_balance_of_another_day_is_not_used():
    line = {"A": [_amount(None, "2022-05-31", 0)], "B": [_amount(None, "2026-09-30", 125, "B")]}
    assert balance_at(line, END).amount == 125
    assert balance_at({"A": line["A"]}, END) is None
