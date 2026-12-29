from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D

import pytest

from core.equity_analytics.advantage import YearOfAccounts, advantage

TODAY = date(2027, 1, 4)


def _years(*returns, first=None, owed=D(100), revenue=D(1000)):
    """One year for each return, on a capital of 1,000."""
    first = first or 2027 - len(returns)
    return [
        YearOfAccounts(date(first + i, 12, 31), D(str(r)) * 10, D(1000) + (owed or 0), owed, revenue) for i, r in enumerate(returns)
    ]


@pytest.mark.parametrize("returns, level, high", [
    ([15] * 8 + [2, -4], "clear", 8),
    ([15] * 7 + [2, 2, 2], "some", 7),
    ([15] * 5 + [2] * 5, "some", 5),
    ([14.9] * 8 + [2, 2], "some", 0),
    ([15] * 4 + [2] * 6, "not_seen", 4),
    ([10] * 7 + [9.9] * 3, "not_seen", 0),
    ([20] * 6 + [2], "clear", 6),
])
def test_the_level_counts_the_years_with_a_high_return(returns, level, high):
    found = advantage(_years(*returns), TODAY)
    assert (found.level, found.high_years, len(found.years)) == (level, high, len(returns))


def test_a_level_is_not_rounded_up():
    assert advantage(_years(*[14.96] * 10), TODAY).high_years == 0


def test_only_the_last_ten_years_count():
    found = advantage(_years(*[1] * 5, *[20] * 10), TODAY)
    assert (found.level, len(found.years), found.years[0].end.year) == ("clear", 10, 2017)


def test_a_moving_end_of_the_year_keeps_ten_years():
    years = [YearOfAccounts(date(2026, 12, 26) - timedelta(weeks=52 * i + (i > 4)), D(200), D(1100), D(100)) for i in range(10)]
    assert len(advantage(years, TODAY).years) == 10


def test_too_few_or_old_years_give_no_level():
    assert advantage(_years(*[20] * 6), TODAY).level == "few_years"
    assert advantage(_years(*[20] * 10, first=2015), TODAY).level == "clear"  # the latest year is not there yet
    assert advantage(_years(*[20] * 10, first=2014), TODAY).level == "few_years"
    assert advantage([], TODAY).level == "few_years"
    latest = _years(*[20] * 10)
    latest[-1] = YearOfAccounts(latest[-1].end, None, D(1100), D(100))
    assert advantage(latest, TODAY).level == "few_years"


def test_a_bank_has_no_measure_and_years_without_capital_are_left_out():
    assert advantage(_years(*[20] * 10, owed=None), TODAY).level == "no_measure"
    no_profit = [YearOfAccounts(a.end, None, a.assets, a.current_liabilities) for a in _years(*[20] * 10)]
    assert advantage(no_profit, TODAY).level == "no_measure"
    years = _years(*[20] * 10)
    years[0] = YearOfAccounts(years[0].end, D(200), D(100), D(100))
    assert len(advantage(years, TODAY).years) == 9


@pytest.mark.parametrize("returns, falling", [
    ([20] * 7 + [13, 13, 13], True),
    ([20] * 7 + [14, 14, 14], False),  # 70% is left
    ([12] * 7 + [7, 7, 7], False),  # 5 points and no more
    ([12] * 7 + [-3, 20, -3], True),
    ([-20] * 7 + [-60, -60, -60], False),  # never had a return to lose
])
def test_a_falling_return_is_told(returns, falling):
    assert advantage(_years(*returns), TODAY).is_falling is falling


def test_margins_need_every_year():
    years = _years(*[20] * 9, 5)
    assert advantage(years, TODAY).middle_and_lowest_margin() == (D("20.0"), D("5.0"))
    years[3] = YearOfAccounts(years[3].end, D(200), D(1100), D(100))
    assert advantage(years, TODAY).middle_and_lowest_margin() is None


def test_goodwill_is_counted_beside_the_level_and_never_in_it():
    bought = [replace(a, goodwill=D(500)) for a in _years(*[8] * 7, 7, -1, 20)]
    found = advantage(bought, TODAY)
    assert (found.level, found.high_years, found.high_years_without_goodwill) == ("not_seen", 1, 8)
    all_bought = [replace(a, goodwill=D(1200)) for a in _years(*[1] * 9, -1)]
    assert advantage(all_bought, TODAY).high_years_without_goodwill == 9  # a loss is no return, whatever was paid
    assert advantage(_years(*[20] * 10), TODAY).high_years_without_goodwill == 10


def test_a_worked_out_profit_is_told_and_changes_nothing_else():
    years = _years(*[20] * 10)
    found = advantage([*years[:-1], replace(years[-1], is_estimate=True)], TODAY)
    assert found.is_estimate and replace(found, is_estimate=False) == advantage(years, TODAY)


def test_a_year_has_the_name_the_company_gives_it():
    years = _years(*[20] * 10)
    years[-1] = replace(years[-1], fiscal_year=2025)
    assert [y.fiscal_year for y in advantage(years, TODAY).years[-2:]] == [2025, 2025]
