from datetime import date
from decimal import Decimal as D

import pytest

from core.equity_analytics.second_source import Difference, FiguresInUse, FiledFigures, FourQuartersInUse, compare, newer_filed_period

END = date(2025, 12, 31)


def _filed(revenue=100, profit=20, shares=(50,), end=END, currency="USD"):
    return FiledFigures(currency, {end: D(revenue)}, {end: D(profit)}, tuple(D(n) for n in shares))


def _used(revenue=100, profit=20, shares=50, **more):
    return FiguresInUse(**{"currency": "USD", "year_end": END, "revenue": D(revenue), "net_income": D(profit), "shares": D(shares), **more})


def test_equal_figures():
    found = compare(_used(), _filed())
    assert (found.compared, found.differences) == (("revenue", "profit", "shares"), ())


@pytest.mark.parametrize("change, differs", [
    ({"revenue": 105}, ()), ({"revenue": 106}, (Difference("revenue", 6),)), ({"revenue": 94}, (Difference("revenue", -6),)),
    ({"profit": 21}, ()), ({"profit": 18}, (Difference("profit", -10),)), ({"profit": -20}, (Difference("profit", -200),)),
    ({"shares": 55}, ()), ({"shares": 25}, (Difference("shares", -50),)),
    ({"revenue": 130, "shares": 60}, (Difference("revenue", 30), Difference("shares", 20))),
])
def test_only_a_large_difference_counts(change, differs):
    assert compare(_used(**change), _filed()).differences == differs


def test_an_operating_profit_without_special_charges_is_noticed():
    filed = FiledFigures("USD", {END: D(100)}, {END: D(20)}, (), {END: D(28)})
    assert compare(_used(operating_profit=D(30)), filed).differences == (Difference("operating_profit", 7),)
    assert compare(_used(operating_profit=D(28)), filed).compared == ("revenue", "operating_profit", "profit")
    assert compare(_used(), filed).compared == ("revenue", "profit")  # the company files none


def test_the_operating_cash_flow_is_compared():
    filed = FiledFigures("USD", {}, {}, operating_cash_flow={END: D(40)})
    assert compare(_used(operating_cash_flow=D(30)), filed).differences == (Difference("cash_flow", -25),)
    assert compare(_used(operating_cash_flow=D(41)), filed).differences == ()


def test_a_loss_is_compared_by_its_size():
    assert compare(_used(profit=-30), _filed(profit=-20)).differences == (Difference("profit", -50),)
    assert compare(_used(profit=-20), _filed(profit=-20)).differences == ()


def test_the_end_of_a_year_may_differ_by_days_but_not_by_a_year():
    assert compare(_used(revenue=200), _filed(end=date(2025, 12, 27))).differences == (Difference("revenue", 100),)
    assert compare(_used(revenue=200), _filed(end=date(2024, 12, 31))).compared == ("shares",)


@pytest.mark.parametrize("used", [_used(currency="EUR"), _used(currency=None), _used(year_end=None)])
def test_amounts_need_the_same_currency_and_a_year(used):
    assert compare(used, _filed(revenue=1)).compared == ("shares",)


def test_nothing_to_compare():
    assert compare(FiguresInUse(), _filed()).compared == ()
    assert compare(_used(), FiledFigures("", {}, {})).compared == ()


def test_one_kind_of_share_count_that_agrees_is_enough():
    assert compare(_used(shares=50), _filed(shares=(20, 51))).differences == ()
    assert compare(_used(shares=50), _filed(shares=(20, 30))).differences == (Difference("shares", 67),)


def test_a_filed_count_in_another_unit_is_told_from_a_wrong_count():
    # Split ten for one since the last report: the profit per share is already in new shares
    assert compare(_used(shares=500, shares_by_earnings=D(510)), _filed()).differences == ()
    # One share class counted out of two: the profit per share shows all of them
    assert compare(_used(shares=25, shares_by_earnings=D(50)), _filed()).differences == (Difference("shares", -50),)


QUARTER = date(2026, 9, 30)


def test_the_last_four_quarters_are_compared_too():
    filed = FiledFigures("USD", {END: D(100), QUARTER: D(120)}, {END: D(20)})
    quarters = FourQuartersInUse(QUARTER, revenue=D(90), net_income=D(5))
    found = compare(_used(last_four_quarters=quarters), filed)
    assert found.differences == (Difference("revenue", -25),)  # the year agrees; nothing filed for the other profit
    assert found.compared == ("revenue", "profit")


def test_the_larger_difference_of_the_two_periods_is_given_once():
    filed = FiledFigures("USD", {END: D(100), QUARTER: D(100)}, {})
    quarters = FourQuartersInUse(QUARTER, revenue=D(110))
    assert compare(_used(revenue=70, last_four_quarters=quarters), filed).differences == (Difference("revenue", -30),)


@pytest.mark.parametrize("in_use, filed_on, today, newer", [
    (date(2026, 6, 30), date(2026, 11, 1), date(2026, 11, 8), QUARTER),
    (date(2026, 6, 30), date(2026, 11, 1), date(2026, 11, 7), None),  # the source still has time
    (date(2026, 9, 27), date(2026, 11, 1), date(2026, 12, 8), None),  # the same quarter
    (None, date(2026, 11, 1), date(2026, 11, 8), QUARTER),  # only the year is in use
    (date(2026, 6, 30), None, date(2026, 11, 8), None),
])
def test_a_newer_report_that_is_not_in_use(in_use, filed_on, today, newer):
    filed = FiledFigures("USD", {}, {}, newest_period_end=QUARTER, newest_filed_on=filed_on)
    used = _used(last_four_quarters=in_use and FourQuartersInUse(in_use))
    assert newer_filed_period(used, filed, today) == newer


def test_a_fund_is_not_behind():
    assert newer_filed_period(FiguresInUse(), FiledFigures("", {}, {}), END) is None
