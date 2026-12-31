"""The value of a bank or another lender. All are made up."""
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import pytest

from core.equity_analytics.bank_value import (
    UNKNOWN_COUNTRY, Lender, careful_upside_pct, in_dollars, is_far_above_the_price, value_lender, values_disagree,
)
from core.equity_analytics.country_risk import THAILAND, UNITED_STATES, US_INFLATION_PCT, CountryRisk, is_table_old

SAFE = CountryRisk("Nowhere", D(0), US_INFLATION_PCT)
RISKY = CountryRisk("Elsewhere", D(3), D(6))
ABROAD = Lender(country=SAFE, trades_in_dollars=True, return_pct=D(10), average_return_pct=D(8))
THAI = Lender(country=THAILAND, trades_in_dollars=False, return_pct=D(9), average_return_pct=None)


def _value(bank, **changed):
    given = {"book_value": D(100), "price": D(80), "dividend": D(4), "risk_free_pct": D(4), "premium_pct": D(5), "beta": D(1)}
    return value_lender(bank, **{**given, **changed})


def test_value_by_hand():
    value = _value(ABROAD)
    # Cost 4 + 5 = 9, growth 2.5: (10 - 2.5) / (9 - 2.5) of the book value, and 5.5 / 6.5 on the average return
    assert round(value.today, 2) == D("115.38")
    assert round(value.today_on_average_return, 2) == D("84.62")
    assert round(value.target_12m, 2) == D("121.77")  # a year at 9 % and without the dividend of 4
    assert value.return_in_price_pct == D("7.7")  # 2.5 + 0.8 * 6.5
    assert (value.lowest, round(value.highest, 2)) == (D(100), D("136.36"))  # at a cost of 10 % and of 8 %
    assert (value.cost_pct, value.beta, value.return_used_pct) == (9, 1, 10)


def test_risk_and_inflation_of_the_country_lower_the_value():
    risk_only = replace(ABROAD, country=replace(SAFE, risk_premium_pct=D(3)))
    both = replace(ABROAD, country=RISKY)
    assert _value(both).today < _value(risk_only).today < _value(ABROAD).today


def test_a_lender_in_the_us_has_nothing_on_top():
    here = _value(replace(ABROAD, country=UNITED_STATES))
    assert here == _value(ABROAD) and (here.cost_pct, here.return_used_pct) == (9, 10)


def test_low_inflation_does_not_raise_a_return():
    assert in_dollars(D(10), D(1)) == D(10)
    assert round(in_dollars(D(20), D(9)), 2) == D("13.26")  # 1.2 * 1.0288 / 1.09


def test_a_thai_bank_is_not_safer_than_the_market_and_does_not_outgrow_the_interest():
    low, market = (_value(THAI, risk_free_pct=D(2), beta=D(beta)) for beta in ("0.4", "1"))
    assert low == market
    # Cost 2 + 5 + 2.07 = 9.07, growth 2 and not 2.5, and the return stays in baht
    assert round(low.today, 2) == D("99.01")
    assert _value(THAI, risk_free_pct=D(2), beta=D("1.5")).today < low.today


def test_a_return_far_above_the_cost_gives_a_reason_and_no_number():
    kept, withheld = (_value(replace(ABROAD, return_pct=D(pct))) for pct in ("28.9", "29.1"))
    assert kept.today is not None and kept.withheld_because is None
    assert withheld.today is None and withheld.target_12m is None
    assert "29%" in withheld.withheld_because and "9%" in withheld.withheld_because


@pytest.mark.parametrize("bank, changed, reason", [
    (replace(ABROAD, country=None), {}, UNKNOWN_COUNTRY),
    (ABROAD, {"book_value": None}, None),
    (ABROAD, {"book_value": D(-5)}, None),
    (replace(ABROAD, return_pct=None), {}, None),
    (replace(ABROAD, return_pct=D(-3)), {}, None),
])
def test_no_value_without_the_figures(bank, changed, reason):
    value = _value(bank, **changed)
    assert (value.today, value.target_12m, value.withheld_because) == (None, None, reason)


def test_the_price_to_book_has_limits():
    assert _value(replace(ABROAD, return_pct=D(1))).today == D(20)
    assert _value(replace(ABROAD, return_pct=D(23)), risk_free_pct=D(3), premium_pct=D(5)).today == D(100) * (D("20.5") / D("5.5"))


@pytest.mark.parametrize("price, today, is_far", [(100, 201, True), (100, 200, False), (100, None, False), (0, 50, False)])
def test_more_than_twice_the_price(price, today, is_far):
    assert is_far_above_the_price(price, today) is is_far


@pytest.mark.parametrize("price, today, average, disagree", [
    (100, 110, 90, True), (100, 90, 110, True), (100, 110, 120, False), (100, 80, 90, False),
    (100, 110, 100, False), (100, 110, None, False), (100, None, 90, False),
])
def test_one_cheap_and_one_dear(price, today, average, disagree):
    assert values_disagree(price, today, average) is disagree


@pytest.mark.parametrize("average, upside", [(D(120), D(40)), (D(100), D("18")), (D(70), D(40))])
def test_the_value_nearer_to_the_price_is_used_where_both_are_on_one_side(average, upside):
    # A price of 100, worth 120 now and 140 in a year at a cost of 10%, so 20 less now is 22 less in a year
    assert careful_upside_pct(D(40), D(100), D(140), D(120), average, D(10)) == upside


def test_the_table_is_old_after_the_next_one_has_come():
    assert not is_table_old(date(2027, 1, 31))
    assert is_table_old(date(2027, 3, 1))
