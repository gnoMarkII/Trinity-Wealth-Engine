from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D

from core.equity_analytics.cyclical_footing import Balance, BookValue, DebtLoad, Prices, book_value, debt_load

ENDS = [date(2020 + index // 4, 3 * (index % 4) + 1, 28) for index in range(24)]
BALANCES = [Balance(end, end, D(100), D(10), end) for end in ENDS]
CLOSES = {(end.year, end.month): D(10 + index) for index, end in enumerate(ENDS)}


def test_each_quarter_is_at_its_own_price_and_equity():
    found = book_value(BALANCES, Prices(CLOSES), D("3.3"))
    assert found == BookValue(D("3.3"), D("2.15"), D(1), D("3.3"), D(23) / 24 * 100, ENDS[0])


def test_old_share_counts_are_put_in_todays_shares():
    split = ENDS[12] + timedelta(days=1)
    old = [replace(item, shares=D(1)) if item.end < split else item for item in BALANCES]
    assert book_value(old, Prices(CLOSES, ((split, D(10)),)), D("3.3")) == book_value(BALANCES, Prices(CLOSES), D("3.3"))


def test_a_count_in_another_unit_is_left_out():
    wrong = [replace(item, shares=D("0.01")) if index < 2 else item for index, item in enumerate(BALANCES)]
    assert book_value(wrong, Prices(CLOSES), D("3.3")).lowest == D("1.2")


def test_nothing_where_the_figures_cannot_be_trusted():
    prices = Prices(CLOSES)
    assert book_value(BALANCES, prices, D("3.7")) is None  # the listed one counts something else
    assert book_value(BALANCES, prices, None) is None and book_value([], prices, D(1)) is None and book_value(BALANCES, Prices(), D(1)) is None
    assert book_value([*BALANCES[:-1], replace(BALANCES[-1], equity=D(-1))], prices, D("3.3")) is None


def test_the_past_begins_after_the_last_negative_equity():
    def below_zero_at(index):
        return [replace(item, equity=D(-5)) if i == index else item for i, item in enumerate(BALANCES)]

    assert book_value(below_zero_at(3), Prices(CLOSES), D("3.3")).since == ENDS[4]
    assert book_value(below_zero_at(4), Prices(CLOSES), D("3.3")) is None


def test_debt_in_years_of_profit():
    assert debt_load(D(100), [D(50), D(10), D(-10), D(20), D(30), D(900)]) == DebtLoad(D(100), D(2), D(5), D(-10))
    assert debt_load(D(100), [D(-50), D(10), D(-10), D(20), D(5)]) == DebtLoad(D(100), None, None, D(-50))
    assert debt_load(None, [D(1)] * 5) is None and debt_load(D(1), [D(1), None, D(1), D(1), D(1)]) is None
