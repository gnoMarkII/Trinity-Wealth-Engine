from datetime import date
from decimal import Decimal

import pytest

from core.company_data.four_quarters import (
    AccountsPeriod, a_newer_quarter_may_be_out, better_of, newest_four_quarters, total_of_the_source,
)

ENDS = [date(2026, 9, 30), date(2026, 6, 30), date(2026, 3, 31), date(2025, 12, 31), date(2025, 9, 30)]


def _table(line, amounts, ends=ENDS):
    return {end: {line: Decimal(amount)} for end, amount in zip(ends, amounts)}


def test_only_the_newest_four_and_no_sum_of_three():
    income = _table("net_income", [5, 4, 3, 2, 1])
    period = newest_four_quarters(income, _table("operating_cash_flow", [9, 8, 7, 6]))
    assert (period.end, period.figures["net_income"], period.figures["operating_cash_flow"]) == (ENDS[0], 14, 30)
    del income[ENDS[1]]["net_income"]
    period = newest_four_quarters(income, {})
    assert period.figures["net_income"] is None and period.lacks_a_quarter
    del income[ENDS[1]]
    assert newest_four_quarters(income, {}) is None  # a quarter is missing between the others


def test_free_cash_flow_is_worked_out_where_the_source_gives_none():
    cash = {end: {"operating_cash_flow": Decimal(10), "capital_expenditure": Decimal(4)} for end in ENDS}
    cash[ENDS[0]]["free_cash_flow"] = Decimal(7)
    assert newest_four_quarters({}, cash).figures["free_cash_flow"] == 25


def test_a_line_that_no_quarter_has_is_zero_only_where_the_source_leaves_zeros_out():
    figures = newest_four_quarters(_table("net_income", [1, 1, 1, 1]), {}).figures
    assert figures["amortization_of_intangibles"] == 0 and figures["stock_based_compensation"] is None


def test_no_interest_from_a_quarter_below_zero():
    assert newest_four_quarters(_table("interest_expense", [5, 6, 7, 8]), {}).figures["interest_expense"] == 26
    assert newest_four_quarters(_table("interest_expense", [5, -6, 7, 8]), {}).figures["interest_expense"] is None


FULL = dict.fromkeys(
    ("total_revenue", "operating_income", "net_income", "operating_cash_flow", "capital_expenditure", "depreciation"), Decimal(1),
)


@pytest.mark.parametrize("total_end, missing, used", [
    (ENDS[0], None, "total"), (ENDS[1], None, "quarters"), (ENDS[0], "depreciation", "quarters"),
])
def test_the_total_of_the_source_only_when_newer_and_as_complete(total_end, missing, used):
    found = {"quarters": AccountsPeriod(ENDS[1], FULL), "total": AccountsPeriod(total_end, {**FULL, **({missing: None} if missing else {})})}
    assert better_of(found["quarters"], found["total"]) is found[used]


def test_the_total_of_the_source_fills_a_gap_but_does_not_stand_for_newer_statements():
    income, cash = {ENDS[1]: {"net_income": Decimal(4)}}, {ENDS[1]: {"operating_cash_flow": Decimal(6)}}
    total = total_of_the_source(income, cash, ENDS[1])
    assert better_of(None, total) is total and total.figures["net_income"] == 4
    assert total_of_the_source(income, cash, ENDS[0]) is None


@pytest.mark.parametrize("newest_known, today, may_be", [
    (ENDS[0], ENDS[0], True), (ENDS[1], date(2026, 9, 1), False), (None, date(2026, 10, 1), False), (ENDS[1], date(2026, 11, 1), True),
])
def test_when_to_look_for_a_newer_quarter(newest_known, today, may_be):
    assert a_newer_quarter_may_be_out(ENDS[1], newest_known, today) is may_be
