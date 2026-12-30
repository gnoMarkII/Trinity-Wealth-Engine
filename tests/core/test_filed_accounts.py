from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from core.company_data.filed_accounts import LINES, MAY_BE_MISSING, newer_four_quarters
from core.company_data.four_quarters import AccountsPeriod
from core.equity_analytics.filed_facts import FiledAmount

JUNE, SEPTEMBER, YEAR_END = date(2026, 6, 30), date(2026, 9, 30), date(2025, 12, 31)
FILED_UNDER = {
    "total_revenue": "Revenues", "operating_income": "OperatingIncomeLoss", "net_income": "NetIncomeLoss",
    "operating_cash_flow": "NetCashProvidedByUsedInOperatingActivities",
    "capital_expenditure": "PaymentsToAcquirePropertyPlantAndEquipment", "depreciation": "DepreciationDepletionAndAmortization",
    "stock_based_compensation": "ShareBasedCompensation", "dividends_paid": "PaymentsOfDividends",
    "interest_expense": "InterestExpense",
}
A_QUARTER = {
    "total_revenue": 1000, "operating_income": 300, "net_income": 200, "operating_cash_flow": 280, "capital_expenditure": 80,
    "depreciation": 60, "stock_based_compensation": 20, "dividends_paid": 40,
    "interest_expense": 30,
}


def _amount(tag, start, end, amount, filed):
    return FiledAmount(tag, date.fromisoformat(start), date.fromisoformat(end), Decimal(amount), filed, f"report of {filed}")


def _filed(tag, quarter):
    """A quarter of 2026 is a tenth above the same one of 2025."""
    year = lambda months, end, filed: _amount(tag, "2025-01-01", end, quarter * months // 3, filed)
    new = lambda months, end, filed: _amount(tag, "2026-01-01", end, quarter * months // 3 * 11 // 10, filed)
    return [
        year(12, "2025-12-31", "2026-02-10"),
        new(6, "2026-06-30", "2026-08-01"), year(6, "2025-06-30", "2026-08-01"),
        new(9, "2026-09-30", "2026-11-01"), year(9, "2025-09-30", "2026-11-01"),
    ]


def _known(end, factor):
    figures = {line: Decimal(quarter) * factor for line, quarter in A_QUARTER.items()}
    return AccountsPeriod(end, {
        **{line: None for line in LINES}, **figures, "gross_profit": None,
        "free_cash_flow": figures["operating_cash_flow"] - figures["capital_expenditure"],
    })


@pytest.fixture
def filed():
    return {tag: _filed(tag, A_QUARTER[line]) for line, tag in FILED_UNDER.items()}


KNOWN = [_known(JUNE, Decimal("4.2")), _known(YEAR_END, Decimal(4))]


def test_the_quarter_that_the_usual_source_lacks(filed):
    period, reason = newer_four_quarters(filed, KNOWN)
    assert (period.end, reason, period.filed_on) == (SEPTEMBER, "", "2026-11-01")
    assert period.figures["total_revenue"] == 4300 and period.figures["free_cash_flow"] == 200 * Decimal("4.3")
    assert period.figures["dividends_paid"] == 40 * Decimal("4.3")
    assert period.reports == ("report of 2026-02-10", "report of 2026-11-01")
    assert period.figures["amortization_of_intangibles"] is None  # the usual source has none


def test_nothing_newer(filed):
    assert newer_four_quarters(filed, [_known(SEPTEMBER, Decimal("4.3"))]) == (None, "nothing newer")
    assert newer_four_quarters({}, KNOWN) == (None, "nothing newer")


@pytest.mark.parametrize("line", [line for line in FILED_UNDER if line not in MAY_BE_MISSING])
def test_one_line_that_is_missing_or_means_something_else_leaves_all_with_the_usual_source(filed, line):
    tag = FILED_UNDER[line]
    # Without the profit there is no telling which quarter is the newest
    assert newer_four_quarters({**filed, tag: []}, KNOWN) == (None, "nothing newer" if line == "net_income" else line)
    other = {**filed, tag: [replace(item, amount=item.amount * Decimal("1.02")) for item in filed[tag]]}
    assert newer_four_quarters(other, KNOWN) == (None, line)


def test_a_difference_of_one_percent_is_rounding(filed):
    filed["Revenues"] = [replace(item, amount=item.amount * Decimal("1.009")) for item in filed["Revenues"]]
    assert newer_four_quarters(filed, KNOWN)[0] is not None


@pytest.mark.parametrize("line", ["dividends_paid", "interest_expense"])
def test_two_lines_may_be_missing(filed, line):
    del filed[FILED_UNDER[line]]
    period, _ = newer_four_quarters(filed, KNOWN)
    assert period.figures[line] is None and period.figures["total_revenue"] == 4300


def test_interest_filed_with_a_minus(filed):
    filed["InterestExpense"] = [replace(item, amount=-item.amount) for item in filed["InterestExpense"]]
    assert newer_four_quarters(filed, KNOWN)[0].figures["interest_expense"] == 30 * Decimal("4.3")


def test_the_name_that_agrees_counts_and_not_the_first_one(filed):
    filed["RevenueFromContractWithCustomerExcludingAssessedTax"] = filed["Revenues"]
    filed["Revenues"] = [replace(item, amount=item.amount * 2) for item in filed["Revenues"]]
    assert newer_four_quarters(filed, KNOWN)[0].figures["total_revenue"] == 4300


def test_a_name_that_disagrees_with_the_last_year_does_not_count(filed):
    known = [KNOWN[0], replace(KNOWN[1], figures={**KNOWN[1].figures, "depreciation": Decimal(300)})]
    assert newer_four_quarters(filed, known) == (None, "depreciation")


def test_two_lines_that_together_are_what_the_usual_source_has(filed):
    both = filed.pop("DepreciationDepletionAndAmortization")
    filed["Depreciation"] = [replace(item, tag="Depreciation", amount=item.amount * 3 / 4) for item in both]
    filed["AmortizationOfIntangibleAssets"] = [replace(item, tag="AmortizationOfIntangibleAssets", amount=item.amount / 4) for item in both]
    assert newer_four_quarters(filed, KNOWN)[0].figures["depreciation"] == 60 * Decimal("4.3")


def test_a_first_purchase_of_another_kind_is_not_left_out(filed):
    filed["PaymentsToAcquireIntangibleAssets"] = [_amount("PaymentsToAcquireIntangibleAssets", "2026-01-01", "2026-09-30", 99, "2026-11-01")]
    assert newer_four_quarters(filed, KNOWN) == (None, "capital_expenditure")
    # There before, and the two sources agreed without it
    filed["PaymentsToAcquireIntangibleAssets"].append(_amount("PaymentsToAcquireIntangibleAssets", "2026-01-01", "2026-06-30", 50, "2026-08-01"))
    assert newer_four_quarters(filed, KNOWN)[0] is not None


def test_last_years_quarters_without_a_business_that_was_sold_do_not_fit_the_year_with_it(filed):
    first = _amount("Revenues", "2025-01-01", "2025-09-30", 3000, "2025-11-01")
    now_less = [item if item.filed != "2026-11-01" or item.start.year != 2025 else replace(item, amount=Decimal(2400)) for item in filed["Revenues"]]
    assert newer_four_quarters({**filed, "Revenues": [first, *now_less]}, KNOWN) == (None, "total_revenue")
    assert newer_four_quarters({**filed, "Revenues": [first, *filed["Revenues"]]}, KNOWN)[0] is not None


def test_a_gross_profit_only_where_it_is_the_same_one(filed):
    known = [replace(period, figures={**period.figures, "gross_profit": period.figures["total_revenue"] * 6 / 10}) for period in KNOWN]
    assert newer_four_quarters(filed, known)[0].figures["gross_profit"] is None
    filed["CostOfRevenue"] = _filed("CostOfRevenue", 400)
    assert newer_four_quarters(filed, known)[0].figures["gross_profit"] == 600 * Decimal("4.3")
