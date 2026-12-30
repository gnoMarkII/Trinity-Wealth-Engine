"""A gain that comes once, inside the operating profit. Every company here is made up."""
from datetime import date
from decimal import Decimal

import pytest

from core.company_data.one_off import find_one_off_gain
from core.equity_analytics.filed_facts import FiledAmount

END, PROFIT = date(2026, 9, 30), Decimal(1500)  # of the four quarters
QUARTER = {
    "Revenues": 1000, "CostOfRevenue": 400, "SellingGeneralAndAdministrativeExpense": 200,
    "ResearchAndDevelopmentExpense": 100, "OperatingIncomeLoss": 800,
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": 780,
    "InterestExpense": 20, "GainLossOnSaleOfBusiness": 500,
}


def _filed(start="2026-07-01", end="2026-09-30", without=(), **figures):
    return {
        tag: [FiledAmount(tag, date.fromisoformat(start), date.fromisoformat(end), Decimal(amount), "2026-11-01", "a report")]
        for tag, amount in {**QUARTER, **figures}.items() if tag not in without
    }


def test_a_gain_inside_the_operating_profit_is_taken_out():
    gain = find_one_off_gain(_filed(), END, PROFIT)
    assert (gain.filed.amount, gain.taken_out) == (500, 500)


def test_a_charge_beside_it_lowers_what_is_taken_out():
    # Ordinary business earns 300, so the profit is only 350 above it
    assert find_one_off_gain(_filed(OperatingIncomeLoss=650), END, PROFIT).taken_out == 350
    assert find_one_off_gain(_filed(OperatingIncomeLoss=250), END, PROFIT) is None


def test_a_gain_below_the_operating_line_is_left_alone():
    pretax = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
    assert find_one_off_gain(_filed(OperatingIncomeLoss=300, **{pretax: 780}), END, PROFIT) is None


@pytest.mark.parametrize("gone", ["CostOfRevenue", "Revenues", "SellingGeneralAndAdministrativeExpense"])
def test_missing_lines_leave_a_warning_and_no_figure(gone):
    gain = find_one_off_gain(_filed(without=[gone]), END, PROFIT)
    assert gain.filed.amount == 500 and gain.taken_out is None


def test_the_usual_sources_ordinary_profit_does_without_those_lines():
    assert find_one_off_gain(_filed(without=["CostOfRevenue"]), END, PROFIT, Decimal(1100)).taken_out == 400


@pytest.mark.parametrize("of", [
    {"GainLossOnSaleOfBusiness": 74},  # under a twentieth of the profit
    {"GainLossOnSaleOfBusiness": -500},  # a loss: charges stay in
    {"start": "2025-04-01", "end": "2025-06-30"},  # before the four quarters
])
def test_small_gains_losses_and_old_ones_do_not_count(of):
    assert find_one_off_gain(_filed(**of), END, PROFIT) is None


def test_a_year_that_began_earlier_is_a_warning_only():
    filed = _filed(start="2025-01-01", end="2025-12-31")
    gain = find_one_off_gain(filed, END, PROFIT, Decimal(1100))
    assert gain.filed.amount == 500 and gain.taken_out is None
    assert find_one_off_gain(filed, END, PROFIT) is None


def test_no_profit_nothing_to_take_out_of():
    assert find_one_off_gain(_filed(), END, Decimal(-10)) is None
