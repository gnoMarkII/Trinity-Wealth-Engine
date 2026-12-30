"""A lender is recognised by its interest, whatever sector Yahoo files it under."""
from decimal import Decimal

import pytest

from core.equity_analytics.sector_policy import lends_like_a_bank

LENDER = {"interest": 50, "operating_profit": 100, "debt": 30, "current_assets": 600, "revenue": 200}


def _lends(**changed):
    return lends_like_a_bank(**{k: None if v is None else Decimal(v) for k, v in {**LENDER, **changed}.items()})


def test_more_interest_than_the_debt_could_cost_is_paid_on_deposits():
    assert _lends()
    assert _lends(debt=0) and _lends(debt=None)
    assert _lends(interest=-50)  # some accounts write it as a cost


@pytest.mark.parametrize("changed", [
    {"debt": 600},  # a normal rate on a large debt
    {"interest": 10},  # hardly any debt and hardly any interest
    {"current_assets": 80},  # the debt was repaid during the year
    {"operating_profit": -5},
    {"interest": None}, {"operating_profit": None}, {"current_assets": None}, {"revenue": 0},
])
def test_other_companies_are_no_lenders(changed):
    assert not _lends(**changed)
