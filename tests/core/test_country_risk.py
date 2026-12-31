"""The table of what a country's risk and inflation add."""
from decimal import Decimal as D

import pytest

from core.equity_analytics.country_risk import THAILAND, country_risk_of


def test_a_country_is_found_by_the_currency_of_the_accounts():
    assert country_risk_of("brl").country == "บราซิล"
    assert country_risk_of("THB") is THAILAND


@pytest.mark.parametrize("currency", ["XYZ", "", None])
def test_an_unknown_country_is_not_a_safe_one(currency):
    assert country_risk_of(currency) is None


@pytest.mark.parametrize("currency", ["BRL", "GBP", "KRW", "KZT", "THB"])
def test_figures_are_percent(currency):
    risk = country_risk_of(currency)
    assert D("0.3") < risk.risk_premium_pct < 10 and D("0.5") < risk.inflation_pct < 15
