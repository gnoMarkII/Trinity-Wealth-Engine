"""Cash-earnings normalisation (core/equity_analytics/cash_earnings.py)."""
from decimal import Decimal

import pytest

from core.equity_analytics.cash_earnings import (
    actual_reinvestment_rate,
    amortization_addback_pct,
    blend_reinvestment_rate,
    fcf_after_sbc,
    operating_invested_capital,
)

D = Decimal


def test_amortization_addback_pct():
    assert amortization_addback_pct(D("886.7e6"), D("8434.6e6"), D("21.6e9")) == D("10.51")  # ROP
    assert amortization_addback_pct(D("0"), D("100"), D("10")) == D("0.00")
    assert amortization_addback_pct(None, D("100"), D("10")) is None
    assert amortization_addback_pct(D("5"), D("0"), D("10")) is None
    assert amortization_addback_pct(D("-5"), D("100"), D("10")) is None


def test_amortization_addback_needs_acquisition_goodwill():
    # Netflix: content amortisation filed as intangible amortisation, no goodwill.
    assert amortization_addback_pct(D("17.53e9"), D("49.7e9"), None) is None
    assert amortization_addback_pct(D("17.53e9"), D("49.7e9"), D("1e9")) is None
    assert amortization_addback_pct(D("1"), D("100"), D("1")) == D("1.00")


def test_fcf_after_sbc_treats_sbc_as_expense():
    assert fcf_after_sbc(D("19.747"), D("30.409")) == D("-10.662")  # GOOGL TTM
    assert fcf_after_sbc(D("10"), D("-2")) == D("8")  # sign of the cash-flow line does not matter
    assert fcf_after_sbc(D("10"), None) == D("10")
    assert fcf_after_sbc(None, D("2")) is None


@pytest.mark.parametrize("nopat, fcf, expected", [
    ("100", "60", "0.4000"),
    ("100", "120", "0.0000"),   # FCF above NOPAT: floored
    ("100", "-50", "0.9000"),   # heavy investment year: capped
])
def test_actual_reinvestment_rate_bounds(nopat, fcf, expected):
    assert actual_reinvestment_rate(D(nopat), D(fcf)) == D(expected)


def test_actual_reinvestment_rate_undefined_cases():
    assert actual_reinvestment_rate(D("0"), D("5")) is None
    assert actual_reinvestment_rate(D("-10"), D("5")) is None
    assert actual_reinvestment_rate(D("10"), None) is None


def test_operating_invested_capital():
    assert operating_invested_capital(D("9.4"), D("19.5"), D("0.3"), D("21.3"), D("9.8")) is None  # ROP: acquired > capital
    assert operating_invested_capital(D("9.4"), D("19.5"), D("0.3"), D("21.3")) == D("7.3")
    assert operating_invested_capital(D("50"), D("100"), D("20"), D("30"), D("10")) == D("90")
    assert operating_invested_capital(D("50"), D("100"), D("20")) == D("130")
    assert operating_invested_capital(None, D("100"), D("20")) is None


def test_blend_reinvestment_rate_is_linear_from_anchor_to_fundamental():
    path = [blend_reinvestment_rate(D("0.9"), D("0.5"), year) for year in range(1, 6)]
    assert path == [D("0.9000"), D("0.8000"), D("0.7000"), D("0.6000"), D("0.5")]
    assert blend_reinvestment_rate(D("0.2"), D("0.4"), 1, years=1) == D("0.4")


def test_cash_earnings_fields_follow_statement_fx():
    from tools.market.financial_autopsy import FinancialAutopsyPeriod
    from tools.market.fundamentals_currency import _scale_period

    period = FinancialAutopsyPeriod(
        fiscal_period_end="2026-09-30", period_type="ttm", total_revenue=1000.0, free_cash_flow=100.0,
        goodwill=50.0, other_intangible_assets=20.0, stock_based_compensation=10.0,
        amortization_of_intangibles=5.0, acquisitions=8.0,
    )
    scaled = _scale_period(period, D("0.5"))
    assert (scaled.goodwill, scaled.other_intangible_assets, scaled.stock_based_compensation,
            scaled.amortization_of_intangibles, scaled.acquisitions) == (25.0, 10.0, 5.0, 2.5, 4.0)
