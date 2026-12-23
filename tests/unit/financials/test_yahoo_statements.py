"""Yahoo statements: quarter names follow the company's fiscal year."""
from types import SimpleNamespace

import pandas as pd
import pytest

from tools.market.financials.adapters import yahoo_currency_source
from tools.market.financials.adapters.thai_set_provider import ThaiSetFinancialProvider
from tools.market.financials.domain.reporting_currency import CURRENCY_UNCHECKED_WARNING


def _ticker(quarters, years):
    def frame(ends):
        return pd.DataFrame({pd.Timestamp(end): {"Total Revenue": 1.0} for end in ends})

    empty = pd.DataFrame()
    return SimpleNamespace(
        quarterly_income_stmt=frame(quarters), income_stmt=frame(years), quarterly_balance_sheet=empty,
        balance_sheet=empty, quarterly_cashflow=empty, cashflow=empty,
    )


@pytest.mark.parametrize(("market", "years", "quarters"), [
    ("US", ["2026-01-31", "2025-01-31"], {"2026-10-31": "2027-Q3", "2026-01-31": "2026-Q4", "2025-10-31": "2026-Q3"}),
    # The year that just closed has no annual statement yet.
    ("US", ["2025-05-31"], {"2026-08-31": "2027-Q1", "2026-05-31": "2026-Q4", "2026-02-28": "2026-Q3"}),
    ("US", ["2025-12-31"], {"2026-09-30": "2026-Q3", "2025-12-31": "2025-Q4"}),
    ("TH", ["2025-09-30"], {"2025-12-31": "2026-Q1", "2025-09-30": "2025-Q4"}),
    ("TH", [], {"2026-03-31": "2026-Q1", "2025-12-31": "2025-Q4"}),  # December is assumed
])
def test_quarters_follow_the_fiscal_year(market, years, quarters):
    provider = ThaiSetFinancialProvider(market=market, ticker_factory=lambda symbol: _ticker(quarters, years))
    periods = provider.fetch_statements("X", "X").quarterly[0].periods
    assert {p.period_end_date: p.period_key for p in periods} == quarters


@pytest.mark.parametrize(("market", "currencies", "expected", "is_warned"), [
    ("US", {"2025-12-31": "TWD", "2024-12-31": "TWD"}, "TWD", False),
    ("TH", {"2025-12-31": "USD", "2024-12-31": "USD"}, "USD", False),
    ("US", None, "USD", True),  # Yahoo did not answer
    ("TH", {}, "THB", True),
])
def test_currency_is_the_one_reported_in(market, currencies, expected, is_warned):
    provider = ThaiSetFinancialProvider(
        market=market, ticker_factory=lambda symbol: _ticker(["2025-12-31"], ["2025-12-31", "2024-12-31"]),
        currency_source=lambda symbol: currencies,
    )
    result = provider.fetch_statements("X", "X")
    assert result.currency == expected
    assert (CURRENCY_UNCHECKED_WARNING in result.warnings) is is_warned
    assert result.annual[0].periods[0].items["revenue"].yoy_growth_pct == 0.0


def test_a_change_of_currency_is_reported_and_is_not_growth():
    provider = ThaiSetFinancialProvider(
        market="US", ticker_factory=lambda symbol: _ticker(["2025-12-31"], ["2025-12-31", "2024-12-31"]),
        currency_source=lambda symbol: {"2025-12-31": "USD", "2024-12-31": "EUR"},
    )
    result = provider.fetch_statements("X", "X")
    assert result.currency == "USD"
    assert "2024-12-31 (EUR)" in result.warnings[0]
    assert result.annual[0].periods[0].items["revenue"].yoy_growth_pct is None


def test_currencies_are_read_per_period(monkeypatch):
    payload = {"timeseries": {"result": [
        {"annualTotalAssets": [None, {"asOfDate": "2025-12-31", "currencyCode": "TWD"}]},
        {"quarterlyNetIncome": [{"asOfDate": "2026-09-30", "currencyCode": "TWD"}]},
        {"meta": {}},
    ]}}
    session = SimpleNamespace(get=lambda *a, **k: SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload))
    monkeypatch.setattr(yahoo_currency_source, "get_yahoo_session", lambda: session)
    assert yahoo_currency_source.fetch_currencies("TSM") == {"2025-12-31": "TWD", "2026-09-30": "TWD"}

    def fail(*args, **kwargs):
        raise OSError("reset")

    session.get = fail
    assert yahoo_currency_source.fetch_currencies("TSM") is None
