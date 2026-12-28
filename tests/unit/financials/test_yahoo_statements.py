"""Yahoo statements: quarter names follow the company's fiscal year."""
from types import SimpleNamespace

import pandas as pd
import pytest

from tools.market.financials.adapters import foreign_annual_report, yahoo_currency_source
from tools.market.financials.adapters.thai_set_provider import ThaiSetFinancialProvider
from tools.market.financials.domain.models import FinancialCellDTO
from tools.market.financials.domain.normalizer import match_comparison_values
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


def _oldest_year_is_a_stub():
    ticker = _ticker(["2025-12-31"], ["2023-12-31", "2022-12-31"])
    ticker.income_stmt[pd.Timestamp("2021-12-31")] = [float("nan")]
    return ticker


def test_a_nearly_empty_oldest_year_is_dropped():
    provider = ThaiSetFinancialProvider(ticker_factory=lambda symbol: _oldest_year_is_a_stub())
    assert [p.period_key for p in provider.fetch_statements("X", "X").annual[0].periods] == ["2023-FY", "2022-FY"]


def test_a_nearly_empty_oldest_year_is_filled_from_the_annual_report():
    asked = []

    def source(ticker, known, ends):
        asked.append((ticker, known["income"].period_end_date, ends))
        return {"income": {"revenue": FinancialCellDTO(value=0.5, source_type="reported")}}

    provider = ThaiSetFinancialProvider(
        market="US", ticker_factory=lambda symbol: _oldest_year_is_a_stub(), older_year_source=source,
    )
    periods = provider.fetch_statements("X", "X").annual[0].periods
    assert asked == [("X", "2022-12-31", {"income": "2021-12-31"})]
    assert (periods[-1].period_key, periods[-1].items["revenue"].value) == ("2021-FY", 0.5)
    assert periods[-2].items["revenue"].yoy_growth_pct == 100.0


def test_older_values_come_from_the_line_with_the_same_known_amount():
    rows = [("ifrs-full_Revenue", False, 2263.9e9, 1587.4e9), ("ifrs-full_Revenue", True, 500e9, 400e9),
            ("ifrs-full_Expense", False, 163.3e9, 124.7e9), ("a_One", False, 7e9, 5e9), ("a_Two", False, 7e9, 6e9),
            ("ifrs-full_BasicEarningsLossPerShare", False, 39.2, 23.01), ("a_Ratio", False, 39.2, 1.0),
            # TSM: Yahoo's debt for 2022 is this line alone, but in 2021 there were short-term loans as well.
            ("ifrs-full_CurrentPortionOfLongtermBorrowings", False, 19.3e9, 4.6e9)]
    df = pd.DataFrame(rows, columns=["concept", "dimension", "2022", "2021"])
    amounts = {"revenue": 2263.9e9, "research_and_development": -163.3e9, "short_term_debt": 19.3e9, "goodwill": 7e9,
               "inventory": 500e9,
               "eps_basic": 39.2, "eps_diluted": 196.0, "total_debt": 0.0}
    assert match_comparison_values(df, amounts, "2022", "2021") == {
        "revenue": (1587.4e9, "ifrs-full_Revenue"),
        "research_and_development": (-124.7e9, "ifrs-full_Expense"),
        "eps_basic": (23.01, "ifrs-full_BasicEarningsLossPerShare"),
    }


def test_eps_yahoo_leaves_out_comes_from_the_annual_reports():
    asked = []

    def source(ticker, net_incomes):
        asked.append((ticker, net_incomes))
        return {"2025-12-31": {"eps_diluted": FinancialCellDTO(value=3.0, source_type="reported")},
                "2024-12-31": {"eps_diluted": FinancialCellDTO(value=2.0, source_type="reported")}}

    ticker = _ticker(["2025-12-31"], ["2025-12-31", "2024-12-31"])
    ticker.income_stmt.loc["Net Income"] = [30.0, 20.0]
    provider = ThaiSetFinancialProvider(market="US", ticker_factory=lambda symbol: ticker, eps_source=source)
    newest, older = provider.fetch_statements("X", "X").annual[0].periods
    assert asked == [("X", {"2025-12-31": 30.0, "2024-12-31": 20.0})]
    assert (newest.items["eps_diluted"].value, older.items["eps_diluted"].value) == (3.0, 2.0)
    assert newest.items["eps_diluted"].yoy_growth_pct == 50.0


def _annual_reports(monkeypatch, reports):
    """Reports by year; each gives (net income, EPS) for the years it covers."""
    def report(ticker, period_end):
        years = reports.get(period_end[:4])
        if years is None:
            return None
        df = pd.DataFrame([
            {"concept": "ifrs-full_ProfitLossAttributableToOwnersOfParent", "dimension": False,
             **{f"{y}-12-31 (FY)": net for y, (net, _) in years.items()}},
            {"concept": "ifrs-full_DilutedEarningsLossPerShare", "dimension": True,  # an American share is five
             "standard_concept": "EarningsPerShareDiluted",
             **{f"{y}-12-31 (FY)": eps * 5 for y, (_, eps) in years.items()}},
            {"concept": "ifrs-full_DilutedEarningsLossPerShare", "standard_concept": "EarningsPerShareDiluted", "dimension": False,
             **{f"{y}-12-31 (FY)": eps for y, (_, eps) in years.items()}},
        ])
        statements = SimpleNamespace(income_statement=lambda: [df])
        return SimpleNamespace(filing_url=None, xbrl=lambda: SimpleNamespace(statements=statements))

    monkeypatch.setattr(foreign_annual_report, "_annual_report", report)
    monkeypatch.setattr(foreign_annual_report, "statement_to_dataframe", lambda statement: statement[0])


@pytest.mark.parametrize(("older_report", "expected"), [
    ({2023: (1000.0, 1.0), 2022: (900.0, 0.9)}, {"2025": 3.0, "2024": 2.0, "2023": 1.0, "2022": 0.9}),
    ({2023: (1000.0, 10.0), 2022: (900.0, 9.0)}, {"2025": 3.0, "2024": 2.0, "2023": 1.0}),  # split ten for one since
    (None, {"2025": 3.0, "2024": 2.0, "2023": 1.0}),
])
def test_annual_eps_joins_two_reports_that_agree(monkeypatch, older_report, expected):
    newest = {2025: (3000.0, 3.0), 2024: (2000.0, 2.0), 2023: (1000.0, 1.0)}
    _annual_reports(monkeypatch, {"2025": newest, "2023": older_report})
    known = {"2025-12-31": 3000.0, "2024-12-31": 2000.0, "2023-12-31": 1000.0, "2022-12-31": 900.0}
    found = foreign_annual_report.read_annual_eps("X", known)
    assert {end[:4]: cells["eps_diluted"].value for end, cells in found.items()} == expected


def test_annual_eps_needs_the_same_net_income(monkeypatch):
    _annual_reports(monkeypatch, {"2025": {2025: (3000.0, 3.0), 2024: (2000.0, 2.0)}})
    found = foreign_annual_report.read_annual_eps("X", {"2025-12-31": 90000.0, "2024-12-31": 2000.0})
    assert list(found) == ["2024-12-31"]
