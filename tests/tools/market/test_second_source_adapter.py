"""The figures the stock analysis uses, read for the comparison with the SEC, and the file with the days."""
from datetime import date, datetime, timezone
from decimal import Decimal as D
from types import SimpleNamespace as NS

import pytest

from application.company_data.ports import CompanyDataUnavailableError
from core.company_data.models import CompanyAnswer
from core.equity_analytics.second_source import FiguresInUse, FourQuartersInUse
from tools.market.adapters import second_source_adapter as adapter
from tools.market.adapters.second_source_adapter import ComparedDaysFile, figures_in_use

INFO = {"currency": "USD", "financialCurrency": "USD", "impliedSharesOutstanding": 50, "netIncomeToCommon": 24, "trailingEps": 0.5}
YEAR = NS(fiscal_period_end="2025-12-31", total_revenue=100.0, net_income=20.0, operating_income=30.0, operating_income_is_filed=True, operating_cash_flow=25.0)


def _accounts(periods, ttm_period=None):
    return NS(status="success", error_code=None, snapshot=NS(statement_currency="USD", periods=periods, ttm_period=ttm_period, old_parts={}))


@pytest.fixture
def source(monkeypatch):
    answers = NS(info=dict(INFO), accounts=_accounts([YEAR]), is_old=False)
    monkeypatch.setattr(adapter, "resolve_asset", lambda symbol, market_hint: NS(provider_symbol=symbol))
    monkeypatch.setattr(adapter, "get_financial_autopsy", lambda asset: answers.accounts)
    data = NS(get=lambda symbol, part: CompanyAnswer(symbol, part, "test", datetime.now(timezone.utc), True, answers.info, answers.is_old))
    monkeypatch.setattr(adapter, "get_company_data", lambda: data)
    return answers


def test_the_newest_year_and_the_share_count(source):
    assert figures_in_use("AAA") == FiguresInUse(
        "USD", date(2025, 12, 31), revenue=D(100), net_income=D(20), operating_profit=D(30), operating_cash_flow=D(25),
        shares=D(50), shares_by_earnings=D(48),
    )


def test_an_operating_profit_that_the_source_worked_out_is_not_compared(source):
    year = NS(**{**vars(YEAR), "operating_income_is_filed": False})
    source.accounts = _accounts([year], year)
    used = figures_in_use("AAA")
    assert (used.operating_profit, used.last_four_quarters.operating_profit) == (None, None)


def test_the_last_four_quarters(source):
    source.accounts.snapshot.ttm_period = NS(**{**vars(YEAR), "fiscal_period_end": "2026-09-30", "total_revenue": 120.0, "net_income": None})
    assert figures_in_use("AAA").last_four_quarters == FourQuartersInUse(
        date(2026, 9, 30), revenue=D(120), net_income=None, operating_profit=D(30), operating_cash_flow=D(25),
    )


@pytest.mark.parametrize("change", [{"financialCurrency": "EUR"}, {"trailingEps": 0.05}, {"trailingEps": -0.5}, {"trailingEps": None}])
def test_earnings_confirm_a_share_count_only_when_they_can(source, change):
    source.info.update(change)
    assert figures_in_use("AAA").shares_by_earnings is None


@pytest.mark.parametrize("code, error", [("PROVIDER_TIMEOUT", TimeoutError), ("PROVIDER_ERROR", RuntimeError)])
def test_no_answer_is_not_taken_for_no_figures(source, code, error):
    source.accounts = NS(status="error", error_code=code, snapshot=None)
    with pytest.raises(error):
        figures_in_use("AAA")


@pytest.mark.parametrize("profile_is_old", [True, False])
def test_figures_of_an_earlier_day_are_not_compared(source, profile_is_old):
    """The company may have filed newer accounts since, which would look like a wrong figure."""
    source.is_old = profile_is_old
    source.accounts.snapshot.old_parts = {} if profile_is_old else {"statements": "2026-05-04"}
    with pytest.raises(CompanyDataUnavailableError):
        figures_in_use("AAA")


def test_a_fund_has_no_figures(source):
    source.accounts = NS(status="unavailable", error_code="INELIGIBLE_ASSET", snapshot=None)
    assert figures_in_use("IDX") == FiguresInUse()


def test_the_days_outlive_a_restart_and_a_damaged_file(tmp_path):
    path = tmp_path / "days.json"
    assert ComparedDaysFile(path).load() == {}
    ComparedDaysFile(path).save({"AAA": date(2026, 11, 2)})
    assert ComparedDaysFile(path).load() == {"AAA": date(2026, 11, 2)}
    for damaged in ("{", "[1]", '{"AAA": 5}'):
        path.write_text(damaged, encoding="utf-8")
        assert ComparedDaysFile(path).load() == {}
