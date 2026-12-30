"""Unit tests สำหรับ tools/market/financial_autopsy.py"""
from concurrent.futures import ThreadPoolExecutor
import time
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
from datetime import datetime
import pandas as pd
import pytest
from pydantic import ValidationError
from tools.market import financial_autopsy as autopsy
from tools.market.asset_resolver import ResolvedAsset, AssetClass
from tools.market.financial_autopsy import (
    FinancialAutopsyPeriod,
    FinancialAutopsySnapshot,
    FinancialAutopsyFetchResult,
    get_financial_autopsy,
    ingest_financial_autopsy,
    interest_and_profit,
    _AUTOPSY_ERROR_CACHE,
    _as_period,
    _build_rolling_ttm_period,
    _fetch_autopsy_raw,
)


def test_fetch_result_state_invariants():
    asset = ResolvedAsset(
        raw_symbol="PTT",
        provider_symbol="PTT.BK",
        asset_class=AssetClass.STOCK_TH,
        market="TH",
        confidence="high",
        eligible_for_financial_autopsy=True,
    )
    # Success without snapshot -> raises ValidationError
    with pytest.raises(ValidationError):
        FinancialAutopsyFetchResult(asset=asset, status="success", snapshot=None)

    # Error with snapshot -> raises ValidationError
    snap = FinancialAutopsySnapshot(
        ticker="PTT",
        provider_symbol="PTT.BK",
        market="TH",
        currency="THB",
        unit="raw",
        retrieval_timestamp="2026-07-20 12:00:00",
        periods=[],
    )
    with pytest.raises(ValidationError):
        FinancialAutopsyFetchResult(asset=asset, status="error", snapshot=snap, error_message="Some error")

    # Error without error_message -> raises ValidationError
    with pytest.raises(ValidationError):
        FinancialAutopsyFetchResult(asset=asset, status="error", snapshot=None, error_message=None)


def test_get_financial_autopsy_ineligible_asset():
    _AUTOPSY_ERROR_CACHE.clear()
    asset = ResolvedAsset(
        raw_symbol="QQQ",
        provider_symbol="QQQ",
        asset_class=AssetClass.ETF,
        market="US",
        confidence="high",
        eligible_for_financial_autopsy=False,
    )
    res = get_financial_autopsy(asset)
    assert res.status == "unavailable"
    assert res.error_code == "INELIGIBLE_ASSET"
    assert res.snapshot is None


@patch("tools.market.financial_autopsy._fetch_autopsy_raw")
def test_get_financial_autopsy_success(mock_fetch):
    _AUTOPSY_ERROR_CACHE.clear()
    asset = ResolvedAsset(
        raw_symbol="NVDA",
        provider_symbol="NVDA",
        asset_class=AssetClass.STOCK_US,
        market="US",
        confidence="high",
        eligible_for_financial_autopsy=True,
    )

    # Mock dataframes
    dates = ["2026-01-31", "2025-01-31"]
    df_fin = pd.DataFrame(
        {"2026-01-31": [1000.0, 200.0], "2025-01-31": [800.0, 150.0]},
        index=["Total Revenue", "Net Income"]
    )
    df_cf = pd.DataFrame(
        {"2026-01-31": [250.0, 300.0, -50.0, -20.0], "2025-01-31": [180.0, 220.0, -40.0, -15.0]},
        index=["Free Cash Flow", "Operating Cash Flow", "Capital Expenditure", "Common Stock Dividend Paid"]
    )
    df_bs = pd.DataFrame(
        {"2026-01-31": [500.0], "2025-01-31": [450.0]},
        index=["Total Debt"]
    )
    mock_info = {"currency": "USD", "trailingPE": 40.5, "forwardPE": 30.2}

    mock_fetch.return_value = (mock_info, df_fin, df_cf, df_bs)

    res = get_financial_autopsy(asset)
    assert res.status == "success"
    assert res.snapshot is not None
    assert len(res.snapshot.periods) == 2
    assert res.snapshot.periods[0].free_cash_flow == 250.0
    assert res.snapshot.periods[0].total_debt == 500.0
    assert res.snapshot.periods[0].payout_ratio_pct == 10.0  # (20 / 200) * 100


@patch("tools.market.financial_autopsy._fetch_autopsy_raw")
def test_get_financial_autopsy_timeout_or_error(mock_fetch):
    _AUTOPSY_ERROR_CACHE.clear()
    asset = ResolvedAsset(
        raw_symbol="FAILCO",
        provider_symbol="FAILCO",
        asset_class=AssetClass.STOCK_US,
        market="US",
        confidence="high",
        eligible_for_financial_autopsy=True,
    )
    mock_fetch.side_effect = Exception("Connection reset by peer")
    res = get_financial_autopsy(asset)
    assert res.status == "error"
    assert res.error_code == "PROVIDER_ERROR"
    assert "Connection reset by peer" in res.error_message


def test_ingest_financial_autopsy_tool():
    _AUTOPSY_ERROR_CACHE.clear()
    # Test tool with ineligible ETF symbol directly
    out_json = ingest_financial_autopsy.invoke({"symbol": "QQQ", "market": "US"})
    assert "INELIGIBLE_ASSET" in out_json


@patch("tools.market.financial_autopsy._fetch_autopsy_raw")
def test_stress_resource_accumulation_under_timeout(mock_fetch):
    """Stress test assuring repeated timeouts do not crash or accumulate blocking worker pool indefinitely."""
    import time
    from concurrent.futures import TimeoutError as FuturesTimeoutError
    _AUTOPSY_ERROR_CACHE.clear()
    asset = ResolvedAsset(
        raw_symbol="SLOW",
        provider_symbol="SLOW",
        asset_class=AssetClass.STOCK_US,
        market="US",
        confidence="high",
        eligible_for_financial_autopsy=True,
    )
    # Simulate a slow provider or immediate FuturesTimeoutError representing network timeout
    def slow_or_timeout(sym):
        raise FuturesTimeoutError("Simulated network timeout")

    mock_fetch.side_effect = slow_or_timeout
    for _ in range(5):
        res = get_financial_autopsy(asset)
        assert res.status == "error"
        assert res.error_code == "PROVIDER_TIMEOUT"
        _AUTOPSY_ERROR_CACHE.clear()  # Clear short TTL cache to force re-invocation


@patch("tools.market.financial_autopsy._fetch_autopsy_raw")
def test_get_financial_autopsy_fiscal_alignment_and_debt_summing(mock_fetch):
    from tools.market.asset_resolver import ResolvedAsset, AssetClass
    from tools.market.financial_autopsy import get_financial_autopsy, _AUTOPSY_ERROR_CACHE

    _AUTOPSY_ERROR_CACHE.clear()

    info = {"currency": "THB", "trailingPE": 15.0}
    # financials has column 2025-12-31, cashflow has 2025-12-30 (diff = 1 day <= 45 days)
    # balance_sheet has no 'Total Debt' row, but has 'Long Term Debt' = 500 and 'Short Term Debt' = 100
    dates_fin = [pd.Timestamp("2025-12-31")]
    dates_cf = [pd.Timestamp("2025-12-30")]
    dates_bs = [pd.Timestamp("2025-12-31")]

    financials = pd.DataFrame(index=["Total Revenue", "Net Income"], columns=dates_fin)
    financials.loc["Total Revenue", pd.Timestamp("2025-12-31")] = 1000.0
    financials.loc["Net Income", pd.Timestamp("2025-12-31")] = 200.0

    cashflow = pd.DataFrame(index=["Free Cash Flow"], columns=dates_cf)
    cashflow.loc["Free Cash Flow", pd.Timestamp("2025-12-30")] = 150.0

    balance_sheet = pd.DataFrame(index=["Long Term Debt", "Short Term Debt"], columns=dates_bs)
    balance_sheet.loc["Long Term Debt", pd.Timestamp("2025-12-31")] = 500.0
    balance_sheet.loc["Short Term Debt", pd.Timestamp("2025-12-31")] = 100.0

    mock_fetch.return_value = (info, financials, cashflow, balance_sheet)

    asset = ResolvedAsset(
        raw_symbol="ADVANC",
        provider_symbol="ADVANC.BK",
        asset_class=AssetClass.STOCK_TH,
        market="TH",
        confidence="high",
        eligible_for_financial_autopsy=True,
    )
    res = get_financial_autopsy(asset)
    assert res.status == "success"
    assert res.snapshot is not None
    # Verify that exactly 1 canonical period record is created (not two separate ones for Dec 31 and Dec 30)
    assert len(res.snapshot.periods) == 1
    p = res.snapshot.periods[0]
    assert p.fiscal_period_end == "2025-12-31"
    assert p.total_revenue == 1000.0
    assert p.free_cash_flow == 150.0
    # Verify that total_debt summed long term (500) + short term (100) = 600
    assert p.total_debt == 600.0


@pytest.mark.parametrize(
    "dates",
    [
        ["2026-09-30", "2026-06-30", "2025-12-31", "2025-09-30"],
        ["2026-09-30", "2025-12-31", "2025-09-30", "2025-06-30"],
    ],
)
def test_rolling_ttm_rejects_missing_fiscal_quarters(dates):
    financials = pd.DataFrame(
        [[200.0, 100.0, 80.0, 60.0], [80.0, 20.0, 20.0, 20.0]],
        index=["Total Revenue", "Gross Profit"],
        columns=pd.to_datetime(dates),
    )
    assert _build_rolling_ttm_period(financials, None) is None


def test_rolling_ttm_accepts_off_calendar_52_53_week_quarter_ends():
    dates = pd.to_datetime(["2026-10-03", "2026-06-27", "2026-03-28", "2025-12-27"])
    financials = pd.DataFrame(
        [[200.0, 100.0, 80.0, 60.0], [80.0, 20.0, 20.0, 20.0]],
        index=["Total Revenue", "Gross Profit"],
        columns=dates,
    )
    ttm = _as_period(_build_rolling_ttm_period(financials, None))
    assert ttm is not None
    assert ttm.period_type == "ttm"
    assert ttm.total_revenue == 440.0
    assert ttm.gross_profit == 140.0


def test_rolling_ttm_does_not_fill_missing_latest_income_period_from_older_quarter():
    financial_dates = pd.to_datetime(["2026-06-30", "2026-03-31", "2025-12-31"])
    cashflow_dates = pd.to_datetime(["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31"])
    financials = pd.DataFrame(
        [[100.0, 80.0, 60.0], [20.0, 20.0, 20.0]],
        index=["Total Revenue", "Gross Profit"],
        columns=financial_dates,
    )
    cashflow = pd.DataFrame(
        [[50.0, 25.0, 20.0, 15.0]],
        index=["Operating Cash Flow"],
        columns=cashflow_dates,
    )

    ttm = _as_period(_build_rolling_ttm_period(financials, cashflow))
    assert ttm is not None
    assert ttm.fiscal_period_end == "2026-09-30 (TTM)"
    assert ttm.total_revenue is None
    assert ttm.gross_profit is None

    from tools.market.sector_kpi_engine import compute_sector_kpis

    for industry, name in (
        ("Semiconductors", "Gross Margin (%)"),
        ("Software - Infrastructure", "Subscription / Gross Margin"),
    ):
        summary = compute_sector_kpis(
            sector="Technology",
            periods=[],
            industry=industry,
            ttm_period=ttm,
        )
        gross_margin = next(kpi for kpi in summary.kpis if kpi.name == name)
        assert gross_margin.status == "unavailable"
        assert gross_margin.value is None
        assert gross_margin.period_basis == "ttm"


@pytest.mark.parametrize("market, filed", [("US", True), ("TH", False)])
def test_the_filed_operating_income_and_every_lease_reach_the_periods(market, filed):
    _AUTOPSY_ERROR_CACHE.clear()
    symbol = "AAA" if market == "US" else "AAA.BK"
    asset = ResolvedAsset(
        raw_symbol=symbol, provider_symbol=symbol, market=market, confidence="high", eligible_for_financial_autopsy=True,
        asset_class=AssetClass.STOCK_US if market == "US" else AssetClass.STOCK_TH,
    )
    quarters = pd.to_datetime(["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31"])
    rows = ["Total Revenue", "Operating Income", "Total Operating Income As Reported"]
    year = pd.DataFrame([[400.0], [120.0], [100.0]], index=rows, columns=pd.to_datetime(["2025-12-31"]))
    by_quarter = pd.DataFrame([[100.0] * 4, [30.0] * 4, [30.0, 30.0, 10.0, 30.0]], index=rows, columns=quarters)
    debt = pd.DataFrame([[50.0]], index=["Total Debt"], columns=pd.to_datetime(["2025-12-31"]))
    debt_now = pd.DataFrame([[65.0]], index=["Total Debt"], columns=quarters[:1])
    info = {"currency": "USD", "financialCurrency": "USD", "totalDebt": 130, "mostRecentQuarter": 1790726400}  # 2026-09-30
    raw = (info, year, None, debt, by_quarter, None, {"2025-12-31": "USD"}, debt_now)
    with patch("tools.market.financial_autopsy._fetch_autopsy_raw", return_value=raw):
        snapshot = get_financial_autopsy(asset).snapshot
    newest, trailing = snapshot.periods[0], snapshot.ttm_period
    assert (newest.operating_income, trailing.operating_income) == ((100, 100) if filed else (120, 120))
    assert (newest.operating_income_is_filed, trailing.operating_income_is_filed) == (filed, filed)
    special = (newest.operating_income_before_special_items, trailing.operating_income_before_special_items)
    assert special == ((120, 120) if filed else (None, None))
    assert (newest.total_debt, newest.total_debt_with_leases) == (50, 100)


def _statement(rows, *ends):
    return pd.DataFrame(rows, index=pd.to_datetime(list(ends))).T


def _snapshot_of(quarters, trailing):
    _AUTOPSY_ERROR_CACHE.clear()
    asset = ResolvedAsset(
        raw_symbol="AAA", provider_symbol="AAA", market="US", confidence="high", eligible_for_financial_autopsy=True,
        asset_class=AssetClass.STOCK_US,
    )
    income = _statement({"Total Revenue": 100.0, "Net Income": 10.0}, *quarters)
    cash = _statement({"Operating Cash Flow": 20.0, "Capital Expenditure": -5.0}, *quarters)
    year = _statement({"Total Revenue": 300.0, "Net Income": 30.0}, "2025-12-31")
    raw = ({"currency": "USD"}, year, None, None, income, cash, {"2025-12-31": "USD"}, None, trailing)
    with patch("tools.market.financial_autopsy._fetch_autopsy_raw", return_value=raw):
        return get_financial_autopsy(asset).snapshot


GAP = ("2026-09-30", "2026-03-31", "2025-12-31", "2025-09-30")


def _trailing(end="2026-09-30", cash_end=None):
    return (
        _statement({"Total Revenue": 440.0, "Net Income": 44.0, "Operating Income": 60.0, "Total Operating Income As Reported": 55.0}, end),
        _statement({"Operating Cash Flow": 90.0, "Capital Expenditure": -120.0}, cash_end or end),
    )


def test_a_missing_quarter_is_covered_by_the_total_of_the_source():
    ttm = _snapshot_of(GAP, _trailing()).ttm_period
    assert (ttm.fiscal_period_end, ttm.period_type) == ("2026-09-30 (TTM)", "ttm")
    assert (ttm.total_revenue, ttm.net_income, ttm.operating_cash_flow, ttm.free_cash_flow) == (440, 44, 90, -30)
    assert (ttm.operating_income, ttm.operating_income_before_special_items) == (55, 60)


@pytest.mark.parametrize("trailing", [
    None, (None, None), _trailing(end="2026-06-30"), _trailing(cash_end="2026-06-30"),
])
def test_an_older_or_incomplete_total_is_not_used(trailing):
    assert _snapshot_of(GAP, trailing).ttm_period is None


FOUR = ("2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31")


def test_four_quarters_go_before_the_total_of_the_source():
    assert _snapshot_of(FOUR, _trailing()).ttm_period.total_revenue == 400


def test_a_newer_total_goes_before_four_older_quarters():
    ttm = _snapshot_of(FOUR, _trailing(end="2026-12-31")).ttm_period
    assert (ttm.fiscal_period_end, ttm.total_revenue) == ("2026-12-31 (TTM)", 440)


def test_a_newer_total_that_lacks_a_line_is_not_used():
    income, cash = _trailing(end="2026-12-31")
    ttm = _snapshot_of(FOUR, (income, cash.drop(index="Capital Expenditure"))).ttm_period
    assert (ttm.fiscal_period_end, ttm.total_revenue, ttm.capital_expenditure) == ("2026-09-30 (TTM)", 400, 20)


@pytest.mark.parametrize("quarters, newest_filed, asked", [
    (GAP, "2026-09-27", True), (FOUR, None, True), (FOUR, "2026-09-27", False), (FOUR, "2026-12-27", True),
])
def test_the_total_is_asked_for_unless_the_quarters_are_known_to_be_complete(quarters, newest_filed, asked):
    income, cash = _trailing()
    ticker = SimpleNamespace(
        info={"mostRecentQuarter": pd.Timestamp(newest_filed).timestamp()} if newest_filed else {}, financials=income, cashflow=cash, balance_sheet=income, ttm_income_stmt=income, ttm_cashflow=cash,
        quarterly_financials=_statement({"Net Income": 10.0}, *quarters),
        quarterly_cashflow=_statement({"Operating Cash Flow": 20.0}, *quarters), quarterly_balance_sheet=None,
    )
    with patch("tools.market.company_data.yahoo_source.yf.Ticker", return_value=ticker), \
            patch("tools.market.company_data.yahoo_source.fetch_currencies", return_value=None):
        assert (_fetch_autopsy_raw("AAA")[8] is not None) is asked


def test_more_stocks_at_once_than_places_wait_for_their_turn(monkeypatch):
    def slow(symbol):
        time.sleep(0.7)
        raise RuntimeError(symbol)

    monkeypatch.setattr(autopsy, "_fetch_autopsy_raw", slow)
    assets = [ResolvedAsset(raw_symbol=s, provider_symbol=s, asset_class=AssetClass.STOCK_US, market="US", confidence="high",
                            eligible_for_financial_autopsy=True) for s in ("QA", "QB", "QC", "QD", "QE", "QF")]
    with ThreadPoolExecutor(len(assets)) as pool:
        codes = {result.error_code for result in pool.map(autopsy.get_financial_autopsy, assets)}
    assert codes == {"PROVIDER_ERROR"}  # each one was asked for


def test_a_full_queue_is_not_remembered_as_a_failure(monkeypatch):
    asset = ResolvedAsset(raw_symbol="QG", provider_symbol="QG", asset_class=AssetClass.STOCK_US, market="US", confidence="high",
                          eligible_for_financial_autopsy=True)

    def answer(error):
        def run(*args, **kwargs):
            raise error
        monkeypatch.setattr(autopsy, "_run_with_deadline", run)
        return autopsy.get_financial_autopsy(asset).error_code

    assert answer(autopsy.ProviderBusyError()) == "PROVIDER_BUSY"
    assert answer(RuntimeError()) == "PROVIDER_ERROR"


@pytest.mark.parametrize("quarters, expected", [
    ({"interest_expense": 40.0, "operating_income": 120.0}, (40.0, 120.0)),
    ({"interest_expense": None, "operating_income": 120.0}, (10.0, 100.0)),  # not 120 over 10
    ({"interest_expense": 40.0, "operating_income": None, "ebit": 130.0}, (40.0, 130.0)),
    ({"interest_expense": 40.0, "operating_income": -5.0}, (40.0, -5.0)),
    (None, (10.0, 100.0)),
])
def test_interest_and_the_profit_that_paid_it_are_of_one_period(quarters, expected):
    year = FinancialAutopsyPeriod(fiscal_period_end="2025-12-31", interest_expense=10.0, operating_income=100.0)
    accounts = FinancialAutopsySnapshot(
        ticker="AAA", provider_symbol="AAA", market="US", currency="USD", retrieval_timestamp="", periods=[year],
        ttm_period=None if quarters is None else FinancialAutopsyPeriod(fiscal_period_end="2026-09-30 (TTM)", **quarters),
    )
    assert interest_and_profit(accounts) == expected
