"""Missing fundamentals must be reported as gaps, never replaced with invented numbers."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pandas as pd
import pytest

from application.equity.position_review_service import PositionReviewApplicationService
from core.equity_analytics.trailing_pe import ReportedEpsHistory
from core.thesis.models import FalsifierRule
from tools.market.adapters import position_review_adapter as adapter_module
from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache


class _Ohlcv:
    def get_ohlcv(self, ticker, range_str="5y", interval_str="1d"):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        return SimpleNamespace(candles=[
            SimpleNamespace(timestamp=(start + timedelta(days=i)).timestamp() * 1000, close=100.0 + i) for i in range(300)
        ])


def _review(profile):
    provider = SimpleNamespace(get_stock_profile=lambda _ticker: profile)
    return PositionReviewApplicationService(ohlcv_service=_Ohlcv(), fundamentals_provider=provider).run_position_review("ACME")


def _has_gap(report, text):
    return any(text in gap for gap in report.honest_gaps)


def _reports(eps=2.0, quarters=26, last=date(2025, 10, 1)):
    """Quarterly announcements 91 days apart, newest on `last`."""
    return [(last - timedelta(days=91 * i), eps) for i in range(quarters)]


def _closes(start=100.0, last=100.0):
    """Five years of daily closes ending with the candles' last day."""
    end = date(2025, 10, 27)
    return [(end - timedelta(days=i), start) for i in range(1820, 0, -1)] + [(end, last)]


@pytest.fixture(autouse=True)
def _empty_history_cache(monkeypatch):
    monkeypatch.setattr(adapter_module, "_history_cache", ThreadSafeTTLCache())
    monkeypatch.setattr(adapter_module, "get_asset_calendar", lambda _symbol: {})


@pytest.mark.parametrize("failure", ["raises", "empty"])
def test_adapter_returns_none_when_yahoo_has_no_data(monkeypatch, failure):
    def ticker(_symbol):
        if failure == "raises":
            raise RuntimeError("offline")
        return SimpleNamespace(info={})

    monkeypatch.setattr(adapter_module.yf, "Ticker", ticker)
    profile = adapter_module.YFinancePositionReviewAdapter().get_stock_profile("ACME")
    assert profile.pop("company_name") == "ACME"
    assert set(profile.values()) == {None}


@pytest.mark.parametrize(("reporting_currency", "loads"), [("USD", 1), ("TWD", 0)])
def test_adapter_loads_eps_history_once_and_only_in_the_trading_currency(monkeypatch, reporting_currency, loads):
    calls = []
    stamps = pd.to_datetime(["2026-02-01", "2025-11-01"])

    def history(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame({"Close": [10.0, 11.0]}, index=stamps)

    monkeypatch.setattr(adapter_module.yf, "Ticker", lambda _symbol: SimpleNamespace(
        info={"currency": "USD", "financialCurrency": reporting_currency}, history=history,
        get_earnings_dates=lambda limit: pd.DataFrame({"Reported EPS": [float("nan"), 1.5]}, index=stamps),
    ))
    adapter = adapter_module.YFinancePositionReviewAdapter()
    adapter.get_stock_profile("ACME")
    profile = adapter.get_stock_profile("ACME")
    assert len(calls) == loads
    if loads:
        assert calls[0]["auto_adjust"] is False
        assert profile["reported_eps"] == [(date(2026, 2, 1), None), (date(2025, 11, 1), 1.5)]
    else:
        assert profile["reported_eps"] is None


def test_review_without_fundamentals_omits_figures_and_lists_gaps():
    report = _review({})
    assert report.decompositions == []
    assert report.then_vs_now.now_price == 399.0
    assert report.then_vs_now.now_pe is None and report.then_vs_now.now_growth_pct is None
    for text in ("Reported EPS for the last four quarters is unavailable", "Current P/E is unavailable",
                 "Revenue growth is unavailable", "5-year P/E high is unavailable"):
        assert _has_gap(report, text)


def test_decomposition_uses_only_eps_announced_by_each_date():
    # The 1Y candle is 2025-02-17: quarters announced before it earned 1, later ones 2.
    reports = [(day, 2.0 if day > date(2025, 2, 17) else 1.0) for day, _ in _reports()]
    report = _review({"reported_eps": reports, "unadjusted_closes": _closes()})
    one_year = report.decompositions[0]
    assert (one_year.start_date, one_year.start_eps, one_year.end_eps) == ("2025-02-17", 4.0, 7.0)
    assert report.then_vs_now.then_pe == 25.0 and report.then_vs_now.now_pe == 57.0
    assert not any("estimated" in gap for gap in report.honest_gaps)


def test_missing_past_quarter_omits_only_that_horizon():
    reports = [(day, None if day == date(2024, 10, 2) else eps) for day, eps in _reports()]
    report = _review({"reported_eps": reports, "unadjusted_closes": _closes()})
    assert "1Y" not in [d.horizon_label for d in report.decompositions]
    assert _has_gap(report, "Reported EPS 1Y ago is unavailable")


def test_missing_latest_quarter_does_not_mix_eps_bases():
    reports = _reports()
    reports[0] = (reports[0][0], None)
    report = _review({"trailing_pe": 7.5, "reported_eps": reports, "unadjusted_closes": _closes()})
    assert report.decompositions == []
    assert report.then_vs_now.now_pe == 7.5 and report.then_vs_now.then_pe is None


def test_downtrend_rule_still_works_without_eps():
    class _Falling:
        def get_ohlcv(self, *args, **kwargs):
            candles = _Ohlcv().get_ohlcv("ACME").candles
            return SimpleNamespace(candles=[SimpleNamespace(timestamp=c.timestamp, close=500.0 - c.close) for c in candles])

    holding = SimpleNamespace(symbol="ACME", units=1, avg_cost_usd=200.0, unrealized_pnl_percent=-40.0, market_value_thb=1.0)
    state = SimpleNamespace(summary=SimpleNamespace(total_value_thb=100.0), holdings=[holding])
    report = PositionReviewApplicationService(
        ohlcv_service=_Falling(), portfolio_reader=lambda portfolio_id, refresh_prices: state
    ).run_position_review("ACME")
    assert any(t.trigger_id == "ANTI_AVERAGING_DOWN_RULE" for t in report.triggers)


def test_forward_pe_is_labelled_when_trailing_is_missing():
    report = _review({"forward_pe": 40.0})
    assert report.then_vs_now.now_pe == 40.0
    assert _has_gap(report, "forward estimate")
    assert not _has_gap(_review({"trailing_pe": 30.0, "forward_pe": 40.0}), "forward estimate")


def test_loss_making_company_has_no_pe_and_no_forward_substitute():
    report = _review({"forward_pe": 40.0, "reported_eps": _reports(eps=-1.0), "unadjusted_closes": _closes()})
    assert report.then_vs_now.now_pe is None
    assert _has_gap(report, "zero or negative")


def test_unknown_growth_is_not_described_as_moderated():
    profile = {"reported_eps": _reports(), "unadjusted_closes": _closes()}
    assert "growth moderated" not in _review(profile).then_vs_now.thesis_reflection_question
    assert "growth moderated" in _review({**profile, "revenue_growth_pct": -3.0}).then_vs_now.thesis_reflection_question


@pytest.mark.parametrize(("past_close", "fires"), [(600.0, False), (415.0, True), (300.0, True)])
def test_valuation_ceiling_compares_with_the_real_five_year_high(past_close, fires):
    report = _review({"reported_eps": _reports(), "unadjusted_closes": _closes(start=past_close, last=399.0)})
    assert any(t.trigger_id == "VAL_CEILING_STRETCHED" for t in report.triggers) is fires
    assert not _has_gap(report, "5-year P/E high")


def test_five_year_high_needs_five_years_of_data():
    history = ReportedEpsHistory([(day, Decimal("2")) for day, _ in _reports()])
    closes = [(day, Decimal(str(close))) for day, close in _closes()]
    assert history.five_year_pe_high(closes) == Decimal("12.5")
    assert history.five_year_pe_high(closes[400:]) is None
    short = ReportedEpsHistory([(day, Decimal("2")) for day, _ in _reports(quarters=12)])
    assert short.five_year_pe_high(closes) is None


@pytest.mark.parametrize("gaps", [(91, 182, 91), (91, 10, 91), (182, 182, 182)])
def test_irregular_reporting_has_no_trailing_eps(gaps):
    days = [date(2025, 10, 1)]
    for gap in gaps:
        days.append(days[-1] - timedelta(days=gap))
    assert ReportedEpsHistory([(day, Decimal("1")) for day in days]).trailing_eps(date(2025, 10, 27)) is None


@pytest.mark.parametrize(("ticker", "market", "asked"), [
    ("PTT", "TH", "PTT.BK"), ("PTT.BK", "US", "PTT.BK"), ("NVDA", "US", "NVDA"), ("BRK-B", "US", "BRK-B"),
])
def test_fundamentals_are_requested_with_the_exchange_suffix(ticker, market, asked):
    requested = []
    provider = SimpleNamespace(get_stock_profile=lambda symbol: requested.append(symbol) or {})
    PositionReviewApplicationService(ohlcv_service=_Ohlcv(), fundamentals_provider=provider).run_position_review(ticker, market=market)
    assert requested == [asked]


def _conditions(asset_type, thesis=None):
    holding = SimpleNamespace(symbol="ACME", asset_type=asset_type, units=1, market_value_thb=10)
    state = SimpleNamespace(holdings=[holding], summary=SimpleNamespace(total_value_thb=100))
    report = PositionReviewApplicationService(
        ohlcv_service=_Ohlcv(), portfolio_reader=lambda **_: state, thesis_provider=lambda _ticker: thesis
    ).run_position_review("ACME")
    return [t.condition_text for t in report.triggers if t.category == "fundamental_floor"]


def test_company_floors_are_not_used_for_a_fund_gold_or_cash():
    assert _conditions("Stock") == ["Operating Margin Floor < 15.0%", "ROIC vs WACC Spread < 0.0%"]
    assert [_conditions(kind) for kind in ("Fund", "Gold", "Cash")] == [[], [], []]


def test_floor_is_shown_with_its_unit():
    rules = [FalsifierRule("F1", "current_price", "<", Decimal("115708.27"), unit="THB"),
             FalsifierRule("F2", "revenue_growth_yoy", "<", Decimal("10.6"), unit="PERCENT")]
    assert _conditions("Gold", SimpleNamespace(falsifiers=rules)) == [
        "current_price < 115708.27 THB", "revenue_growth_yoy < 10.6%"]
