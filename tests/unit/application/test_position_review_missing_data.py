"""Missing fundamentals must be reported as gaps, never replaced with invented numbers."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from application.equity.position_review_service import PositionReviewApplicationService
from tools.market.adapters import position_review_adapter as adapter_module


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


@pytest.mark.parametrize("failure", ["raises", "empty"])
def test_adapter_returns_none_when_yahoo_has_no_data(monkeypatch, failure):
    def ticker(_symbol):
        if failure == "raises":
            raise RuntimeError("offline")
        return SimpleNamespace(info={}, calendar=None, income_stmt=None)

    monkeypatch.setattr(adapter_module.yf, "Ticker", ticker)
    profile = adapter_module.YFinancePositionReviewAdapter().get_stock_profile("ACME")
    assert profile.pop("company_name") == "ACME"
    assert set(profile.values()) == {None}


def test_review_without_fundamentals_omits_figures_and_lists_gaps():
    report = _review({})
    assert report.decompositions == []
    assert report.then_vs_now.now_price == 399.0
    assert report.then_vs_now.now_pe is None and report.then_vs_now.now_growth_pct is None
    for text in ("Trailing EPS data is unavailable", "Current P/E is unavailable", "Revenue growth is unavailable",
                 "5-year P/E high is unavailable"):
        assert _has_gap(report, text)


def test_forward_pe_is_labelled_when_trailing_is_missing():
    report = _review({"trailing_eps": -2.0, "forward_pe": 40.0})
    assert report.then_vs_now.now_pe == 40.0
    assert _has_gap(report, "forward estimate")
    assert not _has_gap(_review({"trailing_pe": 30.0, "forward_pe": 40.0}), "forward estimate")


def test_unknown_growth_is_not_described_as_moderated():
    profile = {"trailing_eps": 5.0, "eps_1y": 5.0, "trailing_pe": 80.0}
    assert "growth moderated" not in _review(profile).then_vs_now.thesis_reflection_question
    assert "growth moderated" in _review({**profile, "revenue_growth_pct": -3.0}).then_vs_now.thesis_reflection_question


@pytest.mark.parametrize(("high", "fires"), [(None, False), (60.0, False), (31.0, True), (30.0, True)])
def test_valuation_ceiling_uses_only_a_real_five_year_high(high, fires):
    report = _review({"trailing_eps": 10.0, "trailing_pe": 30.0, "pe_5y_high": high})
    assert any(t.trigger_id == "VAL_CEILING_STRETCHED" for t in report.triggers) is fires


@pytest.mark.parametrize(("ticker", "market", "asked"), [
    ("PTT", "TH", "PTT.BK"), ("PTT.BK", "US", "PTT.BK"), ("NVDA", "US", "NVDA"), ("BRK-B", "US", "BRK-B"),
])
def test_fundamentals_are_requested_with_the_exchange_suffix(ticker, market, asked):
    requested = []
    provider = SimpleNamespace(get_stock_profile=lambda symbol: requested.append(symbol) or {})
    PositionReviewApplicationService(ohlcv_service=_Ohlcv(), fundamentals_provider=provider).run_position_review(ticker, market=market)
    assert requested == [asked]
