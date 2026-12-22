"""Unit tests for core/portfolio/fund_performance_calculator.py."""
import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from core.portfolio.fund_performance_calculator import (
    DEFAULT_RISK_FREE_RATE_PCT,
    build_fund_return_series,
    classify_dividend_policy,
    compute_holdings_overlap,
    compute_master_benchmark_overlay,
    compute_multi_fund_comparison,
    compute_single_fund_performance,
    compute_weekly_pairwise_correlation,
    filter_and_downsample_series,
    infer_fund_currency,
)
from core.portfolio.fund_performance_models import FundFacts, FundNavPoint


def _build_linear_series(start: date, days: int, start_nav: float = 10.0, daily_step: float = 0.01):
    out = []
    for i in range(days):
        d = start + timedelta(days=i)
        out.append((d.isoformat(), Decimal(str(round(start_nav + i * daily_step, 4)))))
    return out


def test_classify_dividend_policy_real_world_names():
    assert classify_dividend_policy("SCBSE", "กองทุนเปิดไทยพาณิชย์ซีเล็คท์ อิควิตี้ ฟันด์ (จ่ายเงินปันผล)") == "PAYING"
    assert classify_dividend_policy("1VAL-RD", "กองทุนเปิดวรรณแวลู จ่ายปันผล") == "PAYING"
    assert classify_dividend_policy("K-USXNDQ-A(A)", "กองทุนเปิดเค หุ้นยูเอส (ไม่จ่ายเงินปันผล)") == "NON_PAYING"
    assert classify_dividend_policy("B-GLOBAL", "กองทุนเปิดบัวหลวงโกลบอล ไม่จ่ายปันผล") == "NON_PAYING"
    assert classify_dividend_policy("K-STAR-I(D)", "กองทุนเปิดเค สตาร์") == "UNKNOWN"
    assert classify_dividend_policy("K-VALUERMF", "กองทุนเปิดเค หุ้นปันผลเพื่อการเลี้ยงชีพ") == "UNKNOWN"
    assert classify_dividend_policy("NEW-FUND", None) == "UNKNOWN"
    assert classify_dividend_policy("B-GLOBAL", "กองทุนเปิดบัวหลวงโกลบอลอิควิตี้") == "UNKNOWN"


def test_infer_fund_currency():
    assert infer_fund_currency("K-USA-USD", "กองทุนหุ้นสหรัฐ") == ("USD", "INFERRED")
    assert infer_fund_currency("SCBUSA", "ชนิดสกุลเงินดอลลาร์สหรัฐ") == ("USD", "INFERRED")
    assert infer_fund_currency("SCBS&P500E", "กองทุนเปิดไทยพาณิชย์") == ("THB", "DEFAULT")


def test_fixed_horizon_returns_vs_selected_timeframe_risk():
    start = date(2022, 1, 1)
    # ~4 years of daily data with steady climb + a drawdown dip
    series = []
    nav = Decimal("10.0000")
    for i in range(1465):
        d = start + timedelta(days=i)
        if 800 <= i < 830:
            nav -= Decimal("0.05")
        elif 830 <= i < 890:
            nav += Decimal("0.04")
        else:
            nav += Decimal("0.01")
        series.append((d.isoformat(), nav))

    perf_1y = compute_single_fund_performance("TEST-A", series, timeframe="1Y", name_th="ไม่จ่ายเงินปันผล")
    perf_3y = compute_single_fund_performance("TEST-A", series, timeframe="3Y", name_th="ไม่จ่ายเงินปันผล")
    perf_ytd = compute_single_fund_performance("TEST-A", series, timeframe="YTD", name_th="ไม่จ่ายเงินปันผล")

    # Trailing returns are fixed-horizon regardless of selected timeframe
    assert perf_1y.returns == perf_3y.returns
    assert perf_1y.returns == perf_ytd.returns
    assert perf_1y.returns.return_1y_pct is not None
    assert perf_1y.returns.cagr_3y_pct is not None
    assert perf_1y.returns.since_inception_cagr_pct is not None
    assert perf_1y.returns.cagr_5y_pct is None  # only ~4y of data

    # Risk metrics change by timeframe
    assert perf_1y.risk.max_drawdown_pct == Decimal("0.00")
    assert perf_3y.risk.max_drawdown_pct is not None
    assert perf_3y.risk.max_drawdown_pct < Decimal("0")
    assert perf_3y.risk.max_drawdown_peak_date is not None
    assert perf_3y.risk.max_drawdown_trough_date is not None
    assert perf_3y.risk.recovery_days is not None and perf_3y.risk.recovery_days > 0

    # Sharpe is None for short timeframes (< 1Y)
    assert perf_ytd.risk.sharpe_proxy is None
    assert perf_1y.risk.sharpe_proxy is not None
    assert perf_3y.risk.sharpe_proxy is not None
    assert perf_3y.risk.risk_free_rate_pct == DEFAULT_RISK_FREE_RATE_PCT


def test_exact_trailing_return_math_and_deduplication():
    series = [
        ("2025-12-30", Decimal("10.0000")),
        ("2025-12-30", Decimal("10.0000")),  # duplicate
        ("2026-01-01", Decimal("-5.0000")),  # ignored invalid
        ("2026-06-30", Decimal("11.0000")),
        ("2026-12-30", Decimal("12.0000")),
        ("2026-12-31", Decimal("12.6000")),
    ]
    perf = compute_single_fund_performance("MATH-A", series, timeframe="MAX", name_th="กองทุน")
    assert perf.latest_nav == Decimal("12.6000")
    assert perf.latest_nav_date == "2026-12-31"
    assert perf.daily_percent_change == Decimal("5.00")  # (12.6 / 12.0 - 1) * 100
    assert perf.returns.return_ytd_pct == Decimal("26.00")  # (12.6 / 10.0 - 1) * 100
    assert perf.returns.return_1y_pct == Decimal("26.00")
    assert perf.data_quality == "INSUFFICIENT"  # only 4 valid points < 20
    assert perf.risk.annualized_vol_pct is None
    assert perf.risk.max_drawdown_pct is None


def test_insufficient_and_limited_data_quality():
    short_series = _build_linear_series(date(2026, 6, 1), 15)
    perf_insuff = compute_single_fund_performance("SHORT-A", short_series, timeframe="1Y")
    assert perf_insuff.data_quality == "INSUFFICIENT"
    assert perf_insuff.observations == 15
    assert perf_insuff.risk.annualized_vol_pct is None

    limited_series = _build_linear_series(date(2026, 5, 1), 120)
    perf_limited = compute_single_fund_performance("LIM-A", limited_series, timeframe="3Y")
    assert perf_limited.data_quality == "LIMITED"
    assert perf_limited.risk.annualized_vol_pct is not None
    assert perf_limited.risk.sharpe_proxy is None  # actual span < 350 days


def test_empty_series_returns_clean_insufficient():
    perf = compute_single_fund_performance("EMPTY-A", [], timeframe="3Y", name_th="จ่ายเงินปันผล")
    assert perf.latest_nav is None
    assert perf.daily_percent_change is None
    assert perf.observations == 0
    assert perf.data_quality == "INSUFFICIENT"
    assert perf.dividend_policy == "PAYING"
    assert perf.caveat_message_th is not None
    assert perf.nav_series == ()


def test_downsample_preserves_boundaries_and_mdd_indices():
    pts = [
        FundNavPoint(date=(date(2023, 1, 1) + timedelta(days=i)).isoformat(), nav=Decimal(10 + i * Decimal("0.01")), drawdown_pct=Decimal("0"))
        for i in range(600)
    ]
    downsampled = filter_and_downsample_series(pts, timeframe="3Y", max_points=100, preserve_indices=(123, 456))
    dates = {p.date for p in downsampled}
    assert len(downsampled) <= 100
    assert pts[0].date in dates
    assert pts[-1].date in dates
    assert pts[123].date in dates
    assert pts[456].date in dates


def test_weekly_correlation_staggered_and_insufficient_weeks():
    # Two funds moving nearly identically over 260 days (staggered slightly on alternating weeks)
    start = date(2025, 1, 1)
    series_a = []
    series_b = []
    nav_a = Decimal("10.0")
    nav_b = Decimal("20.0")
    for i in range(300):
        d = (start + timedelta(days=i)).isoformat()
        delta = Decimal("0.20") if (i // 5) % 2 == 0 else Decimal("-0.12")
        nav_a += delta
        nav_b += delta * Decimal("2.0")
        series_a.append((d, nav_a))
        series_b.append((d, nav_b))

    corr = compute_weekly_pairwise_correlation(series_a, series_b, symbol_a="A", symbol_b="B", window_timeframe="1Y")
    assert corr.correlation is not None
    assert corr.correlation > Decimal("0.90")
    assert corr.common_weeks >= 26
    assert corr.warning_th is None

    # Short overlap < 26 weeks -> None + warning
    short_corr = compute_weekly_pairwise_correlation(series_a[:60], series_b[:60], window_timeframe="1Y")
    assert short_corr.correlation is None
    assert short_corr.warning_th is not None

    # Zero variance -> None
    flat_a = [(d, Decimal("10.0")) for d, _ in series_a]
    flat_corr = compute_weekly_pairwise_correlation(flat_a, series_b, window_timeframe="1Y")
    assert flat_corr.correlation is None
    assert flat_corr.warning_th is not None


def test_multi_fund_comparison_alignment_currency_warning_and_overlap():
    start = date(2025, 1, 1)
    s1 = [((start + timedelta(days=i)).isoformat(), Decimal("10.0") + Decimal(i) * Decimal("0.02")) for i in range(250)]
    s2 = [((start + timedelta(days=i + 20)).isoformat(), Decimal("50.0") + Decimal(i) * Decimal("0.08")) for i in range(250)]

    res = compute_multi_fund_comparison(
        [
            {"symbol": "FUND-THB", "status": "OK", "name_th": "กองไทย", "series": s1},
            {"symbol": "FUND-USD", "status": "OK", "name_th": "กองดอลลาร์", "series": s2},
        ],
        timeframe="3M",
        constituents_by_symbol={
            "FUND-THB": [{"name": "Microsoft", "ticker": "MSFT", "percent": Decimal("7.0")}],
            "FUND-USD": [{"name": "Microsoft Corp", "ticker": "MSFT", "percent": Decimal("5.5")}],
        },
    )
    assert res.correlation_window == "1Y"  # short timeframe uses 1Y correlation window
    assert res.currency_warning_th is not None
    assert res.aligned_start_date is not None
    assert len(res.normalized_series) > 0
    assert len(res.overlapping_holdings) == 1
    assert res.overlapping_holdings[0].ticker == "MSFT"
    assert res.overlapping_holdings[0].overlap_weight_pct == Decimal("5.50")


def test_master_benchmark_overlay_fx_and_missing_fx():
    start = date(2025, 1, 1)
    fund_s = [((start + timedelta(days=i)).isoformat(), Decimal("10.0") + Decimal(i) * Decimal("0.05")) for i in range(40)]
    master_s = [((start + timedelta(days=i)).isoformat(), Decimal("400.0") + Decimal(i) * Decimal("2.0")) for i in range(40)]
    # Weakening USD/THB: 35.0 -> 36.0 increases THB return of USD ETF
    fx_s = [((start + timedelta(days=i)).isoformat(), Decimal("35.0") + Decimal(i) * Decimal("0.025")) for i in range(40)]

    # 1. Missing FX for THB fund -> hidden (UNAVAILABLE_NO_FX)
    ov_no_fx = compute_master_benchmark_overlay(fund_s, "IVV", master_s, (), fund_currency="THB", timeframe="1Y")
    assert ov_no_fx.status == "UNAVAILABLE_NO_FX"
    assert ov_no_fx.aligned_series == ()

    # 2. Valid FX for THB fund -> FX-converted Base-100 & tracking difference
    ov_ok = compute_master_benchmark_overlay(
        fund_s, "IVV", master_s, fx_s, fund_currency="THB", fx_hedging="UNHEDGED",
        fund_return_basis="TOTAL_RETURN", timeframe="1Y",
    )
    assert ov_ok.status == "AVAILABLE"
    assert ov_ok.fx_converted is True
    assert ov_ok.price_basis == "DIVIDEND_ADJUSTED_CLOSE"
    assert len(ov_ok.aligned_series) == 40
    assert ov_ok.tracking_difference_pct is not None
    assert ov_ok.benchmark_window_return_pct is not None
    assert ov_ok.fund_window_return_pct is not None
    assert ov_ok.tracking_difference_pct == ov_ok.fund_window_return_pct - ov_ok.benchmark_window_return_pct

    # 3. USD fund needs no FX conversion
    ov_usd = compute_master_benchmark_overlay(fund_s, "IVV", master_s, (), fund_currency="USD", timeframe="1Y")
    assert ov_usd.status == "AVAILABLE"
    assert ov_usd.fx_converted is False


def _real_case(symbol: str):
    path = Path(__file__).resolve().parents[2] / "fixtures" / "fund_total_return_cases.json"
    case = json.loads(path.read_text(encoding="utf-8"))[symbol]
    nav = [(d, Decimal(v)) for d, v in case["nav"]]
    facts = FundFacts(
        dividends=tuple((d, Decimal(v)) for d, v in case["dividends"]),
        annual_returns_pct=tuple((y, Decimal(v)) for y, v in case["annual_returns_pct"]),
    )
    return nav, facts


@pytest.mark.parametrize(
    ("symbol", "field", "expected"),
    [
        ("B-USALPHA", "return_1y_pct", "-7.00"),
        ("B-USALPHA", "cagr_3y_pct", "7.59"),
        ("B-FUTURE", "return_1y_pct", "3.47"),
        ("B-FUTURE", "cagr_5y_pct", "-2.51"),
        ("SCBSEMI(SSFE)", "return_1y_pct", "46.35"),
        ("SCBSEMI(SSFE)", "cagr_3y_pct", "34.49"),
        ("SCBS&P500E", "return_1y_pct", "5.86"),
        ("SCBS&P500E", "cagr_3y_pct", "12.76"),
        ("B-ASIATECH", "return_6m_pct", "-22.24"),
        ("LHINNO-E", "cagr_3y_pct", "9.00"),
    ],
)
def test_returns_match_published_total_returns(symbol, field, expected):
    """Real NAV/dividend history (2026-12) must reproduce the provider's published figures."""
    nav, facts = _real_case(symbol)
    perf = compute_single_fund_performance(symbol, nav, facts=facts)
    assert getattr(perf.returns, field) == Decimal(expected)
    assert perf.return_basis == "TOTAL_RETURN"
    assert perf.dividend_data_quality == "COMPLETE"


def test_duplicate_and_missing_dividends_are_flagged_partial():
    nav, facts = _real_case("1DIV")
    perf = compute_single_fund_performance("1DIV", nav, facts=facts)
    # 0.45 is listed on 2026-01-30 (NAV fell 3.8%) and again on 2026-02-03 (NAV rose).
    assert perf.returns.return_1y_pct == Decimal("28.85")
    assert perf.dividend_data_quality == "PARTIAL"
    assert "2026-02-03" in perf.caveat_message_th
    assert "2025" in perf.caveat_message_th


def test_total_return_series_reinvests_on_ex_date_and_keeps_displayed_nav():
    nav = [
        ("2026-01-05", Decimal("10")),
        ("2026-01-06", Decimal("9")),
        ("2026-01-08", Decimal("9.9")),
    ]
    paid = FundFacts(dividends=(("2026-01-05", Decimal("5")), ("2026-01-06", Decimal("1")), ("2026-02-01", Decimal("3"))))
    result = build_fund_return_series(nav, paid)
    # First-day and future distributions do not count; 1 / 9 of a unit is reinvested on the ex-date.
    assert [round(v, 6) for _, v in result.series] == [Decimal("10"), Decimal("10"), Decimal("11")]

    perf = compute_single_fund_performance("X", nav, facts=paid, timeframe="MAX", min_observations=2)
    assert perf.latest_nav == Decimal("9.9000")
    assert [p.nav for p in perf.nav_series] == [Decimal("10.0000"), Decimal("9.0000"), Decimal("9.9000")]
    assert perf.risk.max_drawdown_pct == Decimal("0.00")

    # A distribution dated on a non-trading day is applied on the next NAV date.
    holiday = build_fund_return_series(nav, FundFacts(dividends=(("2026-01-07", Decimal("0.99")),)))
    assert holiday.series[1][1] == Decimal("9")
    assert round(holiday.series[2][1], 6) == Decimal("10.89")


def test_same_amount_dividends_with_two_real_ex_dates_are_kept():
    nav = [("2026-01-05", Decimal("10")), ("2026-01-06", Decimal("9")), ("2026-01-08", Decimal("8"))]
    facts = FundFacts(dividends=(("2026-01-06", Decimal("1")), ("2026-01-08", Decimal("1"))))
    result = build_fund_return_series(nav, facts)
    assert result.removed_duplicate_dates == ()
    assert result.dividend_data_quality == "COMPLETE"


def test_unknown_dividends_are_not_treated_as_no_dividends():
    nav = _build_linear_series(date(2025, 1, 1), 60)
    unavailable = compute_single_fund_performance("X", nav, facts=FundFacts(dividend_policy="PAYING"))
    assert unavailable.return_basis == "NAV_PRICE_ONLY"
    assert unavailable.dividend_data_quality == "UNAVAILABLE"
    assert "ไม่รวมเงินปันผล" in unavailable.caveat_message_th

    confirmed_none = compute_single_fund_performance(
        "X", nav, facts=FundFacts(dividend_policy="NON_PAYING", currency="USD", dividends=())
    )
    assert confirmed_none.return_basis == "TOTAL_RETURN"
    assert confirmed_none.caveat_message_th is None
    assert (confirmed_none.currency, confirmed_none.currency_source) == ("USD", "PROVIDER")


def test_calendar_windows_clamp_month_end_and_reject_short_history():
    # 2024-02-29 minus 3 months -> 2023-11-29; minus 1 year -> clamped to 2023-02-28.
    series = [
        ("2023-02-27", Decimal("7")),
        ("2023-02-28", Decimal("8")),
        ("2023-03-01", Decimal("9")),
        ("2023-11-29", Decimal("10")),
        ("2023-11-30", Decimal("11")),
        ("2024-02-29", Decimal("12")),
    ]
    returns = compute_single_fund_performance("X", series).returns
    assert returns.return_3m_pct == Decimal("20.00")
    assert returns.return_1y_pct == Decimal("50.00")

    young = compute_single_fund_performance("Y", _build_linear_series(date(2026, 1, 30), 322), timeframe="1Y")
    assert young.returns.return_1y_pct is None
    assert young.returns.return_6m_pct is not None
    assert young.data_quality == "LIMITED"


def test_overlay_uses_usd_for_hedged_funds_and_withholds_uncertain_difference():
    start = date(2025, 1, 1)
    days = [(start + timedelta(days=i)).isoformat() for i in range(40)]
    fund = [(d, Decimal("10") + Decimal(i) * Decimal("0.05")) for i, d in enumerate(days)]
    master = [(d, Decimal("400") + Decimal(i) * Decimal("2")) for i, d in enumerate(days)]
    fx = [(d, Decimal("35") + Decimal(i) * Decimal("0.1")) for i, d in enumerate(days)]

    def overlay(hedging, basis="TOTAL_RETURN", fx_series=fx, currency="THB"):
        return compute_master_benchmark_overlay(
            fund, "IVV", master, fx_series, fund_currency=currency, fx_hedging=hedging,
            fund_return_basis=basis, timeframe="1Y",
        )

    hedged = overlay("HEDGED", fx_series=())
    assert hedged.status == "AVAILABLE"
    assert hedged.fx_converted is False
    assert hedged.benchmark_window_return_pct == Decimal("19.50")
    assert hedged.tracking_difference_pct == Decimal("0.00")

    unhedged = overlay("UNHEDGED")
    assert unhedged.fx_converted is True
    assert unhedged.benchmark_window_return_pct > Decimal("30")
    assert unhedged.tracking_difference_pct is not None

    for uncertain in (overlay("VARIABLE"), overlay("UNKNOWN"), overlay("HEDGED", basis="NAV_PRICE_ONLY")):
        assert uncertain.status == "AVAILABLE"
        assert uncertain.tracking_difference_pct is None
        assert "ไม่แสดงตัวเลขส่วนต่าง" in uncertain.note_th

    # USD/THB must never be applied to another share-class currency.
    assert overlay("UNHEDGED", currency="EUR").status == "UNAVAILABLE_NO_FX"


def test_comparison_uses_one_shared_window_and_total_returns():
    days = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(400)]
    payer = [(d, Decimal("10") if i < 300 else Decimal("9")) for i, d in enumerate(days)]
    flat = [(d, Decimal("20")) for d in days[:-3]]  # publishes NAV three days later than the payer
    res = compute_multi_fund_comparison(
        [
            {"symbol": "PAYER", "status": "OK", "series": payer, "facts": FundFacts(dividends=((days[300], Decimal("1")),))},
            {"symbol": "FLAT", "status": "OK", "series": flat, "facts": FundFacts(dividends=())},
        ],
        timeframe="1Y",
    )
    assert res.aligned_end_date == days[-4]
    assert dict(res.normalized_series[0].values) == {"PAYER": Decimal("100.00"), "FLAT": Decimal("100.00")}
    assert dict(res.normalized_series[-1].values) == {"PAYER": Decimal("100.00"), "FLAT": Decimal("100.00")}
    assert [f.data_quality for f in res.funds] == ["FULL", "FULL"]
    assert res.funds[0].risk.max_drawdown_pct == Decimal("0.00")
