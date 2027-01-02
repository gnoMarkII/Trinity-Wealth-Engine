"""The NotebookLM report says what the analysis holds, and "N/A" where it holds nothing."""
import pytest

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from tests.analyses import raw_signals
from tools.market.notebooklm.analysis import format_latest_analysis
from tools.market.notebooklm.financials import format_financials
from tools.market.notebooklm.market import format_market_derivatives


def _snapshot(history=None, **quant):
    return EquityCorpusSnapshot(
        ticker="TEST",
        snapshot_at="2026-12-02T00:00:00Z",
        market="US",
        latest_analysis={"ticker": "TEST", "market": "US", "analysis_date": "2026-12-01", "evaluated_at": "2026-12-01T08:00:00Z", "quant_signals": raw_signals("TEST", **quant)},
        analyst_context={"earnings_history": history} if history is not None else None,
    )


def _years(before, now):
    return {"historical_financials_3y": [
        {"fiscal_year": "2024A", "gross_margin_pct": 90.0},
        {"fiscal_year": "2025A", "gross_margin_pct": before},
        {"fiscal_year": "2026A", "gross_margin_pct": now},
    ]}


@pytest.mark.parametrize("quant, words", [
    ({"reverse_dcf_result": _years(42.1, 40.5)}, "Declined (2025A 42.1% -> 2026A 40.5%)"),
    ({"reverse_dcf_result": _years(40.5, 42.1)}, "Improved (2025A 40.5% -> 2026A 42.1%)"),
    ({"reverse_dcf_result": _years(40.5, 40.5)}, "Unchanged (2025A 40.5% -> 2026A 40.5%)"),
    ({"reverse_dcf_result": _years(None, 40.5), "piotroski_breakdown": {"delta_gross_margin_improved": False}}, "Not improved"),
    ({"piotroski_breakdown": {"delta_gross_margin_improved": True}}, "Improved"),
    ({}, "N/A"),
])
def test_gross_margin_is_never_called_stable_unseen(quant, words):
    assert f"Gross Margin Trend YoY: `{words}`" in format_latest_analysis(_snapshot(**quant))


def test_macro_headwind_says_what_it_did():
    held = {"macro_alignment_status": "headwind", "data_quality_flags": ["macro_regime_headwind:scorecard"]}
    text = format_latest_analysis(_snapshot(deterministic_scorecard=held))
    assert "**Macro Alignment:** `headwind` (Execution Readiness held to at most 6.0)" in text

    # A headwind for the sector alone does not touch the score
    text = format_latest_analysis(_snapshot(deterministic_scorecard={"macro_alignment_status": "headwind"}))
    assert "**Macro Alignment:** `headwind`\n" in text

    assert "**Macro Alignment:** `unavailable`\n" in format_latest_analysis(_snapshot(deterministic_scorecard={}))


def test_beats_count_only_quarters_with_a_result_and_an_estimate():
    history = [
        {"date_str": "2027-02-01", "eps_estimate": 1.4},
        {"date_str": "2026-11-01", "eps_actual": 1.3, "eps_estimate": 1.2},
        {"date_str": "2026-08-01", "eps_actual": 1.1, "eps_estimate": 1.2},
        {"date_str": "2026-05-01", "eps_actual": 1.0},
    ]
    assert "Earnings Beat Frequency: `1/2 quarters`" in format_latest_analysis(_snapshot(history))
    assert "`1/2` quarters beat (`50%`) | Upcoming Estimates: `1`" in format_market_derivatives(_snapshot(history))
    assert "Earnings Beat Frequency: `N/A`" in format_latest_analysis(_snapshot([]))


def test_unknown_is_not_zero():
    text = format_latest_analysis(_snapshot(eps_revision_net_30d=None, dividend_yield_pct=None))
    assert "Guidance Revision Trend: `N/A net revisions (30D change: N/A%)`" in text
    assert "Div: `N/A%`" in text


@pytest.mark.parametrize("period, name", [("annual", "Annual GAAP Operating Margin"), ("ttm", "TTM GAAP Operating Margin")])
def test_filed_margin_is_named_after_its_period(period, name):
    snapshot = _snapshot(gaap_operating_margin={"value_pct": 21.5, "period_type": period, "period_end": "2026-09-30"})
    for text in (format_latest_analysis(snapshot), format_financials(snapshot)):
        assert f"**{name}:** `21.5%`" in text


def test_debt_and_tax_come_from_what_the_valuation_used():
    used = {"synthetic_credit_rating": "A", "fixed_parameters": {"cost_of_debt_pct": 5.1, "tax_rate_pct": 21.0}}
    snapshot = _snapshot(reverse_dcf_result=used)
    for text in (format_latest_analysis(snapshot), format_financials(snapshot)):
        assert "Pre-Tax Cost of Debt: `5.1%` | Tax Rate: `21.0%`" in text


def test_yield_shock_is_money_per_share_not_percent():
    shock = {"macro_yield_shock_50bps_delta": -0.77, "macro_yield_shock_100bps_delta": -1.47}
    text = format_latest_analysis(_snapshot(reverse_dcf_result={"intrinsic_value_today": 20.0, "sensitivity_summary": shock}))
    assert "Target Price Change if 10Y Yield +50bps: `$-0.77`, +100bps: `$-1.47`" in text


def test_no_interest_means_no_coverage():
    used = {"intrinsic_value_today": 20.0, "synthetic_credit_rating": "AAA", "interest_coverage_ratio": None}
    snapshot = _snapshot(reverse_dcf_result=used, interest_coverage=None)
    for text in (format_latest_analysis(snapshot), format_financials(snapshot)):
        assert "Nonex" not in text


def test_waterfall_and_time_come_from_the_analysis():
    text = format_latest_analysis(_snapshot(
        composite_score=62.5,
        composite_score_waterfall={
            "base_weight_normalized_pct": {"value": 60.0, "quality": 40.0},
            "pillar_contributions": {"value": 30.0, "quality": 32.5},
            "available_dimensions_count": 2,
        },
    ))
    assert "**Evaluated At (UTC):** 2026-12-01T08:00:00Z" in text
    assert "`Weights %={'value': 60.0, 'quality': 40.0}`" in text and "`Dimensions with data=2 of 5`" in text
