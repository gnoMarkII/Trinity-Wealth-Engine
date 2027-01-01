"""Unit tests for Equity NotebookLM Bundle Builder and Formatters."""
import json
from pathlib import Path
import pytest

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from tests.analyses import raw_report, raw_signals
from tools.market.notebooklm_bundle_builder import EquityExportBundleBuilder
from tools.market.notebooklm.analysis import format_historical_analyses, format_latest_analysis
from tools.market.notebooklm.context import format_research_guide
from tools.market.notebooklm.financials import (
    format_earnings_calls,
    format_financials,
    format_insider_ownership,
)
from tools.market.notebooklm.market import (
    format_market_derivatives,
    format_news_and_references,
    format_price_and_notes,
    format_structured_appendix,
)


_F_SCORE_7 = {
    "f_score": 7,
    **dict.fromkeys(("roa_positive", "cfo_positive", "delta_roa_positive", "accrual_quality", "no_share_dilution"), True),
    **dict.fromkeys(("delta_gross_margin_improved", "delta_asset_turnover_improved"), True),
    **dict.fromkeys(("delta_leverage_improved", "delta_liquidity_improved"), False),
}


@pytest.fixture
def sample_equity_snapshot() -> EquityCorpusSnapshot:
    return EquityCorpusSnapshot(
        ticker="NFLX",
        market="US",
        snapshot_at="2026-10-16T12:00:00Z",
        latest_analysis={
            "ticker": "NFLX",
            "market": "US",
            "company_name": "Netflix Inc.",
            "analysis_date": "2026-10-16",
            "evaluated_at": "2026-10-16T10:00:00Z",
            "quant_signals": raw_signals("NFLX", **{
                "deterministic_scorecard": {
                    "action_stance": "HOLD_WAIT",
                    "action_stance_reason": "Stage 4 consolidation",
                    "core_conviction_score": 5.5,
                    "business_conviction_score": 6.0,
                    "investment_conviction_score": 5.0,
                    "execution_readiness_score": 3.0,
                },
                "piotroski_breakdown": _F_SCORE_7,
                "roic_pct": 21.4,
                "raw_analysis_price": 72.60,
                "reverse_dcf_result": {
                    "intrinsic_value_today": 95.71,
                    "upside_12m_pct": 31.8,
                    "market_implied_growth_pct": 4.4,
                },
                "sector_kpis": {
                    "sector": "Communication Services",
                    "subscriber_net_adds": 8.05,
                },
            }),
            "portfolio_context": {
                "is_held": True,
                "units": 12.318,
                "avg_cost": 80.03,
                "current_weight_pct": 4.47,
                "unrealized_pnl_pct": -9.3,
            },
            "thesis_delta": {
                "previous_analysis_date": "2026-09-15",
                "price_change_pct": -5.2,
                "conviction_score_delta": 0.5,
                "breached_falsifiers": ["Operating margin dropped below 22%"],
            },
            "base_case_summary": "Streaming dominance with ad-tier scaling.",
            "narrative_analysis": "Valuation has de-risked following recent pullback.",
        },
        historical_analyses=[
            raw_report(
                "NFLX",
                analysis_date="2026-09-15",
                quant_signals={"deterministic_scorecard": {"action_stance": "HOLD_WAIT"}},
                base_case_summary="Previous neutral stance.",
            )
        ],
        sec_financials={
            "cik": "0001065280",
            "statements": {
                "income_statement": {"Revenues": "9825000000", "OperatingIncome": "2600000000"}
            },
        },
        sec_insider_trades={
            "sentiment": "NEUTRAL",
            "transactions": [
                {
                    "filing_date": "2026-10-01",
                    "insider_name": "Hastings Reed",
                    "title": "Executive Chairman",
                    "transaction_type": "Sale",
                    "shares": 10000,
                    "price": 75.0,
                    "value": 750000,
                }
            ],
        },
        news=[
            {
                "title": "Netflix Expands Live Sports Streaming",
                "published_at": "2026-10-15",
                "source": "Bloomberg",
                "summary": "NFLX secures additional live broadcast events.",
            }
        ],
        metadata={"counts": {"historical_analyses": 1}, "warnings": []},
    )


def test_format_all_parts(sample_equity_snapshot):
    guide = format_research_guide(sample_equity_snapshot)
    assert "NFLX Equity Research Companion Guide" in guide
    assert "Recommended Research Questions" in guide

    latest = format_latest_analysis(sample_equity_snapshot)
    assert "HOLD_WAIT" in latest
    assert "95.71" in latest
    assert "Reverse DCF" in latest
    assert "Portfolio Position Context" in latest
    assert "Thesis Evolution Delta" in latest

    history = format_historical_analyses(sample_equity_snapshot)
    assert "2026-09-15" in history

    fin = format_financials(sample_equity_snapshot)
    assert "SEC EDGAR" in fin
    assert "9825000000" in fin

    insider = format_insider_ownership(sample_equity_snapshot)
    assert "Hastings Reed" in insider

    news = format_news_and_references(sample_equity_snapshot)
    assert "Live Sports Streaming" in news

    app = format_structured_appendix(sample_equity_snapshot)
    assert "NFLX" in app


def test_bundle_builder_creates_ten_sources_and_deterministic_hash(
    sample_equity_snapshot, tmp_path: Path
):
    builder = EquityExportBundleBuilder(export_root=tmp_path)
    bundle_dir, content_hash_1, inv_1 = builder.build_bundle("exp_test_1", sample_equity_snapshot)

    assert bundle_dir.is_dir()
    sources_dir = bundle_dir / "sources"
    assert sources_dir.is_dir()

    files = list(sources_dir.glob("*.md"))
    assert len(files) == 10

    assert (bundle_dir / "corpus.json").is_file()
    assert (bundle_dir / "inventory.json").is_file()
    assert inv_1["total_sources"] == 10

    # Test determinism
    _, content_hash_2, _ = builder.build_bundle("exp_test_2", sample_equity_snapshot)
    assert content_hash_1 == content_hash_2

    # Test inventory coverage flags
    assert inv_1["has_latest_analysis"] is True
    assert "has_financials" in inv_1
    assert "has_sec_filings" in inv_1
    assert "has_insider_trades" in inv_1
    assert "has_options_data" in inv_1
    assert "has_portfolio_holding" in inv_1


def test_format_latest_analysis_none_safety_and_sector_kpis():
    """Verify None-safety for portfolio holding and proper formatting for sector_kpis list."""
    snapshot = EquityCorpusSnapshot(
        ticker="TEST",
        market="US",
        snapshot_at="2026-10-17T12:00:00Z",
        latest_analysis={
            "portfolio_context": {
                "is_held": False,
                "position_action_hint": "WAIT_DO_NOT_ENTER",
                "units": 0.0,
                "avg_cost": None,
                "current_weight_pct": None,
                "unrealized_pnl_pct": None,
            },
            "quant_signals": raw_signals(**{
                "sector_kpis": {
                    "sector_name": "Communication Services",
                    "sector_health_score": 92.5,
                    "kpis": [
                        {
                            "name": "Operating Margin",
                            "value": 29.9,
                            "unit": "percent",
                            "benchmark": ">= 15%",
                        }
                    ],
                },
            })
        },
    )

    formatted = format_latest_analysis(snapshot)
    assert "Sector Classification:** `Communication Services`" in formatted
    assert "Sector Health Score:** `92.5 / 100`" in formatted
    assert "Operating Margin:** `29.9%` (Benchmark: `>= 15%`)" in formatted
    assert "Holding Status:** `Not Held`" in formatted
    assert "Units Held:** `0.0000` @ `N/A`" in formatted


def test_format_production_quant_schema_no_na_values():
    """Verify that real production quant signals render without N/A values."""
    prod_snapshot = EquityCorpusSnapshot(
        ticker="NFLX",
        market="US",
        snapshot_at="2026-10-17T01:39:27Z",
        latest_analysis={
            "ticker": "NFLX",
            "market": "US",
            "company_name": "Netflix, Inc.",
            "analysis_date": "2026-10-16",
            "evaluated_at": "2026-10-16T15:16:00Z",
            "quant_signals": raw_signals("NFLX", **{
                "raw_analysis_price": 72.61,
                "revenue_growth_yoy_pct": 15.85,
                "net_income_growth_yoy_pct": 26.05,
                "fcf_yield_pct": 3.69,
                "fcf_margin_pct": 23.06,
                "fcf_cagr_3y": 80.14,
                "interest_coverage": 17.16,
                "net_debt_ebitda": 0.51,
                "roic_pct": 33.69,
                "ocf_to_net_income": 0.88,
                "debt_quality_score": 100.0,
                "solvency_score": 70.4,
                "peer_sector": "Communication Services",
                "deterministic_scorecard": {
                    "action_stance": "HOLD_WAIT",
                    "action_stance_reason": "Business Conviction moderate",
                    "core_conviction_score": 6.2,
                    "business_conviction_score": 5.7,
                    "investment_conviction_score": 6.2,
                    "execution_readiness_score": 4.3,
                    "fundamental_quality_score": 74.3,
                    "valuation_margin_score": 72.5,
                    "guidance_expectation_score": 35.0,
                    "macro_alignment_status": "tailwind",
                    "macro_alignment_note": "Favorable macro",
                },
                "piotroski_breakdown": _F_SCORE_7,
                "reverse_dcf_result": {
                    "intrinsic_value_today": 82.35,
                    "target_price_12m": 89.3,
                    "upside_12m_pct": 23.0,
                    "market_implied_growth_pct": 12.81,
                    "market_implied_margin_pct": 26.24,
                    "consensus_target_price": 91.95,
                    "consensus_target_low": 57.0,
                    "consensus_target_high": 135.0,
                    "analyst_count": 45,
                    "effective_wacc_pct": 8.21,
                    "terminal_growth_pct": 2.5,
                },
                "tactical_setup": {
                    "price_stage": "STAGE_4_MARKDOWN",
                    "current_price": 72.61,
                    "sma_50": 75.1,
                    "sma_200": 82.88,
                    "key_support_level": 70.5,
                    "key_resistance_level": 77.2,
                    "invalidation_stop_loss": 69.26,
                    "buy_zone_min": 69.67,
                    "buy_zone_max": 72.15,
                    "tactical_risk_reward_ratio": 1.37,
                    "pullback_entry_status": "between_zone_and_target",
                },
                "insider_conviction": {
                    "open_market_p_count_90d": 0,
                    "open_market_p_value_usd_str": "0.00",
                    "open_market_s_count_90d": 2,
                    "open_market_s_value_usd_str": "150,000.00",
                    "rule_10b5_1_s_count_90d": 1,
                    "rule_10b5_1_s_value_usd_str": "75,000.00",
                    "status": "neutral_no_signal",
                },
                "smart_money_flags": {
                    "institutional_ownership_pct": 84.28,
                    "insider_ownership_pct": 0.57,
                    "short_interest_pct": 1.99,
                    "overall_smart_money_flag": "neutral",
                },
            }),
        },
    )

    # 1. Latest Analysis
    latest = format_latest_analysis(prod_snapshot)
    assert "Action Stance:** `HOLD_WAIT`" in latest
    assert "Business Conviction:** `5.7 / 10`" in latest
    assert "Piotroski F-Score: `7/9`" in latest
    assert "ROIC: `33.69%`" in latest
    assert "Target Intrinsic Price Today:** `$82.35`" in latest
    assert "12-Month Target Price:** `$89.3`" in latest
    assert "DCF Upside / Downside (12M):** `23.0%`" in latest
    assert "Implied Revenue Growth (Next 5Y):** `12.81%`" in latest
    assert "Implied Operating Margin:** `26.24%`" in latest
    assert "WACC Applied:** `8.21%`" in latest
    assert "STAGE_4_MARKDOWN" in latest
    assert "Wall Street Consensus Target:** `$91.95`" in latest

    # 2. Financials Fallback
    fin = format_financials(prod_snapshot)
    assert "Revenue Growth (YoY)** | `15.85%`" in fin
    assert "Net Income Growth (YoY)** | `26.05%`" in fin
    assert "ROIC (Return on Invested Capital)** | `33.69%`" in fin
    assert "Piotroski F-Score Structural Forensic (`7/9`)" in fin

    # 3. Insider Fallback
    insider = format_insider_ownership(prod_snapshot)
    assert "Institutional Ownership:** `84.28%`" in insider
    assert "Open Market Purchases (Code P):** `0`" in insider
    assert "Open Market Sales (Code S):** `2`" in insider


def test_equity_guru_parity_formatting_and_pillar4_fix(tmp_path):
    """Verify full Guru Roundtable parity: Pillar 4 scale, Forward/Reverse DCF, Forensics, Thesis, Review, Insider DB, Notes."""
    snap = EquityCorpusSnapshot(
        ticker="NVDA",
        market="US",
        snapshot_at="2026-10-16T12:00:00Z",
        latest_analysis={
            "ticker": "NVDA",
            "market": "US",
            "company_name": "NVIDIA Corp",
            "analysis_date": "2026-10-16",
            "evaluated_at": "2026-10-16T10:00:00Z",
            "key_themes": ["Blackwell Ramp", "Sovereign AI"],
            "key_catalysts": ["Q3 earnings release"],
            "tail_risks": ["Export restriction tightening"],
            "quant_signals": raw_signals("NVDA", **{
                "composite_score": 81.2,
                "value_score": 58.0,
                "quality_score": 92.0,
                "growth_score": 89.0,
                "momentum_score": 78.0,
                "dividend_score": 45.0,
                "solvency_score": 95.0,
                "composite_score_waterfall": {
                    "base_weight_normalized_pct": {"quality": 50.0, "growth": 50.0},
                    "available_dimensions_count": 2,
                },
                "raw_analysis_price": 135.5,
                "beta": 1.65,
                "volatility_pct": 44.2,
                "mdd_pct": -18.5,
                "adtv_local_currency": 32_000_000_000.0,
                "amihud_illiquidity_20d": 0.0002,
                "price_percentile_5y": 92.5,
                "price_zscore_5y": 1.42,
                "peer_sector": "Semiconductors",
                "peer_count": 12,
                "pe_vs_peer_avg_pct": 14.5,
                "earnings_momentum_score": 84.0,
                "gaap_operating_margin": {"value_pct": 62.1, "period_type": "TTM", "period_end": "2026-07-31"},
                "non_gaap_operating_margin": {"value_pct": 65.4, "period_type": "TTM", "period_end": "2026-07-31"},
                "valuation_margin_source_used": "Standardized TTM GAAP Operating Margin",
                "sloan_accrual": {
                    "fiscal_period_end": "2026-07-31",
                    "prior_fiscal_period_end": "2025-07-31",
                    "assets_basis": "average_assets",
                    "sloan_accrual_ratio": -0.021,
                    "raw_sloan_accrual_ratio": -0.0214,
                    "earnings_quality_rating": "HIGH",
                    "interpretation": "Conservative cash-backed accruals",
                },
                "dupont_breakdown": {
                    "fiscal_period_end": "2026-07-31",
                    "period_type": "TTM",
                    "net_profit_margin_pct": 55.1,
                    "asset_turnover": 1.25,
                    "equity_multiplier": 1.68,
                    "roe_pct": 115.7,
                    "published_roe_reconstructed_pct": 115.5,
                    "is_published_reconciled": True,
                    "closure_error": 0.2,
                },
                "earnings_guidance_context": {
                    "latest_fiscal_period": "FY2027Q2",
                    "management_tone": "bullish",
                    "revenue_growth_guidance_pct": 78.0,
                    "operating_margin_trajectory": "stable",
                    "guidance_summary": "Sequential Blackwell shipments accelerating.",
                    "key_executive_quotes": ["Demand exceeds supply through next year."],
                    "verified_claims": [
                        {
                            "fiscal_period": "FY2027Q2",
                            "metric_name": "revenue_growth_pct",
                            "numeric_value": 78.0,
                            "unit": "%",
                            "quote_text": "We expect 78% YoY revenue growth.",
                        }
                    ],
                },
                "deterministic_scorecard": {
                    "action_stance": "ACCUMULATE_ON_DIP",
                    "stance_mode": "conditional",
                    "core_conviction_score": 8.4,
                    "execution_readiness_score": 6.8,
                    "setup_readiness_score": 74.0,
                    "fundamental_quality_score": 91.0,
                    "valuation_margin_score": 62.0,
                    "guidance_expectation_score": 88.0,
                    "analyst_expectations_score": 85.0,
                    "management_guidance_score": 92.0,
                    "coverage_pct": 98.0,
                    "verified_coverage_pct": 94.0,
                },
                "tactical_setup": {
                    "price_stage": "STAGE_2_MARKUP",
                    "sma_50": 124.0,
                    "sma_200": 105.0,
                    "atr_14": 4.2,
                    "breakout_trigger_price": 141.0,
                    "breakout_target_price": 165.0,
                    "breakout_stop_loss": 129.0,
                    "breakout_planned_rr": 2.0,
                    "breakout_volume_ratio": 1.45,
                    "breakout_entry_status": "pre_trigger",
                },
                "dcf_result": {
                    "wacc_pct": 9.4,
                    "risk_free_rate_pct": 4.1,
                    "erp_pct": 4.8,
                    "cost_of_equity_pct": 9.6,
                    "valuation_verdict": "undervalued",
                    "is_actionable": True,
                    "scenarios": {
                        "bear": {"target_price": 110.0, "upside_pct": -18.8, "margin_of_safety_pct": -10.0},
                        "base": {"target_price": 158.0, "upside_pct": 16.6, "margin_of_safety_pct": 14.2},
                        "bull": {"target_price": 195.0, "upside_pct": 43.9, "margin_of_safety_pct": 30.5},
                    },
                },
                "reverse_dcf_result": {
                    "intrinsic_value_today": 144.0,
                    "target_price_12m": 157.5,
                    "upside_12m_pct": 16.2,
                    "mos_entry_price_today": 122.4,
                    "current_margin_of_safety_pct": 5.9,
                    "is_in_buy_zone": False,
                    "required_pullback_pct": 9.7,
                    "target_price_exit_multiple_12m": 161.0,
                    "exit_multiple_used": 28.0,
                    "implied_exit_ebitda_multiple": 26.5,
                    "implied_perpetual_growth_from_exit_pct": 3.4,
                    "sum_pv_5y_fcf": 610e9,
                    "terminal_value_pv": 2.9e12,
                    "enterprise_value": 3.51e12,
                    "net_cash_debt": 28e9,
                    "equity_value": 3.538e12,
                    "base_revenue": 115e9,
                    "synthetic_credit_rating": "AAA",
                    "interest_coverage_ratio": 85.0,
                    "credit_spread_bps": 45.0,
                    "benchmark_cost_of_debt_pct": 4.55,
                    "company_archetype": "high_growth_tech",
                    "historical_financials_3y": [
                        {"fiscal_year": "FY2024A", "revenue": 60.9e9, "revenue_growth_pct": 125.9, "ebit": 33.0e9, "ebit_margin_pct": 54.2, "capex": 1.1e9, "fcf": 27.0e9, "reinvestment_lifecycle_phase": "aggressive_expansion"}
                    ],
                    "sensitivity_summary": {
                        "min_target_price": 120.0,
                        "max_target_price": 198.0,
                        "min_upside_pct": -11.4,
                        "max_upside_pct": 46.1,
                        "primary_operating_driver": "operating_leverage",
                        "macro_yield_shock_50bps_delta": -6.2,
                        "macro_yield_shock_100bps_delta": -11.8,
                    },
                },
            }),
        },
        ohlcv_summary={
            "analysis_price": 135.5,
            "analysis_price_as_of": "2026-10-16",
            "price_source": "ohlcv_close",
            "latest_ohlcv_date": "2026-10-16",
            "market_session_status": "closed",
            "price_sync_status": "fresh",
        },
        notes=[
            {"title": "AI Infra Supply Check", "folder": "Research", "note_type": "equity_analysis", "matched_by": "title_alias", "updated_at": "2026-10-15", "snippet": "CoWoS capacity expanding"}
        ],
        analysis_note_content={"relative_path": "Stocks/NVDA/2026-10-15.md", "title": "NVDA Full Memo", "updated_at": "2026-10-15", "content": "Deep CoWoS bottleneck breakdown."},
        holding_advisory={"action_code": "HOLD_CORE", "target_weight_pct": 12.0, "current_weight_pct": 10.5, "weight_drift_pct": -1.5, "is_immediate_execution": False, "live_upside_12m_pct": 16.2, "sector_quadrant": "Leading"},
        watchlist_item={"target_price": 120.0, "target_currency": "USD", "target_price_basis": "15% MoS", "applied_bucket_name": "Core Compounders", "notes": "Add below $122"},
        active_thesis={
            "thesis_id": "TH-NVDA-01",
            "status": "ACTIVE",
            "evidence_tier": "PRIMARY",
            "claim_statement": "CUDA software moat sustains >50% EBIT margins",
            "falsifiers": [{"metric": "gross_margin_pct", "operator": "<", "threshold": 68.0, "status": "WATCHING", "description": "Pricing power erosion"}],
            "linked_catalysts": [{"title": "Blackwell Ultra tape-out", "status": "ON_TRACK", "expected_date": "2027-Q1"}],
        },
        thesis_pending_exceptions=[{"severity": "MEDIUM", "metric_name": "export_capex_mix", "summary": "China revenue mix watch", "observed_value": "12%", "threshold_value": "15%", "status": "pending"}],
        position_review={
            "as_of_date": "2026-10-16",
            "decompositions": [{"horizon_label": "1Y", "start_date": "2025-10-16", "end_date": "2026-10-16", "total_return_pct": 42.0, "eps_growth_pct": 55.0, "pe_expansion_pct": -8.4, "primary_driver": "earnings_growth", "diagnosis_tier": "FUNDAMENTAL_DRIVEN", "diagnosis_summary": "Earnings outpaced price."}],
            "then_vs_now": {"period_label": "Entry vs Now", "then_date": "2025-01-10", "now_date": "2026-10-16", "then_price": 95.0, "now_price": 135.5, "what_was_true_then": "Hopper peak worries", "what_is_true_now": "Blackwell backlog visible", "thesis_reflection_question": "Are hyperscalers still expanding AI capex?"},
            "triggers": [{"case_impact": "BREAKS_BUY_CASE", "category": "fundamental_floor", "is_currently_triggered": False, "title": "Hyperscaler capex pause", "condition_text": "YoY capex guidance turns negative", "impact_description": "Trim position"}],
            "honest_gaps": ["Sovereign order timing lacks quarterly granularity"],
        },
        insider_db={
            "window_days": 180,
            "source_provenance": "SEC_FORM4_XML",
            "total_rows": 4,
            "reclassified_zero_dollar_buys": 1,
            "open_market_buy_count": 1,
            "open_market_buy_shares": 2500.0,
            "open_market_buy_usd": 310000.0,
            "open_market_sale_count": 1,
            "paired_exercise_sale_count": 2,
            "total_sale_usd": 4500000.0,
            "exercise_count": 2,
            "award_grant_count": 1,
            "tax_withhold_count": 1,
            "recent_notable": [{"transaction_date": "2026-10-01", "owner": "Director A", "officer_title": "Director", "effective_code": "P", "shares": 2500, "price_per_share": 124.0, "usd_value": 310000.0, "paired_exercise": False}],
        },
        analyst_context={
            "source_as_of": "2026-10-16",
            "next_earnings_date": "2026-11-19",
            "target_mean": 162.5,
            "target_low": 125.0,
            "target_high": 200.0,
            "num_analysts": 44,
            "earnings_history": [{"period": "2026-Q2", "eps_actual": 0.68, "eps_estimate": 0.64, "surprise_pct": 6.25}],
        },
        promise_scores={
            "scores": {
                "credibility": 91.5,
                "grade": "A",
                "confidence": "High",
                "delivery": 94.0,
                "transparency": 82.0,
                "n_promises": 10,
                "n_resolved": 8,
                "counts": {"Delivered": 7, "Partial": 1, "Missed": 0, "Quietly dropped": 0, "Pending": 2},
                "window": {"from": "FY25Q3", "to": "FY27Q2", "calls": 8},
                "bias": {"label": "Sandbagger", "message": "Guides conservatively.", "median_delta_pct": 4.2, "beat_rate": 87.5, "n": 8},
                "trend": {"verdict": "Improving", "older_half_hit_rate": 85.0, "newer_half_hit_rate": 95.0},
                "top_kept": ["P-NVDA-01"],
                "top_broken": [],
            }
        },
        youtube_mentions=[
            {"title": "NVDA Blackwell Supply Deep Dive", "channel": "SemiAnalysis", "published_at": "2026-10-15", "alignment_with_news": "corroborates", "alignment_note": "Confirms rack yields", "key_takeaways": ["GB200 ramp on schedule"]}
        ],
        news=[
            {"title": "Hyperscalers raise 2027 capex", "source": "Reuters", "published_at": "2026-10-16", "url": "https://example.com/1", "category": "AI_CAPEX", "thesis_signal": "supports", "macro_impact_score": 7, "asset_impact_score": 9, "why_it_matters": "Directly extends NVDA order visibility", "is_stale": False}
        ],
    )

    part01 = format_latest_analysis(snap)
    # Pillar 4 bug fixed: uses 0-100 setup_readiness_score (74.0), NOT execution_readiness_score (6.8)
    assert "4. **Execution & Technical Momentum (Pillar 4):** `74.0 / 100`" in part01
    assert "Execution Readiness:** `6.8 / 10`" in part01
    assert "System Composite Score:** `81.2 / 100`" in part01
    assert "Demand exceeds supply through next year." in part01
    assert "Bear Case:** Fair Value Today `$110.00`" in part01
    assert "MoS Entry Price Today (15% Buffer):** `$122.40`" in part01
    assert "| Net Cash `$28,000,000,000.00` -> Equity Value" in part01
    snap.latest_analysis["quant_signals"]["reverse_dcf_result"]["net_cash_debt"] = -28e9
    assert "| Net Debt `$28,000,000,000.00` -> Equity Value" in format_latest_analysis(snap)
    assert "TH-NVDA-01" in part01
    assert "Are hyperscalers still expanding AI capex?" in part01
    assert "HOLD_CORE" in part01

    part03 = format_financials(snap)
    assert "Sloan Accrual Quality Audit" in part03
    assert "DuPont 3-Factor ROE Decomposition" in part03
    assert "FY2024A" in part03

    part04 = format_insider_ownership(snap)
    assert "Audited 180-Day Insider Intelligence (SQLite Ledger)" in part04
    assert "SEC_FORM4_XML" in part04
    assert "Data Hygiene Adjustment" in part04

    part05 = format_earnings_calls(snap)
    assert "91.5 / 100" in part05
    assert "Improving" in part05
    assert "P-NVDA-01" in part05

    part06 = format_news_and_references(snap)
    assert "Directly extends NVDA order visibility" in part06
    assert "SemiAnalysis" in part06
    assert "GB200 ramp on schedule" in part06

    part07 = format_market_derivatives(snap)
    assert "Wall Street Earnings Track Record & Revisions Context" in part07
    assert "2026-11-19" in part07
    assert "6.25%" in part07

    part08 = format_price_and_notes(snap)
    # Both OHLCV telemetry AND quant technicals render (no longer mutually exclusive elif)
    assert "Latest OHLCV Date:** `2026-10-16`" in part08
    assert "50-Day Moving Average (SMA 50):** `$124.0`" in part08
    assert "Matched by: `title_alias`" in part08
    assert "Deep CoWoS bottleneck breakdown." in part08

    # Hash changes when parity fields change
    builder = EquityExportBundleBuilder(export_root=tmp_path)
    _, h1, inv = builder.build_bundle("exp_nvda_1", snap)
    assert inv["has_active_thesis"] is True
    assert inv["has_position_review"] is True
    assert inv["has_promise_scores"] is True

    snap.active_thesis = None
    _, h2, _ = builder.build_bundle("exp_nvda_2", snap)
    assert h1 != h2


def test_equity_corpus_adapter_captures_providers_and_all_retained_notes(tmp_path):
    """Verify EquityCorpusAdapter invokes all retained notes, read_note, youtube_mentions, optional providers, and fails open."""
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter

    calls = {}

    class StubVaultAdapter:
        def __init__(self, vault_path: Path):
            self.vault_path = vault_path

        def get_detail(self, ticker: str):
            return {
                "ticker": ticker,
                "quant_signals": raw_signals(**{
                    "reverse_dcf_result": {
                        "mos_entry_price_today": 90.0,
                        "intrinsic_value_today": 105.0,
                        "target_price_12m": 115.0,
                    }
                }),
            }

        def _sidecar_files(self, ticker: str):
            return []

        def get_news(self, ticker: str):
            return {
                "items": [
                    {"headline": "Same Story", "url": "https://ex.com/a", "why_it_matters": "Matters"},
                    {"headline": "Same Story", "url": "https://ex.com/a", "why_it_matters": "Duplicate"},
                ],
                "youtube_mentions": [{"title": "Chip Talk", "channel": "TechTV"}],
            }

        def list_notes(self, ticker: str, days: int = 3):
            calls["list_notes_days"] = days
            return {
                "items": [
                    {"title": "NVDA Memo", "note_type": "equity_analysis", "relative_path": "Stocks/NVDA/memo.md"}
                ]
            }

        def read_note(self, relative_path: str):
            calls["read_note_path"] = relative_path
            return {"content": "# NVDA Memo Body"}

    def _boom(_ticker: str):
        raise RuntimeError("db temporarily locked")

    adapter = EquityCorpusAdapter(
        vault_path=tmp_path,
        query_adapter=StubVaultAdapter(tmp_path),  # type: ignore[arg-type]
        portfolio_provider=lambda t: {"is_held": True, "units": 10.0},
        holding_advisory_provider=lambda t: {"symbol": t, "action_code": "HOLD_CORE"},
        watchlist_provider=lambda t: {"symbol": t, "target_price": 95.0},
        active_thesis_provider=lambda t: {"thesis_id": "TH-1", "claim_statement": "Thesis"},
        thesis_exceptions_provider=_boom,
        position_review_provider=lambda t: {"as_of_date": "2026-10-16"},
        promise_scores_provider=lambda t: {"scores": {"credibility": 88.0}},
        analyst_context_provider=lambda t: {"target_mean": 130.0, "target_low": 100.0, "target_high": 150.0, "num_analysts": 20},
        insider_db_provider=lambda t: {"open_market_buy_count": 1, "recent_notable": []},
    )

    snap = adapter.capture_snapshot("NVDA", market="US")
    assert calls["list_notes_days"] == 0
    assert calls["read_note_path"] == "Stocks/NVDA/memo.md"
    assert len(snap.news) == 1
    assert len(snap.youtube_mentions) == 1
    assert snap.analysis_note_content and snap.analysis_note_content["content"] == "# NVDA Memo Body"
    assert snap.valuation_targets and snap.valuation_targets["mos_entry_price_today"] == 90.0
    assert snap.consensus and snap.consensus["target_mean"] == 130.0
    assert snap.active_thesis and snap.active_thesis["thesis_id"] == "TH-1"
    assert snap.holding_advisory and snap.holding_advisory["action_code"] == "HOLD_CORE"
    assert snap.watchlist_item and snap.watchlist_item["target_price"] == 95.0
    assert snap.position_review == {"as_of_date": "2026-10-16"}
    assert snap.promise_scores == {"scores": {"credibility": 88.0}}
    assert snap.thesis_pending_exceptions == []
    assert snap.metadata["has_insider_trades"] is True
    assert any("thesis pending exceptions" in w for w in snap.metadata["warnings"])


def test_equity_th_market_currency_prefix_parity():
    """Verify Thai equity (market='TH') uses ฿ across price, DCF, tactical, consensus, and ADTV fields."""
    snap = EquityCorpusSnapshot(
        ticker="CPALL.BK",
        market="TH",
        snapshot_at="2026-10-16T12:00:00Z",
        latest_analysis={
            "ticker": "CPALL.BK",
            "market": "TH",
            "company_name": "CP ALL PCL",
            "analysis_date": "2026-10-16",
            "quant_signals": raw_signals("CPALL.BK", "TH", **{
                "raw_analysis_price": 62.5,
                "adtv_local_currency": 1_250_000_000.0,
                "tactical_setup": {
                    "key_support_level": 58.0,
                    "sma_50": 60.25,
                    "sma_200": 57.5,
                    "atr_14": 1.4,
                },
                "reverse_dcf_result": {
                    "intrinsic_value_today": 74.0,
                    "target_price_12m": 80.0,
                },
            }),
        },
        ohlcv_summary={"analysis_price": 62.5, "analysis_price_as_of": "2026-10-16"},
        consensus={"target_mean": 78.0, "target_low": 70.0, "target_high": 85.0, "num_analysts": 18},
        analyst_context={"target_mean": 78.0, "target_low": 70.0, "target_high": 85.0, "num_analysts": 18},
    )

    part01 = format_latest_analysis(snap)
    assert "Target Intrinsic Price Today:** `฿74.0`" in part01
    assert "Key Levels: Support `฿58.0`" in part01

    part07 = format_market_derivatives(snap)
    assert "Mean Target Price:** `฿78.0`" in part07
    assert "Consensus Mean / Low / High:** `฿78.0`" in part07

    part08 = format_price_and_notes(snap)
    assert "Analysis Close Price:** `฿62.5`" in part08
    assert "50-Day Moving Average (SMA 50):** `฿60.25`" in part08
    assert "Average Daily Trading Volume (ADTV):** `฿1,250,000,000.00`" in part08


def test_build_equity_notebooklm_export_service_wires_shared_providers(equity_tmp_vault, monkeypatch):
    """Verify composition root build_equity_notebooklm_export_service wires shared Roundtable providers."""
    import api.dependencies as deps

    monkeypatch.setattr(deps, "_read_holding_advisory_for_ticker", lambda t: {"symbol": t, "action_code": "HOLD_CORE"})
    monkeypatch.setattr(deps, "_read_watchlist_item_for_ticker", lambda t: {"symbol": t, "target_price": 120.0})
    monkeypatch.setattr(deps, "_read_active_thesis_snapshot", lambda t: {"thesis_id": f"TH-{t}", "claim_statement": "Moat intact"})
    monkeypatch.setattr(deps, "_read_thesis_pending_exceptions", lambda t: [{"summary": "Margin watch"}])
    monkeypatch.setattr(deps, "_read_equity_position_review", lambda t: {"as_of_date": "2026-10-16"})
    monkeypatch.setattr(deps, "_read_promise_scores_snapshot", lambda t: {"scores": {"credibility": 90.0}})
    monkeypatch.setattr(deps, "_read_analyst_context_snapshot", lambda t: {"target_mean": 160.0})
    monkeypatch.setattr(deps, "_read_insider_db_summary_snapshot", lambda t: {"open_market_buy_count": 2})

    svc = deps.build_equity_notebooklm_export_service()
    snap = svc._corpus_reader.capture_snapshot("WIRENVDA", market="US")
    assert snap.holding_advisory == {"symbol": "WIRENVDA", "action_code": "HOLD_CORE"}
    assert snap.watchlist_item == {"symbol": "WIRENVDA", "target_price": 120.0}
    assert snap.active_thesis == {"thesis_id": "TH-WIRENVDA", "claim_statement": "Moat intact"}
    assert snap.thesis_pending_exceptions == [{"summary": "Margin watch"}]
    assert snap.position_review == {"as_of_date": "2026-10-16"}
    assert snap.promise_scores == {"scores": {"credibility": 90.0}}
    assert snap.analyst_context == {"target_mean": 160.0}
    assert snap.insider_db == {"open_market_buy_count": 2}


def test_equity_canonical_paths_thesis_exceptions_position_review_financials_and_promise_ledger(
    tmp_path: Path, monkeypatch
):
    """Verify partitioned Vault V2 Earnings scan and canonical Roundtable-equivalent schema rendering."""
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter
    import tools.market.adapters.transcript_vault_adapter as tv_adapter

    # 1. Partitioned V2 Earnings discovery (excluding Revisions)
    ec_v2 = tmp_path / "30_Knowledge_Base" / "Stocks" / "NVDA" / "Earnings" / "2026" / "10"
    ec_v2.mkdir(parents=True)
    (ec_v2 / "NVDA_FY27Q2.md").write_text(
        "---\n"
        "period: FY2027Q2\n"
        "date: 2026-10-01\n"
        "guidance:\n"
        "  management_tone: confident\n"
        "  revenue_growth_guidance_pct: 58.0\n"
        "  operating_margin_trajectory: expanding\n"
        "  revenue_guidance_range_usd: [38000000000, 40000000000]\n"
        "  non_gaap_eps_range: [0.85, 0.92]\n"
        "  key_executive_quotes:\n"
        "    - 'Blackwell demand far exceeds supply'\n"
        "---\n"
        "# Earnings Call FY27Q2\n\n## AI Highlights\n- Strong data center momentum.\n",
        encoding="utf-8",
    )
    (ec_v2 / "Revisions").mkdir()
    (ec_v2 / "Revisions" / "old.md").write_text("stale revision", encoding="utf-8")

    ec_legacy_earnings = tmp_path / "30_Knowledge_Base" / "Stocks" / "NVDA" / "Earnings" / "2026" / "07"
    ec_legacy_earnings.mkdir(parents=True)
    (ec_legacy_earnings / "NVDA_FY27Q1.md").write_text("# Q1 Call\nRetained V2 Q1 note", encoding="utf-8")

    ec_stock_calls = tmp_path / "30_Knowledge_Base" / "Stocks" / "NVDA" / "Earnings" / "2026" / "04"
    ec_stock_calls.mkdir(parents=True)
    (ec_stock_calls / "NVDA_FY26Q4.md").write_text("# Q4 Call\nRetained V2 Q4 note", encoding="utf-8")

    class MinimalVaultAdapter:
        def __init__(self, vault_path: Path):
            self.vault_path = vault_path

        def get_detail(self, ticker: str):
            return None

        def _sidecar_files(self, ticker: str):
            return []

        def get_news(self, ticker: str):
            return {"items": [], "youtube_mentions": []}

        def list_notes(self, ticker: str, days: int = 180):
            return {"items": []}

    adapter = EquityCorpusAdapter(vault_path=tmp_path, query_adapter=MinimalVaultAdapter(tmp_path))  # type: ignore[arg-type]
    captured = adapter.capture_snapshot("NVDA", market="US")
    titles = {c["title"] for c in captured.earnings_calls}
    assert titles == {"NVDA_FY27Q2", "NVDA_FY27Q1", "NVDA_FY26Q4"}
    assert all("Revisions" not in str(c.get("relative_path", "")) for c in captured.earnings_calls)

    # Order captured calls so frontmatter-bearing note is first regardless of identical mtime
    ordered_calls = sorted(
        captured.earnings_calls,
        key=lambda c: 0 if c["title"] == "NVDA_FY27Q2" else 1,
    )

    # 2. Canonical schema rendering across Parts 01, 03, 05, 06, 07
    monkeypatch.setattr(
        tv_adapter,
        "load_promise_ledger",
        lambda sym: {
            "promises": [
                {
                    "id": "P-NVDA-01",
                    "made_in": "FY26Q4",
                    "due": "FY27Q2",
                    "status": "Delivered",
                    "metric_th": "Data Center Margin > 70%",
                    "delta_pct": 1.8,
                    "quote": "Gross margin stayed above 73%.",
                    "retired": False,
                }
            ]
        },
    )

    snap = EquityCorpusSnapshot(
        ticker="NVDA",
        market="US",
        snapshot_at="2026-10-16T00:00:00Z",
        earnings_calls=ordered_calls,
        latest_analysis={
            "ticker": "NVDA",
            "market": "US",
            "analysis_date": "2026-09-01",
            "evaluated_at": "2026-09-01T10:00:00Z",
            "quant_signals": raw_signals("NVDA", **{
                "pe_ratio": 42.5,
                "metric_basis": {"ebit_margin": "GAAP TTM"},
                "provider_ebit_margin": {"value_pct": 58.2, "period_type": "TTM", "period_end": "2026-07-31"},
                "thesis_falsifiers": [
                    {
                        "falsifier_id": "F-1",
                        "metric_name": "datacenter_growth",
                        "condition": "<",
                        "threshold_value": 20,
                        "source_ref": "10-Q",
                        "narrative_explanation": "Hyperscaler pause risk",
                    }
                ],
                "reverse_dcf_result": {
                    "intrinsic_value_today": 140.0,
                    "target_price_12m": 155.0,
                    "target_price_exit_multiple_12m": 162.0,
                    "intrinsic_value_exit_multiple": 148.0,
                    "fixed_parameters": {"tax_rate_pct": 15.0, "cost_of_debt_pct": 4.47},
                    "synthetic_credit_rating": "AAA",
                    "benchmark_cost_of_debt_pct": 4.47,
                    "alternative_valuation_model": "justified_pbv",
                    "alternative_intrinsic_value": 132.0,
                    "alternative_target_price_12m": 145.0,
                    "bank_value_basis": {
                        "country": "สมมติ", "country_risk_premium_pct": 3.0, "risk_free_rate_pct": 4.0, "equity_risk_premium_pct": 5.0,
                        "beta": 1.2, "cost_of_equity_pct": 13.0, "value_low": 118.0, "value_high": 149.0,
                    },
                    "historical_financials_3y": [
                        {
                            "fiscal_year": "FY2025A",
                            "revenue": 130.5e9,
                            "revenue_growth_pct": 114.2,
                            "gross_margin_pct": 75.0,
                            "ebit": 81.4e9,
                            "ebit_margin_pct": 62.4,
                            "rd_pct_of_rev": 9.9,
                            "sga_pct_of_rev": 2.7,
                            "capex": 3.2e9,
                            "capex_to_depreciation_ratio": 1.65,
                            "fcf": 60.8e9,
                            "reinvestment_lifecycle_phase": "sustainable_maintenance",
                        }
                    ],
                },
            }),
        },
        active_thesis={
            "claim_id": "TH-NVDA-001",
            "version": 2,
            "status": "ACTIVE",
            "evidence_tier": "DOCUMENTED",
            "claim_statement": "Rack-scale CUDA software + NVLink lock-in sustains pricing power.",
            "falsifiers": [
                {
                    "falsifier_id": "FAL-GM",
                    "metric_name": "gross_margin",
                    "operator": "<",
                    "threshold_value": "68.0",
                    "unit": "PERCENT",
                    "period_basis": "QUARTERLY",
                    "invalidation_impact": "BREAKS_BUY_CASE",
                    "narrative_explanation": "Margin erosion signals commoditization",
                }
            ],
            "linked_catalysts": [
                {
                    "catalyst_id": "CAT-RUBIN",
                    "event_name": "Rubin architecture tape-out",
                    "expected_date_str": "2027-03-15",
                    "status": "PENDING",
                }
            ],
        },
        thesis_pending_exceptions=[
            {
                "exception_id": "EX-1",
                "claim_id": "TH-NVDA-001",
                "exception_type": "FALSIFIER_BREACHED",
                "metric_name": "gross_margin",
                "expected_value": ">= 68%",
                "observed_value": "66.5%",
                "detected_at_utc": "2026-10-14T12:00:00Z",
                "human_action": "REVIEW_REQUIRED",
                "status": "PENDING",
            },
            {
                "exception_id": "EX-0",
                "claim_id": "TH-NVDA-001",
                "exception_type": "FALSIFIER_BREACHED",
                "metric_name": "gross_margin",
                "expected_value": ">= 68%",
                "observed_value": "67.1%",
                "detected_at_utc": "2026-10-10T12:00:00Z",
                "human_action": "REVIEW_REQUIRED",
                "status": "PENDING",
            },
        ],
        position_review={
            "as_of_date": "2026-10-16",
            "decompositions": [
                {
                    "horizon_label": "1Y",
                    "start_date": "2025-10-16",
                    "end_date": "2026-10-16",
                    "total_return_pct": 38.0,
                    "eps_growth_pct": 45.0,
                    "multiple_expansion_pct": -4.8,
                    "primary_driver": "earnings_growth",
                    "diagnosis_tier": "FUNDAMENTAL_DRIVEN",
                    "diagnosis_summary": "Multiple compressed slightly despite EPS surge.",
                }
            ],
            "then_vs_now": {
                "period_label": "Around Entry",
                "then_date": "2025-01-10",
                "now_date": "2026-10-16",
                "then_price": 95.0,
                "now_price": 135.5,
                "then_pe": 35.0,
                "now_pe": 42.5,
                "then_growth_pct": 90.0,
                "now_growth_pct": 55.0,
                "regime_shift_summary": "Transition from supply shock to normalized compounding",
                "what_was_true_then": "Hopper peak anxiety",
                "what_is_true_now": "Blackwell visibility through FY27",
                "thesis_reflection_question": "Does inference scale offset slower training growth?",
            },
            "triggers": [
                {
                    "case_impact": "BREAKS_BUY_CASE",
                    "category": "fundamental_floor",
                    "is_currently_triggered": True,
                    "action_note": "Review sizing if gross margin stays under 68% for 2 quarters",
                }
            ],
        },
        promise_scores={
            "credibility": 89.0,
            "grade": "A",
            "confidence": "High",
            "n_resolved": 6,
            "n_promises": 8,
            "bias": {"label": "Sandbagger", "message": "Underpromises modestly.", "median_delta_pct": 3.5, "beat_rate": 83.3, "n": 6},
        },
        analyst_context={
            "source_as_of": "2026-10-15",
            "next_earnings_date": "2026-11-20",
            "target_mean": 170.0,
            "target_low": 140.0,
            "target_high": 210.0,
            "num_analysts": 45,
            "earnings_history": [
                {"date_str": "2026-08-28", "eps_actual": 0.68, "eps_estimate": 0.64, "surprise_pct": 6.25},
                {"date_str": "2026-05-22", "eps_actual": 0.61, "eps_estimate": 0.56, "surprise_pct": 8.93},
            ],
        },
        news=[{"thai_headline": "รายได้ศูนย์ข้อมูลโตแรง", "source": "Reuters", "published_at": "2026-10-16"}],
        youtube_mentions=[{"thai_title": "วิเคราะห์งบ NVDA", "channel": "ChipInsight", "mentioned_tickers": ["NVDA", "TSM"], "key_takeaways": ["CoWoS supply eases"]}],
    )

    part01 = format_latest_analysis(snap)
    assert "Stale Sidecar Warning:** Analysis is `45` days old (> 14 days)" in part01
    assert "P/E: `42.5x`" in part01
    assert "Accounting / Metric Basis:** `ebit_margin=GAAP TTM`" in part01
    assert "Vault Earnings Call Guidance (FY2027Q2, date=2026-10-01)" in part01
    assert "Blackwell demand far exceeds supply" in part01
    assert "Intrinsic Exit Multiple: `$148.00`" in part01
    assert "ช่วงมูลค่าเมื่อต้นทุนเงินทุนต่างไป ±1 จุด: $118.00 – $149.00" in part01
    assert "+ ความเสี่ยงประเทศ (สมมติ) 3.00%" in part01
    assert "Pre-Tax Cost of Debt: `4.47%` | Tax Rate: `15.0%`" in part01
    assert "Intrinsic `$132.00`" in part01
    assert "datacenter_growth:** `< 20.0`" in part01
    assert "`FAL-GM` | `gross_margin` < `68.0 PERCENT`" in part01
    assert "BREAKS_BUY_CASE" in part01
    assert "Margin erosion signals commoditization" in part01
    assert "`CAT-RUBIN` | Rubin architecture tape-out (Expected: `2027-03-15`)" in part01
    assert "1 unique / 2 raw" in part01
    assert "Observed: `66.5%` vs Expected/Threshold: `>= 68%` | Claim: `TH-NVDA-001` | Detected: `2026-10-14 x2`" in part01
    assert "Action: `REVIEW_REQUIRED`" in part01
    assert "Multiple / P/E Expansion:** `-4.8%`" in part01
    assert "P/E `35.0` -> `42.5` | Growth `90.0%` -> `55.0%`" in part01
    assert "Transition from supply shock to normalized compounding" in part01
    assert "Review sizing if gross margin stays under 68% for 2 quarters" in part01

    part03 = format_financials(snap)
    assert "Provider EBIT Margin:** `58.2%`" in part03
    assert "Pre-Tax Cost of Debt: `4.47%` | Tax Rate: `15.0%`" in part03
    assert "| FY2025A |" not in part03 or "| `FY2025A` |" in part03
    assert "`75.00%`" in part03
    assert "`9.90%`" in part03
    assert "`2.70%`" in part03
    assert "`1.65x`" in part03

    part05 = format_earnings_calls(snap)
    assert "P-NVDA-01" in part05
    assert "Data Center Margin > 70%" in part05
    assert "Path:** `30_Knowledge_Base/Stocks/NVDA/Earnings/2026/10/NVDA_FY27Q2.md`" in part05

    part06 = format_news_and_references(snap)
    assert "รายได้ศูนย์ข้อมูลโตแรง" in part06
    assert "วิเคราะห์งบ NVDA (ChipInsight)" in part06
    assert "Tickers:** `NVDA, TSM`" in part06

    part07 = format_market_derivatives(snap)
    assert "EPS Beat Track Record:** `2/2` quarters beat (`100%`)" in part07
    assert "`2026-08-28`" in part07



def test_equity_corpus_adapter_live_portfolio_cik_expired_cache_sqlite_v6_and_parity(
    tmp_path: Path, monkeypatch
):
    """Verify EquityCorpusAdapter fixes: live portfolio precedence, deduped history, SQLite v6, CIK/expired cache, calculated MP/PCR, and Roundtable parity."""
    import json
    from datetime import datetime, timezone
    from unittest.mock import Mock
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter
    from tools.market.financials.adapters.sqlite_cache_adapter import SQLiteCacheAdapter

    # Keep the historical option-expiry fixture independent of the wall clock.
    snapshot_clock = Mock(wraps=datetime)
    snapshot_clock.now.return_value = datetime(2026, 11, 15, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(
        'tools.market.adapters.equity_corpus_adapter.datetime', snapshot_clock
    )
    from tools.market.financials.domain.models import (
        FINANCIALS_SCHEMA_VERSION,
        FinancialCellDTO,
        FinancialPeriodDTO,
        FinancialRatioPointDTO,
        FinancialStatementCategoryDTO,
        FinancialStatementsDTO,
        LineItemMetaDTO,
    )
    from tools.market.financials.ports.cache_port import CacheEntry
    from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache
    from tools.market.terminal_v2.domain.models import (
        AnalystRatingConsensus,
        EarningsDateItem,
        EarningsSurpriseItem,
        InsiderTransaction,
        NasdaqEarningsConsensusSnapshot,
        OptionContract,
        OptionsChainSnapshot,
        SecCompanyFactsSnapshot,
        SecInsiderTradeSnapshot,
    )

    # 1. Vault with duplicate + ordered historical sidecars & stale sidecar portfolio_context
    vault = tmp_path / "vault"
    analysis_dir = vault / "30_Knowledge_Base" / "Stocks" / "NVDA" / "Analysis"
    analysis_dir.mkdir(parents=True)
    older_payload = {
        "ticker": "NVDA",
        "market": "US",
        "analysis_date": "2026-10-01",
        "quant_signals": raw_signals(**{
            "ticker": "NVDA",
            "market": "US",
            "evaluated_at": "2026-10-01T10:00:00Z",
            "raw_analysis_price": 120.0,
        }),
        "sentiment_context": {
            "evaluated_at": "2026-10-01T10:00:00Z",
            "market_sentiment": "bullish",
            "sources_summary": "Older Oct 1 consensus summary",
        },
        "narrative_analysis": "Older Oct 1 analysis narrative.",
        "base_case_summary": "Older base case.",
    }
    newer_payload = {
        "ticker": "NVDA",
        "market": "US",
        "analysis_date": "2026-10-16",
        "evaluated_at": "2026-10-16T15:00:00Z",
        "portfolio_context": {"is_held": False, "units": 0.0},
        "quant_signals": raw_signals(**{
            "ticker": "NVDA",
            "market": "US",
            "evaluated_at": "2026-10-16T15:00:00Z",
            "raw_analysis_price": 135.0,
            "reverse_dcf_result": {"effective_wacc_pct": 9.8},
        }),
        "sentiment_context": {
            "evaluated_at": "2026-10-16T15:00:00Z",
            "market_sentiment": "bullish",
            "sources_summary": "Newer Oct 16 consensus summary",
        },
        "narrative_analysis": "Newer Oct 16 analysis narrative.",
        "base_case_summary": "Newer base case.",
    }
    (analysis_dir / "NVDA Equity Analysis 2026-10-01.json").write_text(json.dumps(older_payload), encoding="utf-8")
    (analysis_dir / "NVDA Equity Analysis 2026-10-16.json").write_text(json.dumps(newer_payload), encoding="utf-8")
    (analysis_dir / "NVDA Equity Analysis 2026-10-16_deadbe.json").write_text(json.dumps(newer_payload), encoding="utf-8")

    # 2. Offline SQLite FinancialStatementsDTO v6 cache via WEBUI_STATE_DB_PATH
    state_db = tmp_path / "webui_state.db"
    monkeypatch.setenv("WEBUI_STATE_DB_PATH", str(state_db))
    dto = FinancialStatementsDTO(
        schema_version=FINANCIALS_SCHEMA_VERSION,
        ticker="NVDA",
        market="US",
        currency="USD",
        provider="edgartools",
        provider_symbol="NVDA",
        data_status="ok",
        coverage_status="complete",
        core_coverage_pct=100.0,
        expanded_coverage_pct=95.0,
        annual=[
            FinancialStatementCategoryDTO(
                statement_type="income",
                period_kind="duration",
                line_items=[LineItemMetaDTO(canonical_key="revenue", display_label="Revenue")],
                periods=[
                    FinancialPeriodDTO(
                        period_key="FY2025",
                        fiscal_year=2025,
                        period_end_date="2025-01-26",
                        period_kind="duration",
                        form_type="10-K",
                        items={"revenue": FinancialCellDTO(value=130_500_000_000.0, yoy_growth_pct=114.2)},
                    )
                ],
            )
        ],
        ratios_annual=[
            FinancialRatioPointDTO(
                period_key="FY2025",
                period_end_date="2025-01-26",
                gross_margin_pct=75.0,
                operating_margin_pct=62.4,
                net_margin_pct=55.8,
                fcf_margin_pct=46.5,
                debt_to_equity=0.15,
                current_ratio=4.1,
            )
        ],
    )
    SQLiteCacheAdapter(db_path=str(state_db)).save(
        "US", "NVDA", CacheEntry(statements=dto, provider="edgartools", synced_at=1763164800.0)
    )

    # 3. Expired TTL entries in ThreadSafeTTLCache using real CIK key for NVDA (0001045810)
    cache = ThreadSafeTTLCache(default_ttl_seconds=60.0)
    cache.set(
        "sec:facts:0001045810",
        SecCompanyFactsSnapshot(
            symbol="NVDA",
            cik="0001045810",
            entity_name="NVIDIA CORP",
            facts=(),
            revenue_usd=130_500_000_000.0,
            operating_cash_flow_usd=64_100_000_000.0,
            capex_usd=3_200_000_000.0,
            free_cash_flow_usd=60_900_000_000.0,
            free_cash_flow_margin=46.67,
            long_term_debt_usd=8_500_000_000.0,
            debt_to_ocf_ratio=0.13,
            shares_outstanding=24_500_000_000.0,
            source="SEC EDGAR",
            as_of_date="2026-09-30",
            fetched_at=1763164800.0,
        ),
        ttl_seconds=-1.0,
    )
    cache.set(
        "sec:insider_trades:0001045810:20",
        SecInsiderTradeSnapshot(
            symbol="NVDA",
            cik="0001045810",
            transactions=(
                InsiderTransaction(
                    transaction_date="2026-10-10",
                    reporting_owner="Huang Jen Hsun",
                    officer_title="President and CEO",
                    is_officer=True,
                    is_director=True,
                    is_ten_percent_owner=False,
                    transaction_code="S",
                    shares=10000.0,
                    price_per_share=None,
                    notional_usd=None,
                    direct_or_indirect="D",
                    accession_number="0001045810-26-000101",
                    is_amendment=False,
                ),
            ),
            net_buy_ratio_90d=0.0,
            p_notional_sum_90d=0.0,
            s_notional_sum_90d=1_350_000.0,
            eligible_transaction_count=1,
            source="SEC EDGAR Form 4",
            as_of_date="2026-10-10",
            fetched_at=1763164800.0,
        ),
        ttl_seconds=-1.0,
    )
    cache.set(
        "news:discovery:NVDA:25",
        {"items": [{"title": "NVDA Blackwell Production Update", "url": "https://example.com/nvda"}]},
        ttl_seconds=-1.0,
    )
    cache.set(
        "yahoo:options:NVDA",
        OptionsChainSnapshot(
            underlying="NVDA",
            underlying_price=135.0,
            iv30_decimal=0.44,
            delay_minutes=15,
            contracts=(
                OptionContract(occ_symbol="C130", underlying="NVDA", expiry="2026-11-20", strike=130.0, side="call", open_interest=1500, volume=300),
                OptionContract(occ_symbol="P130", underlying="NVDA", expiry="2026-11-20", strike=130.0, side="put", open_interest=800, volume=150),
                OptionContract(occ_symbol="C140", underlying="NVDA", expiry="2026-11-20", strike=140.0, side="call", open_interest=900, volume=200),
                OptionContract(occ_symbol="P140", underlying="NVDA", expiry="2026-11-20", strike=140.0, side="put", open_interest=2200, volume=500),
                OptionContract(occ_symbol="C150", underlying="NVDA", expiry="2026-12-18", strike=150.0, side="call", open_interest=400, volume=50),
            ),
            fetched_at=1763164800.0,
        ),
        ttl_seconds=-1.0,
    )
    cache.set(
        "yahoo:consensus:NVDA",
        NasdaqEarningsConsensusSnapshot(
            symbol="NVDA",
            coverage_status="full",
            has_earnings_surprise=True,
            has_analyst_ratings=True,
            upcoming_earnings=EarningsDateItem(
                earnings_date="2026-11-19",
                date_status="confirmed",
                report_time="after-hours",
                consensus_eps=0.81,
                estimate_count=38,
            ),
            surprise_history=(
                EarningsSurpriseItem(
                    fiscal_quarter_end="2026-07-31",
                    date_reported="2026-08-27",
                    eps=0.68,
                    consensus_eps=0.64,
                    surprise_pct=6.25,
                ),
            ),
            ratings=AnalystRatingConsensus(
                symbol="NVDA",
                consensus="Strong Buy",
                analyst_count=42,
                broker_names=("Morgan Stanley", "Goldman Sachs"),
            ),
        ),
        ttl_seconds=-1.0,
    )
    monkeypatch.setattr("tools.market.terminal_v2.bootstrap.get_shared_market_cache", lambda: cache)

    adapter = EquityCorpusAdapter(
        vault_path=vault,
        portfolio_provider=lambda s: {"is_held": True, "units": 12.5, "avg_cost": 110.0, "current_weight_pct": 8.4},
        portfolio_overview_provider=lambda: {"total_value_thb": 2_500_000.0, "cash_pct": 18.5},
        essence_provider=lambda: {"investor_essence": {"statement": "Compound quality at reasonable MoS"}},
        macro_context_provider=lambda: {"as_of_date": "2026-11-15", "macro_regime": "Soft Landing", "us_10y": 4.28},
        digest_provider=lambda: {"date": "2026-11-15", "headline": "Tech leadership broadens"},
    )
    snap = adapter.capture_snapshot("NVDA", "US")

    # Deduplicated & ordered newest-first
    assert len(snap.historical_analyses) == 2
    assert snap.historical_analyses[0]["analysis_date"] == "2026-10-16"
    # Live portfolio overrides stale sidecar
    assert snap.portfolio_holding["is_held"] is True
    assert snap.portfolio_holding["units"] == 12.5
    # SQLite v6 offline financials
    assert snap.financials is not None
    assert snap.financials["schema_version"] == FINANCIALS_SCHEMA_VERSION
    assert snap.financials["annual"][0]["periods"][0]["items"]["revenue"]["value"] == 130_500_000_000.0
    # Expired SEC CIK + Insider + Prefix News
    assert snap.sec_financials is not None and snap.sec_financials["cik"] == "0001045810"
    assert snap.sec_insider_trades is not None and len(snap.sec_insider_trades["transactions"]) == 1
    assert any("Blackwell Production" in str(n.get("title")) for n in snap.news)
    # Calculated Max Pain & Put/Call Ratios for nearest expiry 2026-11-20
    assert snap.max_pain is not None and snap.max_pain["expiry"] == "2026-11-20"
    assert snap.put_call_ratios is not None and snap.put_call_ratios["expiry"] == "2026-11-20"
    assert snap.consensus is not None and snap.consensus["upcoming_earnings"]["earnings_date"] == "2026-11-19"
    # Roundtable parity context captured
    assert snap.portfolio_overview["total_value_thb"] == 2_500_000.0
    assert snap.investor_essence_context["investor_essence"]["statement"] == "Compound quality at reasonable MoS"
    assert snap.macro_context["macro_regime"] == "Soft Landing"
    assert snap.daily_digest["headline"] == "Tech leadership broadens"
    md07 = format_market_derivatives(snap)
    assert "### Upcoming Earnings Consensus Schedule" in md07
    assert "2026-11-19" in md07


def test_format_financials_v6_and_sec_non_exclusive_plus_hist3y_fallback():
    """Part 03 renders BOTH SEC EDGAR and Financials v6 plus quant.historical_financials_3y fallback."""
    snap = EquityCorpusSnapshot(
        ticker="FTNT",
        market="US",
        snapshot_at="2026-11-15T12:00:00Z",
        sec_financials={"cik": "0001262039", "entity_name": "Fortinet Inc", "as_of_date": "2026-09-30", "revenue_usd": 5_800_000_000.0},
        financials={
            "schema_version": 6,
            "ticker": "FTNT",
            "currency": "USD",
            "provider": "edgartools",
            "data_status": "ok",
            "coverage_status": "complete",
            "annual": [
                {
                    "statement_type": "income_statement",
                    "period_kind": "annual",
                    "line_items": [{"key": "revenue", "label": "Revenue"}],
                    "periods": [
                        {
                            "period_key": "FY2025",
                            "period_end_date": "2025-12-31",
                            "items": {"revenue": {"value": 6_100_000_000.0, "yoy_growth_pct": 14.5}},
                        }
                    ],
                }
            ],
            "ratios_annual": [
                {"period_key": "FY2025", "period_end_date": "2025-12-31", "gross_margin_pct": 80.2, "operating_margin_pct": 31.5}
            ],
        },
        latest_analysis={
            "quant_signals": raw_signals(**{
                "roic_pct": 42.0,
                "reverse_dcf_result": {"historical_financials_3y": [
                    {"fiscal_year": "FY2024", "revenue": 5_950_000_000.0, "revenue_growth_pct": 12.1, "ebit_margin_pct": 30.2}
                ]},
            })
        },
    )
    out = format_financials(snap)
    assert "## 1. SEC EDGAR 10-K / 10-Q Financial Statements" in out
    assert "## 2. Normalized Multi-Period Financial Statements (Cache v6)" in out
    assert "$6.10B (+14.5% YoY)" in out
    assert "### Annual Financial Ratios" in out
    assert "### 3-Year Historical Financial Trajectory" in out
    assert "FY2024" in out


def test_format_derivatives_real_schemas_and_part04_part09_plus_parity():
    """Verify Part 00/01/02/04/07/09 fixes: WACC, Parity sections, Deduped history, Form 4 None safety, Derivatives real keys, Compact Appendix."""
    import json

    snap = EquityCorpusSnapshot(
        ticker="NVDA",
        market="US",
        snapshot_at="2026-11-15T12:00:00Z",
        latest_analysis={
            "analysis_date": "2026-10-16",
            "quant_signals": raw_signals(**{
                "roic_pct": 65.0,
                "reverse_dcf_result": {"effective_wacc_pct": 9.85, "intrinsic_value_today": 145.0, "target_price_12m": 160.0},
            }),
        },
        historical_analyses=[
            raw_report("NVDA", analysis_date="2026-10-16", quant_signals={
                "raw_analysis_price": 135.0,
                "composite_score": 82.0,
                "reverse_dcf_result": {"intrinsic_value_today": 145.0, "target_price_12m": 160.0, "upside_12m_pct": 18.5},
            }),
            raw_report("NVDA", analysis_date="2026-10-16", quant_signals={"raw_analysis_price": 135.0}),
        ],
        insider_db={"window_days": 180, "open_market_buy_count": 1},
        sec_insider_trades={
            "sentiment": "NEUTRAL",
            "transactions": [
                {"transaction_date": "2026-11-01", "reporting_owner": "Director X", "transaction_code": "M", "shares": 1000, "price_per_share": None, "notional_usd": None}
            ],
        },
        max_pain={"expiry": "2026-11-20", "strike": 135.0, "spot_price": 138.0, "distance_from_spot": 3.0, "distance_pct": 2.17, "minimum_theoretical_payout": 12500000.0},
        put_call_ratios={"expiry": "2026-11-20", "call_open_interest": 12000, "put_open_interest": 9000, "oi_ratio": 0.75, "call_volume": 2000, "put_volume": 1500, "volume_ratio": 0.75},
        options_chain={
            "underlying": "NVDA",
            "underlying_price": 138.0,
            "iv30_decimal": 0.44,
            "contracts": [{"expiry": "2026-11-20"}, {"expiry": "2026-12-18"}],
        },
        consensus={
            "coverage_status": "covered",
            "ratings": {"consensus": "Strong Buy", "analyst_count": 42},
            "upcoming_earnings": [{"earnings_date": "2026-11-19", "date_status": "confirmed", "report_time": "AMC", "consensus_eps": 0.81, "estimate_count": 38}],
            "surprise_history": [{"fiscal_quarter_end": "2026-07-31", "date_reported": "2026-08-27", "eps": 0.68, "consensus_eps": 0.64, "surprise_pct": 6.25}],
        },
        portfolio_overview={"total_value_thb": 3_000_000.0, "cash_pct": 12.0, "holdings": [{"symbol": "NVDA", "current_weight_pct": 9.5}]},
        investor_essence_context={"investor_essence": {"statement": "High ROIC moat compounders"}, "bucket_policy": [{"name": "Core Growth", "target_pct": 60.0}]},
        macro_context={"as_of_date": "2026-11-15", "macro_regime": "Goldilocks"},
        daily_digest={"date": "2026-11-15", "headline": "AI capex resilience"},
    )

    p0 = format_research_guide(snap)
    assert "Guru Roundtable Parity Context" in p0
    assert "| **07-market-derivatives.md**" in p0 and "Available" in p0

    p1 = format_latest_analysis(snap)
    assert "WACC Applied:** `9.85%`" in p1
    assert "@Portfolio Overview & Investor Policy Parity" in p1
    assert "High ROIC moat compounders" in p1
    assert "Macro Drift Check" in p1
    assert "AI capex resilience" in p1

    p2 = format_historical_analyses(snap)
    assert "Total retained sidecars: 2" in p2
    assert "$160.00" in p2

    p4 = format_insider_ownership(snap)
    assert "## 1. Audited 180-Day Insider Intelligence" in p4
    assert "## 2. SEC Form 4 Filings Summary" in p4
    assert "Director X" in p4

    p7 = format_market_derivatives(snap)
    assert "### Upcoming Earnings Consensus Schedule" in p7
    assert "### Historical EPS Surprise Log" in p7
    assert "## 2. Max Pain & Put/Call Ratios" in p7
    assert "$135.00" in p7
    assert "12,000" in p7
    assert "Nearest Expiration Date:** `2026-11-20` (2 expiries tracked" in p7
    assert "Expiration Date:** `N/A`" not in p7

    p9 = format_structured_appendix(snap)
    app = json.loads(p9.split("```json\n")[1].split("\n```")[0])
    assert app["put_call_ratios"]["oi_ratio"] == 0.75
    assert app["options_chain_summary"]["contract_count"] == 2
    assert "contracts" in app["options_chain_summary"]
    assert len(app["options_chain_summary"]["contracts"]) == 2
    assert app["portfolio_overview"]["total_value_thb"] == 3_000_000.0
    assert app["macro_context"]["macro_regime"] == "Goldilocks"


def test_build_equity_notebooklm_export_service_wires_roundtable_parity(tmp_path: Path, monkeypatch):
    """Verify api.dependencies.build_equity_notebooklm_export_service injects offline financials & Roundtable parity readers."""
    from api.dependencies import build_equity_notebooklm_export_service

    monkeypatch.setenv("WEBUI_STATE_DB_PATH", str(tmp_path / "state.sqlite"))
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "vault"))
    svc = build_equity_notebooklm_export_service()
    reader = svc._corpus_reader
    assert callable(reader._financials_provider)
    assert callable(reader._portfolio_overview_provider)
    assert callable(reader._essence_provider)
    assert callable(reader._macro_context_provider)
    assert callable(reader._digest_provider)
    assert callable(reader._ohlcv_provider)


def test_equity_builder_hash_includes_all_parity_fields_and_part09_completeness(
    tmp_path: Path, sample_equity_snapshot
):
    """Verify content_hash reacts to all 5 previously omitted fields and Part 09 includes full corpus without contracts."""
    from dataclasses import replace
    from tools.market.notebooklm_bundle_builder import EquityExportBundleBuilder
    from tools.market.notebooklm.market import format_structured_appendix

    builder = EquityExportBundleBuilder(export_root=tmp_path / "bundles")
    base_dir, base_hash, base_inv = builder.build_bundle("eq_base", sample_equity_snapshot)

    for key in (
        "has_put_call_ratios",
        "has_consensus",
        "has_portfolio_overview",
        "has_investor_essence",
        "has_macro_context",
        "has_daily_digest",
    ):
        assert key in base_inv

    parity_mutations = [
        ("put_call_ratios", {"put_call_oi_ratio": 1.15}),
        ("portfolio_overview", {"total_nav": 5_000_000.0}),
        ("investor_essence_context", {"essence_core": {"accepted_claims": ["Long compounder"]}}),
        ("macro_context", {"overall_regime": "Expansion"}),
        ("daily_digest", {"market_mood_summary": "Tech Rally"}),
    ]
    for idx, (field_name, field_val) in enumerate(parity_mutations, 1):
        mutated = replace(sample_equity_snapshot, **{field_name: field_val})
        _, mut_hash, _ = builder.build_bundle(f"eq_mut_{idx}", mutated)
        assert mut_hash != base_hash, f"content_hash must change when {field_name} changes"

    # Full Part 09 includes financials period items + historical_analyses/earnings_calls/news/notes/analysis_note_content
    full_snap = replace(
        sample_equity_snapshot,
        financials={
            "schema_version": 6,
            "annual": [
                {
                    "category": "income_statement",
                    "line_items": [{"key": "revenue", "label": "Revenue"}],
                    "periods": [
                        {"period_key": f"FY{2026 - p}", "items": {"revenue": {"value": 100 + p}}}
                        for p in range(6)
                    ],
                }
            ],
        },
        options_chain={"spot_price": 190.0, "expiries": ["2026-12-18"], "contracts": [{"strike": 200}]},
        news=[{"title": "AI Deal", "url": "https://example.com/ai"}],
        notes=[{"title": "Note 1", "relative_path": "Stocks/NVDA/n1.md"}],
        analysis_note_content={"relative_path": "Stocks/NVDA/Analysis/latest.md", "content": "Full Thesis Body"},
    )
    app_md = format_structured_appendix(full_snap)
    app_json = json.loads(app_md.split("```json\n")[1].split("\n```")[0])
    assert "contracts" in app_json["options_chain_summary"]
    assert app_json["options_chain_summary"]["contracts"][0]["strike"] == 200
    assert app_json["financials"]["annual"][0]["periods"][5]["items"]["revenue"]["value"] == 105
    assert len(app_json["historical_analyses"]) == len(full_snap.historical_analyses)
    assert len(app_json["earnings_calls"]) == len(full_snap.earnings_calls)
    assert app_json["news"] == full_snap.news
    assert app_json["notes"] == full_snap.notes
    assert app_json["analysis_note_content"]["content"] == "Full Thesis Body"


def test_equity_canonical_macro_digest_sec_facts_and_untruncated_parts(sample_equity_snapshot):
    """Verify Part 01 @Macro/@Digest canonical schemas, Part 03 SEC XBRL facts + full Financials v6, and no truncation caps."""
    from dataclasses import replace
    from tools.market.notebooklm.analysis import format_latest_analysis
    from tools.market.notebooklm.financials import (
        format_earnings_calls,
        format_financials,
        format_insider_ownership,
    )
    from tools.market.notebooklm.market import (
        format_market_derivatives,
        format_news_and_references,
        format_price_and_notes,
    )

    snap = replace(
        sample_equity_snapshot,
        macro_context={
            "strategy_report_id": "strat_10",
            "evaluated_at": "2026-10-10",
            "regime": {"current_regime": "Goldilocks Expansion"},
            "conviction_level": "high",
            "quant_narrative_alignment": "aligned",
            "summary": "Growth broadening globally.",
            "regional_assessments": {
                "US": {"economic_state": "Expansion", "growth_score": 0.7, "inflation_score": 0.1, "monetary_score": -0.2}
            },
            "dashboard_indicators": [
                {"indicator_id": f"ind_{i}", "label": f"Indicator {i}", "region": "US", "value": i * 1.1, "unit": "%"}
                for i in range(18)
            ],
        },
        daily_digest={
            "digest_id": "daily-2026-10-10",
            "digest_date": "2026-10-10",
            "period": "morning",
            "market_mood_summary": "Risk-on semis breakout",
            "transmission_chain": "Lower real yields -> higher tech multiples",
            "top_portfolio_focus": "Maintain NVDA overweight",
            "items": [
                {
                    "thai_headline": f"{sample_equity_snapshot.ticker} GPU Roadmap Confirmed",
                    "affected_tickers": [sample_equity_snapshot.ticker],
                    "what_happened": "Strong hyperscaler capex guidance.",
                    "portfolio_impact_note": "Positive earnings revision",
                }
            ],
            "youtube_highlights": [{"channel": "MacroVoices", "title": "Tech Capex", "key_takeaways": ["AI capex durable"]}],
        },
        portfolio_overview={
            "total_nav": 2_500_000.0,
            "holdings": [{"symbol": f"SYM{i}", "weight_pct": 2.0, "market_value": 50000.0} for i in range(15)],
        },
        investor_essence_context={
            "investor_essence": {
                "statement": "Long-horizon quality growth compounders",
                "accepted_claims": [
                    {"source_kind": "principle", "fit_rating": "high", "text": f"CLAIM_{i}"}
                    for i in range(10)
                ],
            },
        },
        sec_financials={
            "cik": "0001045810",
            "entity_name": "NVIDIA Corp",
            "as_of_date": "2026-09-30",
            "revenue_usd": 130_500_000_000.0,
            "facts": [
                {
                    "concept_tag": "Revenues",
                    "label": "Total Revenue",
                    "val": 130_500_000_000.0,
                    "unit": "USD",
                    "form": "10-K",
                    "fy": 2026,
                    "fp": "FY",
                    "start": "2025-02-01",
                    "end": "2026-01-31",
                    "filed": "2026-02-26",
                    "accn": "0001045810-26-000010",
                }
            ],
        },
        financials={
            "schema_version": 6,
            "annual": [
                {
                    "category": "income_statement",
                    "line_items": [{"key": f"row_{r}", "label": f"Line Item {r}"} for r in range(40)],
                    "periods": [
                        {
                            "period_key": f"FY{2026 - p}",
                            "items": {f"row_{r}": {"value": 1000 + r + p} for r in range(40)},
                        }
                        for p in range(6)
                    ],
                }
            ],
            "ratios_annual": [
                {
                    "period_key": f"FY_RATIO_{r}",
                    "gross_margin_pct": 50.0 + r,
                    "operating_margin_pct": 25.0 + r,
                    "net_margin_pct": 20.0 + r,
                }
                for r in range(8)
            ],
        },
        sec_insider_trades={
            "transactions": [
                {
                    "transaction_date": f"2026-09-{(i % 28) + 1:02d}",
                    "reporting_owner": f"Insider_{i}",
                    "transaction_code": "S",
                    "shares": 100,
                    "notional_usd": 10000,
                }
                for i in range(36)
            ]
        },
        promise_scores={
            "scores": {
                "credibility": 90,
                "grade": "A",
                "confidence": "high",
                "n_resolved": 20,
                "n_promises": 20,
                "counts": {"Delivered": 20, "Partial": 0, "Missed": 0, "Quietly dropped": 0, "Pending": 0},
            },
            "ledger": {
                "promises": [
                    {
                        "id": f"P-{i}",
                        "made_in": "2026Q1",
                        "due": "2026Q4",
                        "status": "Delivered",
                        "metric": f"PROMISE_{i}",
                        "delta_pct": "+5%",
                        "quote": f"Quote_{i}",
                    }
                    for i in range(20)
                ]
            },
        },
        news=[{"title": f"NEWS_{i}", "url": f"https://example.com/{i}", "source": "Reuters"} for i in range(58)],
        analyst_context={
            "upcoming_earnings": [{"fiscal_date_ending": f"2026-1{(i % 2)}-0{i+1}", "eps_estimate": i} for i in range(8)],
            "eps_surprise_history": [{"period": f"Q{i}", "actual_eps": i + 0.1} for i in range(10)],
        },
        options_chain={
            "spot_price": 190.0,
            "expiries": [f"2026-12-0{i}" for i in range(1, 8)],
            "contracts": [],
        },
        insider_db={
            "earnings_history": [{"period": f"H{i}", "eps_actual": i} for i in range(11)]
        },
        notes=[{"title": f"VAULT_NOTE_{i}", "relative_path": f"Stocks/n{i}.md"} for i in range(106)],
        ohlcv_summary={
            "analysis_price": 192.5,
            "price_change_pct": 3.2,
            "week52_high": 199.0,
            "week52_low": 95.0,
            "bar_count": 252,
            "pivot_levels": {"pp": 188.0, "r1": 196.0},
            "latest_candle": {"open": 189.0, "high": 193.0, "low": 188.5, "close": 192.5, "volume": 42000000},
        },
    )

    p1 = format_latest_analysis(snap)
    assert "Goldilocks Expansion" in p1
    assert "Indicator 17" in p1
    assert "Risk-on semis breakout" in p1
    assert "Lower real yields -> higher tech multiples" in p1
    assert "GPU Roadmap Confirmed" in p1
    assert "MacroVoices" in p1
    assert "SYM14" in p1
    assert "CLAIM_9" in p1

    p3 = format_financials(snap)
    assert "SEC EDGAR XBRL Reported Facts" in p3
    assert "0001045810-26-000010" in p3
    assert "FY2021" in p3
    assert "Line Item 39" in p3
    assert "FY_RATIO_7" in p3

    assert "Insider_35" in format_insider_ownership(snap)
    assert "PROMISE_19" in format_earnings_calls(snap)
    assert "NEWS_57" in format_news_and_references(snap)
    deriv_md = format_market_derivatives(snap)
    assert "2026-12-07" in deriv_md
    assert "VAULT_NOTE_105" in format_price_and_notes(snap)
    assert "199.0" in format_price_and_notes(snap)


def test_equity_adapter_news_dedupe_matched_by_analysis_note_and_offline_ohlcv(tmp_path: Path, monkeypatch):
    """Verify _dedupe_news_items URL keys, matched_by note selector, and offline _OHLCV_SERVICE cache wiring."""
    import api.dependencies as deps
    from tools.market.terminal_v2 import bootstrap as tv2_boot
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter
    from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter
    from tools.market.ohlcv.domain.models import OHLCVCandleDTO, OHLCVResponseDTO

    deduped = EquityCorpusAdapter._dedupe_news_items(
        [
            {"title": "Alpha", "article_url": "HTTPS://Example.Com/Item-1"},
            {"title": "Beta Duplicate", "link": "https://example.com/item-1"},
            {"title": "Gamma Duplicate", "url": "https://example.com/item-1"},
            {"title": "Delta Unique", "link": "https://example.com/item-2"},
        ]
    )
    assert len(deduped) == 2

    class _FakeVaultAdapter(EquityVaultQueryAdapter):
        def __init__(self):
            super().__init__(vault_path=tmp_path)

        def list_notes(self, ticker: str, days: int = 180):
            return {
                "items": [
                    {
                        "title": "Recent Journal",
                        "relative_path": "Journal/2026-10-10.md",
                        "folder": "Journal",
                        "matched_by": "content_link",
                    },
                    {
                        "title": "NVDA Deep Analysis",
                        "relative_path": "Stocks/NVDA/Analysis/2026-10-08.md",
                        "folder": "Stocks/NVDA/Analysis",
                        "matched_by": "equity_analysis",
                        "updated_at": "2026-10-08",
                    },
                ]
            }

        def read_note(self, rel_path: str):
            return {"content": f"BODY_OF_{rel_path}"}

    class _EmptyCache:
        def peek(self, key: str):
            return None

    monkeypatch.setattr(tv2_boot, "get_shared_market_cache", lambda: _EmptyCache())
    monkeypatch.setenv("WEBUI_STATE_DB_PATH", str(tmp_path / "empty_state.sqlite"))

    # Populate _OHLCV_SERVICE offline cache without any network call
    dto = OHLCVResponseDTO(
        ticker="PTT",
        market="TH",
        currency="THB",
        current_price=33.5,
        price_change=0.5,
        price_change_pct=1.52,
        price_as_of="2026-10-10",
        week52_high=36.0,
        week52_low=29.0,
        week52_coverage_calendar_days=250,
        candles=[
            OHLCVCandleDTO(
                timestamp=1791590400000,
                open=33.0,
                high=33.75,
                low=32.75,
                close=33.5,
                volume=15_000_000,
            )
        ],
    )
    fake_ohlcv_service = type(
        "_FakeOhlcvService",
        (),
        {
            "_cache_lock": __import__("threading").Lock(),
            "_cache": {"PTT.BK:6mo:1d": (9999999.0, dto)},
        },
    )()
    monkeypatch.setattr(deps, "_OHLCV_SERVICE", fake_ohlcv_service)

    adapter = EquityCorpusAdapter(
        vault_path=tmp_path,
        query_adapter=_FakeVaultAdapter(),
        ohlcv_provider=deps._read_cached_ohlcv_snapshot,
    )
    snap = adapter.capture_snapshot("PTT", market="TH")
    assert snap.analysis_note_content is not None
    assert snap.analysis_note_content["relative_path"] == "Stocks/NVDA/Analysis/2026-10-08.md"
    assert snap.analysis_note_content["note_type"] == "equity_analysis"
    assert snap.ohlcv_summary is not None
    assert snap.ohlcv_summary["analysis_price"] == 33.5
    assert snap.ohlcv_summary["week52_high"] == 36.0
    assert snap.ohlcv_summary["price_sync_status"] == "cached_offline"


def test_equity_vault_query_adapter_merges_digest_vault_news_youtube_and_multiline_notes(
    tmp_path: Path, monkeypatch
):
    """Verify get_news merges Digest + Vault JSON/MD + YouTube without early return, and list_notes scans multiline YAML & folders."""
    import json
    from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter

    vault = tmp_path / "vault"
    news_dir = vault / "30_Knowledge_Base" / "Stocks" / "NVDA" / "News"
    news_dir.mkdir(parents=True)
    stock_root = vault / "30_Knowledge_Base" / "Stocks" / "NVDA"

    # Seed isolated Digest Store with ticker index, daily_history, weekly_history, and YouTube highlights
    digest_path = tmp_path / "digest_store.json"
    digest_payload = {
        "schema_version": 1,
        "ticker_intelligence_index": {
            "NVDA": {
                "last_updated": "2026-10-14T00:00:00Z",
                "news_items": [
                    {
                        "title": "Digest Indexed Article",
                        "link": "https://example.com/digest-1",
                        "published_at": "2026-10-14",
                        "source": "DigestIndex",
                    }
                ],
                "youtube_mentions": [],
            }
        },
        "latest_daily": {
            "digest_id": "d-latest",
            "digest_date": "2026-10-15",
            "items": [
                {
                    "thai_headline": "Digest Daily Headline",
                    "link": "https://example.com/daily-1",
                    "affected_tickers": ["NVDA"],
                    "what_happened": "Blackwell demand remains strong.",
                }
            ],
            "youtube_highlights": [
                {
                    "title": "Semi Deep Dive",
                    "channel": "ChipWatch",
                    "mentioned_tickers": ["NVDA"],
                    "key_takeaways": ["Rack-scale transition underway"],
                }
            ],
        },
        "daily_history": {
            "2026-10-12": {
                "items": [
                    {
                        "headline": "Historical Daily News",
                        "link": "https://example.com/hist-daily",
                        "affected_tickers": ["NVDA"],
                    },
                    {
                        "title": "Digest Indexed Article",
                        "link": "https://example.com/digest-1",
                        "affected_tickers": ["NVDA"],
                    },
                ],
                "youtube_highlights": [],
            }
        },
        "weekly_history": {
            "2026-W41": {
                "items": [
                    {
                        "headline": "Weekly Wrap NVDA",
                        "link": "https://example.com/weekly-1",
                        "affected_tickers": ["NVDA"],
                    }
                ],
                "youtube_highlights": [
                    {
                        "title": "Weekly Pod NVDA",
                        "channel": "WeeklyPod",
                        "mentioned_tickers": ["NVDA"],
                        "key_takeaways": ["Margins resilient"],
                    }
                ],
            }
        },
    }
    digest_path.write_text(json.dumps(digest_payload), encoding="utf-8")
    monkeypatch.setenv("DIGEST_STORE_PATH", str(digest_path))

    # Seed Vault V2 JSON news + Vault V1 MD news (both must be merged alongside Digest Store!)
    (news_dir / "2026-10-11 NVDA News.json").write_text(
        json.dumps(
            {
                "items": [
                    {
                        "title": "Vault V2 JSON News",
                        "link": "https://example.com/v2-json",
                        "published_at": "2026-10-11",
                        "source": "Reuters",
                    },
                    {
                        "title": "Digest Indexed Article",
                        "link": "https://example.com/digest-1",
                        "published_at": "2026-10-14",
                        "source": "DuplicateShouldDedupe",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (stock_root / "2026-10-10 NVDA News.md").write_text(
        (
            "---\nticker: NVDA\ndate: 2026-10-10\n---\n# NVDA News\n"
            "1. **Vault MD News**\n"
            "   - ที่มา: Bloomberg\n"
            "   - สรุปย่อ: Full markdown news dossier for NVDA.\n"
        ),
        encoding="utf-8",
    )

    # Seed Notes across expanded folders and multiline YAML frontmatter
    adv_dir = vault / "30_Knowledge_Base" / "Advisor_Notes"
    adv_dir.mkdir(parents=True)
    (adv_dir / "2026-10-14 Advisor Callout.md").write_text(
        "---\ntickers:\n  - AMD\n  - NVDA\nupdated_at: 2026-10-14\n---\n# Advisor Multiline Match\n\nDetailed advisor body text.\n",
        encoding="utf-8",
    )
    pm_dir = vault / "20_Portfolio_Management" / "Reviews"
    pm_dir.mkdir(parents=True)
    (pm_dir / "2026-10-13 NVDA Trim Note.md").write_text(
        "---\nticker: NVDA\ndate: 2026-10-13\n---\n# Portfolio Memo\n\nHold core weight around 5%.\n",
        encoding="utf-8",
    )
    res_dir = vault / "30_Knowledge_Base" / "Research"
    res_dir.mkdir(parents=True)
    (res_dir / "2026-10-12 AI Capex.md").write_text(
        "---\nsymbol: NVDA\ndate: 2026-10-12\n---\n# Hyperscaler Study\n\nCloud capex up 35% YoY.\n",
        encoding="utf-8",
    )

    query_adapter = EquityVaultQueryAdapter(vault_path=vault)
    news_res = query_adapter.get_news("NVDA")
    assert news_res is not None
    titles = [item.get("title") or item.get("thai_headline") or item.get("headline") for item in news_res["items"]]
    assert "Digest Indexed Article" in titles
    assert "Digest Daily Headline" in titles
    assert "Historical Daily News" in titles
    assert "Weekly Wrap NVDA" in titles
    assert "Vault V2 JSON News" in titles
    assert any("Full markdown news dossier for NVDA" in (it.get("summary") or "") or "Vault MD News" in str(it) for it in news_res["items"])
    # Duplicate between Digest Store and Vault V2 JSON must be deduped
    assert sum(1 for t in titles if t == "Digest Indexed Article") == 1
    yt_titles = [y.get("title") for y in news_res.get("youtube_mentions", [])]
    assert "Semi Deep Dive" in yt_titles
    assert "Weekly Pod NVDA" in yt_titles

    notes_res = query_adapter.list_extended_notes("NVDA", days=180)
    note_items = notes_res.get("items", []) if isinstance(notes_res, dict) else notes_res
    note_paths = {n["relative_path"] for n in note_items}
    assert "30_Knowledge_Base/Advisor_Notes/2026-10-14 Advisor Callout.md" in note_paths
    assert "20_Portfolio_Management/Reviews/2026-10-13 NVDA Trim Note.md" in note_paths
    assert "30_Knowledge_Base/Research/2026-10-12 AI Capex.md" in note_paths
    adv_note = next(n for n in note_items if n["relative_path"].endswith("Advisor Callout.md"))
    assert "Detailed advisor body text." in (adv_note.get("full_body") or "")
    # Default list_notes preserves canonical 5-folder scope for GET /api/equity/{ticker}/notes
    default_notes = query_adapter.list_notes("NVDA", days=180)
    default_paths = {n["relative_path"] for n in default_notes.get("items", [])}
    assert "20_Portfolio_Management/Reviews/2026-10-13 NVDA Trim Note.md" not in default_paths


def test_equity_corpus_adapter_captures_discovery_finra_options_consensus_transcripts_and_db_wiring(
    tmp_path: Path, monkeypatch
):
    """Verify EquityCorpusAdapter cache/options/consensus/transcript fixes and build_equity_notebooklm_export_service DB wiring."""
    import json
    from contextlib import closing
    from types import SimpleNamespace
    import api.dependencies as deps
    from api.db import get_connection, init_schema
    from api.db.repositories.dcf_repository import record_dcf_evaluation
    from api.db.repositories.earnings_call_repository import claim_or_resume
    from api.db.repositories.insider_repository import record_sec_form4_filing, record_sec_insider_transaction
    from api.db.repositories.cache_repository import upsert_analyst_context_cache
    from api.db.repositories.institutional_ledger_repository import (
        append_catalyst_revision,
        insert_catalyst_assessment,
        insert_estimate_record,
    )
    from core.thesis.models import ThesisClaimRecord
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter
    from tools.market.terminal_v2 import bootstrap as tv2_boot
    import tools.market.adapters.transcript_vault_adapter as tv_adapter

    # Isolate filesystem & SQLite paths
    db_path = str(tmp_path / "webui_state.sqlite")
    vault = tmp_path / "vault"
    (vault / "30_Knowledge_Base" / "Stocks" / "NVDA" / "Analysis").mkdir(parents=True)
    pit_dir = vault / "30_Knowledge_Base" / ".pit_ledger"
    pit_dir.mkdir(parents=True)
    (pit_dir / "NVDA.json").write_text(
        json.dumps({"ticker": "NVDA", "observations": [{"as_of_date": "2026-10-01", "pe_multiple": 32.5}]}),
        encoding="utf-8",
    )
    thesis_dir = tmp_path / "theses"
    thesis_dir.mkdir(parents=True)
    seed_claim = ThesisClaimRecord.create(
        claim_id="CLM-1",
        ticker="NVDA",
        version=2,
        as_of_utc="2026-10-01T00:00:00Z",
        claim_statement="Data center gross margins remain > 70%.",
    )
    (thesis_dir / "NVDA_theses.json").write_text(
        json.dumps([seed_claim.to_dict()]),
        encoding="utf-8",
    )
    transcript_dir = tmp_path / "transcripts"
    nvda_tx_dir = transcript_dir / "NVDA"
    nvda_tx_dir.mkdir(parents=True)
    (nvda_tx_dir / "FY26Q4.txt").write_text("Jensen Huang opening remarks on Blackwell volume production.", encoding="utf-8")

    monkeypatch.setenv("WEBUI_STATE_DB_PATH", db_path)
    monkeypatch.setenv("DIGEST_STORE_PATH", str(tmp_path / "digest_store.json"))
    monkeypatch.setenv("THESIS_DATA_DIR", str(thesis_dir))
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(vault))
    monkeypatch.setattr(tv_adapter, "DEFAULT_TRANSCRIPT_CACHE_DIR", transcript_dir)

    with closing(get_connection(db_path)) as conn:
        init_schema(conn)
        # Seed Form 4 + mixed transaction codes (P, S, M, A, F)
        record_sec_form4_filing(
            conn,
            accession_number="0001045810-26-000101",
            issuer_cik="0001045810",
            ticker="NVDA",
            filing_url="https://sec.gov/Archives/form4.xml",
            filed_at="2026-10-05",
            reporting_owner_name="Kress Colette",
            is_officer=True,
            officer_title="CFO",
            raw_xml_payload="<ownershipDocument/>",
        )
        for idx, (code, a_d, shares, price) in enumerate([
            ("P", "A", 1000.0, 120.0),
            ("S", "D", 500.0, 130.0),
            ("M", "A", 2500.0, 10.0),
            ("A", "A", 1500.0, 0.0),
            ("F", "D", 400.0, 125.0),
        ]):
            record_sec_insider_transaction(
                conn,
                transaction_id=f"tx-{idx}-{code}",
                accession_number="0001045810-26-000101",
                ticker="NVDA",
                transaction_date="2026-10-04",
                transaction_code=code,
                shares=shares,
                price_per_share=price,
                acquired_or_disposed=a_d,
            )

        record_dcf_evaluation(
            conn,
            evaluation_id="dcf-nvda-1",
            ticker="NVDA",
            market="US",
            evaluated_at="2026-10-12T10:00:00Z",
            scenarios={"base": {"intrinsic_value": 165.0}},
            model_version="v2.1",
            valuation_price_basis="last_close",
            current_price_at_eval=135.0,
            wacc_pct=8.5,
            valuation_verdict="UNDERVALUED",
        )
        claim_or_resume(
            conn,
            source_key="nvda-2026q4",
            ticker="NVDA",
            period="FY26Q4",
            transcript_hash="sha-nvda-2026q4",
            prompt_version="v1",
        )
        insert_estimate_record(
            conn,
            {
                "estimate_id": "est-nvda-1",
                "ticker": "NVDA",
                "period": "FY27",
                "metric_name": "FY27 Revenue",
                "estimate_type": "consensus",
                "value": "180.0",
                "unit": "B USD",
                "as_of_utc": "2026-10-12T00:00:00Z",
            },
        )
        append_catalyst_revision(
            conn,
            {
                "catalyst_id": "cat-nvda-1",
                "entity_id": "NVDA",
                "event_name": "Rubin Architecture Tape-Out",
                "expected_date": "2026-12-01",
            },
        )
        insert_catalyst_assessment(
            conn,
            {
                "assessment_id": "ass-1",
                "idempotency_key": "idem-ass-1",
                "catalyst_id": "cat-nvda-1",
                "exception_fingerprint": "fp-cat-1",
                "reviewer_subject_id": "hermes",
                "assessment_text": "On schedule per supply chain checks.",
                "recorded_at_utc": "2026-10-12T12:00:00Z",
            },
        )
        conn.execute(
            """
            INSERT INTO roundtable_sessions (
                session_id, title, primary_ticker, benchmark_ticker,
                agenda_prompt, decision_playbook_json, final_rating,
                settlement_status, reflection_lesson, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "rt-nvda-1",
                "NVDA Blackwell Margin Debate",
                "NVDA",
                "SPY",
                "Evaluate Blackwell gross margin floor",
                json.dumps({"entry": "120-130"}),
                "BUY",
                "settled",
                "Track rack yields closely",
                "completed",
                1760000000.0,
                1760000100.0,
            ),
        )
        conn.execute(
            """
            INSERT INTO roundtable_turns (
                turn_id, session_id, seq, speaker_id, round_stage,
                spoken_dialogue, evidence_bullets_json, stance_tag, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "turn-1",
                "rt-nvda-1",
                1,
                "buffett",
                "opening",
                "Switching costs in CUDA create an enduring moat.",
                json.dumps(["90% data center GPU share"]),
                "CONSTRUCTIVE",
                1760000050.0,
            ),
        )
        upsert_analyst_context_cache(
            conn,
            "NVDA",
            {
                "provider_symbol": "NVDA",
                "market": "US",
                "currency": "USD",
                "exchange_tz": "America/New_York",
                "target_mean": 170.0,
                "target_high": 210.0,
                "target_low": 130.0,
                "num_analysts": 44,
                "next_earnings_date": "2026-11-20",
                "earnings_history": [],
                "source_as_of": "2026-10-15T00:00:00Z",
                "data_status": "ok",
                "synced_at": 1760000000.0,
            },
        )
        conn.commit()

    class _FakeCache:
        def __init__(self, entries):
            self._entries = entries

        def peek(self, key: str):
            return self._entries.get(key)

        def get(self, key: str):
            return self._entries.get(key)

        def snapshot_entries(self):
            return dict(self._entries)

    fake_cache = _FakeCache(
        {
            "news:discovery:NVDA:7": {"data": {"items": [{"title": "7D Discovery Headline", "url": "https://example.com/d7"}]}},
            "rss:news:NVDA": {"data": {"items": [{"title": "RSS NVDA Headline", "url": "https://example.com/rss"}]}},
            "finra:shortvol:latest": {
                "data": {
                    "NVDA": {
                        "symbol": "NVDA",
                        "trade_date": "2026-10-15",
                        "short_volume": 12_000_000,
                        "total_volume": 30_000_000,
                        "short_exempt_volume": 100_000,
                    }
                }
            },
            "yahoo:options:NVDA": {
                "data": {
                    "expiration_date": "2030-01-18",
                    "underlying_price": 135.0,
                    "contracts": [
                        {"expiry": "2020-01-17", "side": "call", "strike": 100.0, "open_interest": 9000, "is_standard": True},
                        {"expiry": "2030-01-18", "side": "call", "strike": 140.0, "open_interest": 500, "is_standard": False},
                        {"expiry": "2030-01-18", "side": "put", "strike": 120.0, "open_interest": 0, "is_standard": True},
                        {"expiry": "2030-02-15", "side": "call", "strike": 150.0, "open_interest": 3200, "volume": 400, "is_standard": True},
                        {"expiry": "2030-01-18", "side": "call", "strike": 145.0, "open_interest": 4100, "volume": 650, "is_standard": True},
                    ],
                }
            },
        }
    )
    monkeypatch.setattr(tv2_boot, "get_shared_market_cache", lambda: fake_cache)

    # Stub non-SQLite external services used inside build_equity_notebooklm_export_service
    fake_holding = SimpleNamespace(
        symbol="NVDA",
        market="US",
        units=25.0,
        avg_cost=115.0,
        current_weight_pct=6.5,
        unrealized_pnl_pct=17.4,
        asset_type="Equity",
        currency="USD",
        company_name="NVIDIA Corporation",
        market_value_thb=118500.0,
        position_action_hint="HOLD_CORE",
    )
    monkeypatch.setattr(
        deps,
        "get_portfolio_service",
        lambda: SimpleNamespace(
            get_portfolio_summary=lambda: SimpleNamespace(holdings=[fake_holding]),
            get_structured_portfolio_state=lambda portfolio_id="default", refresh_prices=False: SimpleNamespace(
                holdings=[fake_holding],
                summary=SimpleNamespace(total_value_thb=118500.0),
                accepted_policy_snapshot={},
            ),
            get_structured_watchlist=lambda portfolio_id="default": SimpleNamespace(items=[]),
        ),
    )
    monkeypatch.setattr(
        deps,
        "get_promise_service",
        lambda: SimpleNamespace(
            get_sync_response=lambda sym: SimpleNamespace(
                scores=SimpleNamespace(
                    model_dump=lambda: {
                        "credibility": 88.0,
                        "grade": "A",
                        "confidence": "high",
                        "n_resolved": 10,
                        "n_promises": 12,
                        "counts": {"Delivered": 9, "Missed": 1, "Restated": 1, "Unverifiable": 1},
                    }
                ),
                ledger=SimpleNamespace(
                    model_dump=lambda: {
                        "promises": [
                            {"id": "P-RET-1", "metric": "Blackwell GM", "retired": True, "status": "Delivered"}
                        ]
                    }
                ),
            ),
            get_ledger=lambda sym: SimpleNamespace(
                model_dump=lambda: {
                    "promises": [
                        {"id": "P-RET-1", "metric": "Blackwell GM", "retired": True, "status": "Delivered"}
                    ]
                }
            ),
        ),
    )
    monkeypatch.setattr(
        deps,
        "get_digest_service",
        lambda: SimpleNamespace(
            get_daily_digest=lambda: {"digest_id": "d-1", "digest_date": "2026-10-15"},
            get_weekly_digest=lambda: {"digest_id": "w-1", "digest_date": "2026-10-13", "portfolio_health_summary": "Healthy weekly beta"},
        ),
    )
    monkeypatch.setattr(
        deps,
        "get_equity_analyst_service",
        lambda: SimpleNamespace(
            get_analyst_context=lambda sym, market="US": SimpleNamespace(
                model_dump=lambda: {
                    "target_mean": 170.0,
                    "target_low": 130.0,
                    "target_high": 210.0,
                    "num_analysts": 44,
                    "earnings_history": [],
                }
            )
        ),
    )

    class _StubVaultForAdapter:
        def __init__(self, vault_path: Path):
            self.vault_path = vault_path

        def get_detail(self, ticker: str):
            return {"analysis_date": "2026-10-15", "company_name": "NVIDIA Corporation"}

        def get_latest_analysis(self, ticker: str):
            return {"analysis_date": "2026-10-15", "company_name": "NVIDIA Corporation"}

        def _sidecar_files(self, ticker: str | None = None):
            return []

        @staticmethod
        def _date_key(path: Path):
            return ("", True, path.name)

        def list_analyses(self, ticker: str, limit: int = 50):
            return []

        def list_earnings_calls(self, ticker: str, limit: int = 50):
            return []

        def get_news(self, ticker: str):
            return {"items": [], "youtube_mentions": []}

        def list_notes(self, ticker: str, days: int = 180):
            return {"items": []}

        def read_note(self, rel_path: str):
            return None

    service = deps.build_equity_notebooklm_export_service(queue=SimpleNamespace(submit=lambda *a, **kw: "job-1"))
    wired_adapter = service._corpus_reader
    # Redirect vault reader inside the wired adapter to our tmp_path stub so no host vault files are touched
    wired_adapter._vault_path = vault
    wired_adapter._vault_adapter = _StubVaultForAdapter(vault)

    snap = wired_adapter.capture_snapshot("NVDA", market="US")

    # Verify news:discovery:* + rss + finra + options filtering + Nasdaq consensus backfill + raw_transcripts
    news_titles = {n.get("title") for n in snap.news}
    assert "7D Discovery Headline" in news_titles
    assert "RSS NVDA Headline" in news_titles
    assert snap.finra_shortvol is not None
    assert snap.finra_shortvol["short_volume"] == 12_000_000
    assert snap.options_chain is not None
    assert snap.options_chain["expiration_date"] == "2030-01-18"
    assert snap.max_pain is not None
    assert snap.max_pain["expiry"] == "2030-01-18"
    assert snap.max_pain["strike"] == 145.0
    assert snap.put_call_ratios is not None
    assert snap.put_call_ratios["call_open_interest"] == 4100
    assert snap.consensus is not None
    assert snap.consensus["target_mean"] == 170.0
    assert "FY26Q4" in (snap.raw_transcripts or {})
    assert "Blackwell volume production" in snap.raw_transcripts["FY26Q4"]["text"]

    # Verify composition root providers wired SQLite / PIT / Thesis / Promises / Portfolio / Weekly Digest
    assert snap.portfolio_holding is not None
    assert snap.portfolio_holding["company_name"] == "NVIDIA Corporation"
    assert snap.portfolio_holding["market_value_thb"] == 118500.0
    assert snap.portfolio_holding["position_action_hint"] == "HOLD_CORE"
    assert snap.insider_db is not None
    tx_codes = {t["effective_code"] for t in snap.insider_db["transactions"]}
    assert {"P", "S", "M", "A", "F"}.issubset(tx_codes)
    tx_m = next(t for t in snap.insider_db["transactions"] if t["effective_code"] == "M")
    assert tx_m["transaction_id"] == "tx-2-M"
    assert tx_m["accession_number"] == "0001045810-26-000101"
    assert tx_m["filed_at"] == "2026-10-05"
    assert tx_m["acquired_or_disposed"] == "A"
    assert tx_m["has_raw_xml"] is True
    assert snap.promise_scores is not None
    assert snap.promise_scores["scores"]["credibility"] == 88.0
    assert snap.promise_scores["ledger"]["promises"][0]["retired"] is True
    assert snap.weekly_digest is not None
    assert snap.weekly_digest["digest_id"] == "w-1"
    assert len(snap.thesis_history) == 1
    assert snap.thesis_history[0]["claim_id"] == "CLM-1"
    assert snap.pit_ledger is not None
    assert snap.pit_ledger["observations"][0]["pe_multiple"] == 32.5
    assert len(snap.dcf_evaluations) == 1
    assert snap.dcf_evaluations[0]["valuation_verdict"] == "UNDERVALUED"
    assert len(snap.estimate_records) == 1
    assert snap.estimate_records[0]["estimate_id"] == "est-nvda-1"
    assert snap.catalyst_ledger is not None
    assert snap.catalyst_ledger["catalysts"][0]["catalyst_id"] == "cat-nvda-1"
    assert snap.catalyst_ledger["assessments"][0]["assessment_id"] == "ass-1"
    assert len(snap.roundtable_sessions) == 1
    assert snap.roundtable_sessions[0]["turns"][0]["speaker_id"] == "buffett"
    assert len(snap.earnings_call_runs) == 1
    assert snap.earnings_call_runs[0]["period"] == "FY26Q4"


def test_equity_formatter_and_appendix_parity_completeness():
    """Verify formatter fixes across Parts 01/03/04/05/07/08 and Part 09 JSON completeness without raw contracts."""
    import json
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusSnapshot
    from tools.market.notebooklm.analysis import format_latest_analysis
    from tools.market.notebooklm.financials import (
        _fmt_fin_cell,
        format_earnings_calls,
        format_insider_ownership,
    )
    from tools.market.notebooklm.market import (
        format_market_derivatives,
        format_price_and_notes,
        format_structured_appendix,
    )

    # _fmt_fin_cell preserves currency on share_repurchase
    assert _fmt_fin_cell({"value": 1500.0}, "share_repurchase", "$") == "$1.50K"
    assert _fmt_fin_cell({"value": 2500.0}, "diluted_shares", "$") == "2.50K"

    snap = EquityCorpusSnapshot(
        ticker="NVDA",
        market="US",
        snapshot_at="2026-10-16T00:00:00Z",
        latest_analysis={
            "analysis_date": "2026-10-15",
            "company_name": "NVIDIA Corporation",
            "quant_signals": raw_signals("NVDA", deterministic_scorecard={"action_stance": "ACCUMULATE_ON_DIP"}),
        },
        portfolio_holding={
            "is_held": True,
            "units": 20.0,
            "avg_cost": 110.0,
            "current_weight_pct": 5.2,
            "unrealized_pnl_pct": 22.7,
            "company_name": "NVIDIA Corporation",
            "market_value_thb": 95400.0,
            "position_action_hint": "ADD_ON_DIP",
        },
        holding_advisory={
            "action_code": "HOLD_CORE",
            "is_immediate_execution": False,
            "evaluation_track": "core",
            "macro_alignment": "FAVORABLE",
            "rationale": "Strong secular AI capex tailwinds.",
            "target_weight_pct": 6.0,
            "current_weight_pct": 5.2,
            "weight_drift_pct": -0.8,
            "bucket_name": "Core Compounders",
        },
        watchlist_item={
            "symbol": "NVDA",
            "asset_type": "Equity",
            "target_price": 125.0,
            "target_currency": "USD",
            "target_price_basis": "fair_value",
            "applied_bucket_name": "AI Leaders",
        },
        portfolio_overview={
            "total_value_thb": 1_800_000.0,
            "look_through_summary": {
                "top_overlapped_stocks": [
                    {
                        "ticker": f"OVR{i}",
                        "total_weight_pct": 1.0,
                        "direct_weight_pct": 0.5,
                        "indirect_weight_pct": 0.5,
                    }
                    for i in range(8)
                ]
            },
        },
        investor_essence_context={
            "confirmed_axis": {
                "primary_pillars": ["Focus on ROIC > 20%"],
                "risk_guardrail": {"axis": "Balance sheet conservatism"},
            }
        },
        macro_context={
            "regime": {"current_regime": "Soft Landing"},
            "asset_allocation": {"Equities": "65%", "Cash": "20%"},
            "focus_themes": ["AI Infrastructure", "Power Grid"],
            "pair_trades": [
                {
                    "long_leg": "NVDA",
                    "short_leg": "SMH",
                    "rationale": "Leader vs basket",
                }
            ],
            "risk_scenarios": [{"name": "Tariff Shock", "probability": "25%"}],
            "thailand_market_stance": "SELECTIVE_VALUE",
            "key_assumptions": ["Fed cuts twice in 2026"],
        },
        weekly_digest={
            "digest_id": "wd-1",
            "digest_date": "2026-10-13",
            "portfolio_health_summary": "Tech weight within risk budget.",
            "items": [{"thai_headline": "Weekly Semi Update", "what_happened": "Foundry utilization rising"}],
        },
        roundtable_sessions=[
            {
                "session_id": "rt-1",
                "title": "NVDA Deep Dive",
                "final_rating": "BUY",
                "status": "completed",
                "settlement_status": "settled",
                "agenda_prompt": "Debate 2027 capex cycle",
                "reflection_lesson": "Watch hyperscaler FCF conversion",
                "decision_playbook": {"max_weight": "8%"},
                "turns": [
                    {
                        "speaker_id": "druckenmiller",
                        "round_stage": "rebuttal",
                        "stance_tag": "BULLISH",
                        "spoken_dialogue": "Liquidity and earnings momentum align.",
                        "evidence_bullets": ["NTM EPS revised +18%"],
                    }
                ],
            }
        ],
        analyst_context={
            "target_mean": 172.0,
            "target_low": 135.0,
            "target_high": 215.0,
            "num_analysts": 40,
            "earnings_history": [
                {"period": "2026Q2", "eps_actual": 2.40, "eps_estimate": 2.00},
            ],
        },
        sec_insider_trades={
            "net_buy_ratio_90d": -0.35,
            "p_notional_sum_90d": 100000.0,
            "s_notional_sum_90d": 500000.0,
            "transactions": [],
        },
        insider_db={
            "open_market_p_count_90d": 1,
            "open_market_p_value_usd_str": "100,000",
            "open_market_s_count_90d": 1,
            "open_market_s_value_usd_str": "500,000",
            "transactions": [
                {
                    "transaction_id": "tx-m-1",
                    "accession_number": "0001-26-001",
                    "filed_at": "2026-10-05",
                    "transaction_date": "2026-10-04",
                    "owner": "Huang Jen Hsun",
                    "officer_title": "CEO",
                    "raw_code": "M",
                    "effective_code": "M",
                    "acquired_or_disposed": "A",
                    "shares": 5000,
                    "price_per_share": 15.0,
                    "usd_value": 75000.0,
                    "has_raw_xml": True,
                    "is_yf": False,
                },
                {
                    "transaction_id": "tx-f-1",
                    "accession_number": "0001-26-002",
                    "filed_at": "2026-10-06",
                    "transaction_date": "2026-10-05",
                    "owner": "Kress Colette",
                    "officer_title": "CFO",
                    "raw_code": "F",
                    "effective_code": "F",
                    "acquired_or_disposed": "D",
                    "shares": 300,
                    "price_per_share": 130.0,
                    "usd_value": 39000.0,
                    "has_raw_xml": True,
                    "is_yf": False,
                },
            ],
        },
        earnings_calls=[],
        promise_scores={
            "scores": {
                "credibility": 85.0,
                "grade": "A-",
                "confidence": "high",
                "n_resolved": 5,
                "n_promises": 6,
                "counts": {"Delivered": 4, "Partial": 0, "Missed": 0, "Restated": 1, "Quietly dropped": 0, "Unverifiable": 1, "Pending": 0},
            },
            "ledger": {
                "promises": [
                    {
                        "id": "P-OLD",
                        "made_in": "2025Q1",
                        "due": "2025Q4",
                        "status": "Delivered",
                        "retired": True,
                        "metric": "Hopper peak shipments",
                    }
                ]
            },
        },
        raw_transcripts={"FY26Q4": {"text": "Full unedited Q4 transcript body.", "word_count": 5}},
        earnings_call_runs=[
            {"period": "FY26Q4", "status": "completed", "kanban_status": "done", "revision_ref": "rev-9", "vault_path": "Stocks/NVDA/Earnings/FY26Q4.md"}
        ],
        options_chain={
            "expiration_date": "2030-01-18",
            "underlying_price": 135.0,
            "contracts": [
                {
                    "expiry": "2030-01-18",
                    "side": "call",
                    "strike": 140.0,
                    "bid": 10.0,
                    "ask": 10.5,
                    "last_price": 10.2,
                    "open_interest": 2500,
                    "volume": 300,
                    "implied_volatility": 0.45,
                    "delta": 0.52,
                    "gamma": 0.02,
                    "theta": -0.05,
                    "vega": 0.18,
                }
            ],
        },
        finra_shortvol={"trade_date": "2026-10-15", "short_volume": 8_000_000, "total_volume": 20_000_000, "short_exempt_volume": 50_000},
        estimate_records=[{"estimate_id": "est-1", "metric_name": "FY27 EPS", "fiscal_period": "FY27", "estimate_type": "consensus", "value_decimal_text": "4.25", "unit": "USD"}],
        catalyst_ledger={
            "catalysts": [{"catalyst_id": "cat-1", "event_name": "GTC Keynote", "expected_date": "2027-03-15", "observed_date": None, "revision_number": 1}],
            "assessments": [{"assessment_id": "ass-1", "catalyst_id": "cat-1", "reviewer_subject_id": "hermes", "recorded_at_utc": "2026-10-15T00:00:00Z", "assessment_text": "Major product roadmap catalyst."}],
        },
        notes=[
            {
                "title": "NVDA Architecture Note",
                "relative_path": "30_Knowledge_Base/Stocks/NVDA/Arch.md",
                "snippet": "Short preview",
                "full_body": "Full multi-paragraph NVLink interconnect body.",
            }
        ],
        pit_ledger={"ticker": "NVDA", "observations": [{"as_of_date": "2026-10-01", "pe_multiple": 31.0}]},
        dcf_evaluations=[{"evaluated_at": "2026-10-15", "valuation_verdict": "BUY", "current_price_at_eval": 135.0, "wacc_pct": 8.5, "model_version": "v2", "scenarios": {"bull": 195.0}}],
        thesis_history=[{"claim_id": "CLM-10", "version": 1, "status": "ACTIVE", "as_of_utc": "2026-10-01", "claim_statement": "CUDA software lock-in persists."}],
    )

    p1 = format_latest_analysis(snap)
    assert "(Top 5)" not in p1
    assert "OVR7" in p1
    assert "Focus on ROIC > 20%" in p1
    assert "Balance sheet conservatism" in p1
    assert "Tariff Shock" in p1
    assert "SELECTIVE_VALUE" in p1
    assert "Fed cuts twice in 2026" in p1
    assert "Weekly Semi Update" in p1
    assert "NVDA Deep Dive" in p1
    assert "NVIDIA Corporation" in p1
    assert "THB 95,400.00" in p1
    assert "ADD_ON_DIP" in p1
    assert "FAVORABLE" in p1
    assert "Strong secular AI capex tailwinds." in p1
    assert "Asset Type: `Equity`" in p1
    assert "$172.0" in p1

    p4 = format_insider_ownership(snap)
    assert "- **Net Insider Sentiment:** `BEARISH`" in p4
    assert "Full Retained SQLite Insider Filings & Non-Open-Market Transactions" in p4
    assert "tx-m-1" in p4
    assert "tx-f-1" in p4
    assert "0001-26-001" in p4

    p5 = format_earnings_calls(snap)
    assert "[RETIRED]" in p5
    assert "1` Restated" in p5
    assert "1` Unverifiable" in p5
    assert "Full unedited Q4 transcript body." in p5
    assert "rev-9" in p5

    p7 = format_market_derivatives(snap)
    assert "Options Chain Breakdown by Expiry" in p7
    assert "Key Options Contracts" in p7
    assert "20.00%" in p7
    assert "FINRA Daily Short Volume" in p7
    assert "8000000" in p7
    assert "Institutional Estimate Revisions Ledger" in p7
    assert "FY27 EPS" in p7
    assert "Corporate Catalyst & Assessment Ledger" in p7
    assert "GTC Keynote" in p7

    p8 = format_price_and_notes(snap)
    assert "Full multi-paragraph NVLink interconnect body." in p8
    assert "Point-in-Time (PIT) Fundamentals Revision Ledger" in p8
    assert "Persisted DCF Evaluation History" in p8
    assert "Thesis Claim Version History" in p8
    assert "Guru Roundtable Debate Sessions & Transcripts" in p8
    assert "Liquidity and earnings momentum align." in p8

    p9 = format_structured_appendix(snap)
    json_block = p9.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
    app_json = json.loads(json_block)
    for field in (
        "weekly_digest",
        "thesis_history",
        "pit_ledger",
        "dcf_evaluations",
        "estimate_records",
        "catalyst_ledger",
        "roundtable_sessions",
        "earnings_call_runs",
        "raw_transcripts",
        "finra_shortvol",
        "insider_filings",
    ):
        assert field in app_json and app_json[field]
    assert "contracts" in app_json["options_chain_summary"]
    assert len(app_json["options_chain_summary"]["contracts"]) == 1


def test_equity_full_retention_schema_alignment_and_composition_wiring(tmp_path: Path, monkeypatch):
    """Verify all schema alignment, untruncated contracts, list pit_ledger, payload preservation, .BK, and real repository wiring."""
    from contextlib import closing
    from types import SimpleNamespace
    import api.dependencies as deps
    from api.db.connection import get_connection, init_schema
    from api.db.repositories.institutional_ledger_repository import (
        append_catalyst_revision,
        insert_estimate_record,
    )
    from api.db.repositories.roundtable_repository import (
        create_roundtable_session,
        append_roundtable_turn,
    )
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusSnapshot
    from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter
    from tools.market.notebooklm.analysis import format_historical_analyses, format_latest_analysis
    from tools.market.notebooklm.financials import format_financials
    from tools.market.notebooklm.market import (
        format_market_derivatives,
        format_price_and_notes,
        format_structured_appendix,
    )

    db_path = str(tmp_path / "webui_state.sqlite")
    monkeypatch.setenv("WEBUI_STATE_DB_PATH", db_path)
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path / "vault"))
    monkeypatch.setenv("THESIS_DATA_DIR", str(tmp_path / "theses"))

    vault = tmp_path / "vault"
    stocks_dir = vault / "30_Knowledge_Base" / "Stocks" / "GOOGL" / "Analysis"
    rt_note_dir = vault / "30_Knowledge_Base" / "Stocks" / "GOOGL" / "Research"
    stocks_dir.mkdir(parents=True)
    rt_note_dir.mkdir(parents=True)
    (rt_note_dir / "GOOGL_Roundtable_2026-11-12.md").write_text(
        "---\ntitle: GOOGL Roundtable Note\ndate: 2026-11-12\ntickers: [GOOGL]\n---\nRoundtable memo body.\n",
        encoding="utf-8",
    )
    (stocks_dir / "GOOGL Equity Analysis 2026-11-11.md").write_text(
        "---\ntitle: GOOGL Analysis\ndate: 2026-11-11\ntickers: [GOOGL]\n---\nFull GOOGL Analysis Markdown Body.\n",
        encoding="utf-8",
    )
    (stocks_dir / "GOOGL Equity Analysis 2026-11-11.json").write_text(
        json.dumps({
            "ticker": "GOOGL",
            "market": "US",
            "analysis_date": "2026-11-11",
            "evaluated_at": "2026-11-12T09:36:00Z",
            "narrative_analysis": "Google Cloud and Gemini monetization narrative.",
            "base_case_summary": "Cloud AI momentum",
            "quant_signals": raw_signals(**{
                "ticker": "GOOGL",
                "market": "US",
                "evaluated_at": "2026-11-12T09:36:00Z",
                "raw_analysis_price": 293.45,
                "composite_score": 55.8,
                "roic_pct": 35.7,
                "revenue_growth_yoy_pct": 15.1,
                "deterministic_scorecard": {
                    "action_stance": "HOLD_WAIT",
                    "setup_readiness_score": 0.0,
                },
            }),
            "sentiment_context": {
                "evaluated_at": "2026-11-12T09:36:00Z",
                "market_sentiment": "bullish",
                "sources_summary": "Constructive Cloud AI demand.",
                "key_themes": ["TPU Infrastructure", "Cloud Backlog"],
                "tail_risks": ["High AI CapEx"],
                "report_references": [{"title": "GOOGL Q3 Call", "source": "Seeking Alpha"}],
            },
        }),
        encoding="utf-8",
    )

    with closing(get_connection(db_path)) as conn:
        init_schema(conn)
        insert_estimate_record(conn, {
            "estimate_id": "EST-GOOGL-1",
            "ticker": "GOOGL",
            "period": "2026Q2",
            "metric_name": "revenue",
            "estimate_type": "CONSENSUS",
            "value": "86400.00",
            "unit": "USD_M",
            "as_of_utc": "2026-07-20T13:30:00Z",
            "source_id": "street",
        })
        append_catalyst_revision(conn, {
            "catalyst_id": "CAT-GOOGL-1",
            "revision": 1,
            "entity_id": "GOOGL",
            "linked_claim_id": "TH-GOOGL-v1",
            "event_name": "Cloud Next Keynote",
            "expected_date": "2026-09-22",
            "source_id": "GOOGL-IR",
            "recorded_at_utc": "2026-11-07T10:00:00Z",
            "extra_note": "Key AI launch",
        })
        # Session with primary_ticker=None (like real GOOGL session in SQLite!)
        create_roundtable_session(
            conn,
            session_id="rt_googl_null_primary",
            title="Google (GOOGL) Valuation Check",
            primary_ticker=None,
            benchmark_ticker=None,
            entry_price_at_session=None,
            agenda_prompt="Should we accumulate GOOGL on dips?",
            context_refs=["@Macro"],
            frozen_packet_json=json.dumps({"macro_regime": "Reflation"}),
            packet_fingerprint_sha256="fp_1",
        )
        append_roundtable_turn(
            conn,
            turn_id="turn_g_1",
            session_id="rt_googl_null_primary",
            seq=1,
            speaker_id="buffett",
            round_stage="thesis",
            replying_to=None,
            spoken_dialogue="Wide moat in search and cloud.",
            evidence_bullets=["ROIC > 30%"],
            stance_tag="BUY",
            audio_cache_key=None,
        )
        conn.commit()

    monkeypatch.setattr(
        deps,
        "_read_offline_portfolio_advisory",
        lambda portfolio_id="default": {
            "evaluated_at": "2026-11-15",
            "anomaly_warnings": [{"guardrail_code": "CONC_CAP", "ticker": "GOOGL", "message": "Cap watch", "severity": "WARN"}],
            "holdings_advisory": [
                {
                    "symbol": "GOOGL",
                    "action_code": "HOLD_WITHIN_BAND",
                    "action_rationale": "Hold core position pending CapEx ROI inflection.",
                    "rationale": "Hold core position pending CapEx ROI inflection.",
                    "target_weight_pct": 5.5,
                    "current_weight_pct": 5.0,
                    "weight_drift_pct": -0.5,
                }
            ],
        },
    )
    monkeypatch.setattr(deps, "_read_equity_position_review", lambda *a, **kw: None)

    svc = deps.build_equity_notebooklm_export_service()
    svc._corpus_reader._vault_path = vault
    svc._corpus_reader._vault_adapter = EquityVaultQueryAdapter(vault, v2_only=True)

    # Verify estimate_records & catalyst_ledger keep non-None payload + roundtable_sessions matches primary_ticker=None
    snap = svc._corpus_reader.capture_snapshot("GOOGL", market="US")
    assert snap.estimate_records and snap.estimate_records[0]["payload"] is not None
    assert snap.estimate_records[0]["payload"]["estimate_id"] == "EST-GOOGL-1"
    assert snap.catalyst_ledger and snap.catalyst_ledger["catalysts"][0]["payload"] is not None
    assert snap.catalyst_ledger["catalysts"][0]["payload"]["extra_note"] == "Key AI launch"
    assert len(snap.roundtable_sessions) == 1
    assert snap.roundtable_sessions[0]["session_id"] == "rt_googl_null_primary"
    assert snap.roundtable_sessions[0]["frozen_packet"] == {"macro_regime": "Reflation"}
    assert snap.analysis_note_content["updated_at"] is not None
    assert any("Stocks/GOOGL/Research" in str(n.get("relative_path", "")) for n in snap.notes)

    # Verify list pit_ledger, 50 options contracts, FINRA canonical keys, 0.2531 FCF margin scaling, Piotroski None -> N/A
    contracts_50 = [
        {"expiry": "2026-12-18", "side": "call", "strike": 100.0 + i, "open_interest": 1000 - i, "volume": 50 + i}
        for i in range(50)
    ]
    rich_snap = EquityCorpusSnapshot(
        ticker="GOOGL",
        market="US",
        snapshot_at="2026-11-16T00:00:00Z",
        latest_analysis=snap.latest_analysis,
        historical_analyses=snap.historical_analyses,
        sec_financials={"cik": "0001652044", "free_cash_flow_margin": 0.2531, "revenue_usd": 350_000_000_000.0},
        finra_shortvol={"symbol": "GOOGL", "report_date": "2026-11-13", "short_volume": 4_500_000, "finra_reported_total_volume": 10_000_000, "short_exempt_volume": 12000, "short_pct": 45.0},
        options_chain={"underlying": "GOOGL", "underlying_price": 293.45, "contracts": contracts_50},
        pit_ledger=[{"as_of_date": "2026-11-10", "pe_multiple": 24.5, "revision_seq": 1}],
        holding_advisory={"action_code": "HOLD_WITHIN_BAND", "action_rationale": "Keep weight steady"},
        portfolio_overview=deps._read_portfolio_overview_for_export("default"),
        estimate_records=snap.estimate_records,
        catalyst_ledger=snap.catalyst_ledger,
        roundtable_sessions=snap.roundtable_sessions,
        analysis_note_content=snap.analysis_note_content,
        metadata=snap.metadata,
    )
    # Add Piotroski check with None to quant_signals copy
    rich_snap.latest_analysis = {
        **snap.latest_analysis,
        "quant_signals": {
            **snap.latest_analysis["quant_signals"],
            "piotroski_breakdown": {"f_score": 6, "roa_positive": True, "delta_roa_positive": None},
        },
    }

    p1 = format_latest_analysis(rich_snap)
    assert "TPU Infrastructure" in p1
    assert "Keep weight steady" in p1
    assert "CONC_CAP" in p1
    assert "High AI CapEx" in p1
    assert "GOOGL Q3 Call" in p1
    # Numeric 0 must NOT render as N/A
    assert "4. **Execution & Technical Momentum (Pillar 4):** `0.0 / 100`" in p1

    p2 = format_historical_analyses(rich_snap)
    assert "Sentiment:** `bullish`" in p2
    assert "Sentiment:** `N/A`" not in p2

    p3 = format_financials(rich_snap)
    assert "Margin: `25.31%`" in p3
    assert "Improving ROA YoY | `N/A`" in p3

    p7 = format_market_derivatives(rich_snap)
    assert "`2026-11-13`" in p7
    assert "`45.00%`" in p7
    assert "`10000000`" in p7
    assert "`$149.00`" in p7  # All 50 contracts present, NOT truncated at 40
    assert "EST-GOOGL-1" in p7 and "CAT-GOOGL-1" in p7 and "Key AI launch" in p7

    p8 = format_price_and_notes(rich_snap)
    assert "## 4. Point-in-Time (PIT) Fundamentals Revision Ledger" in p8
    assert "24.5" in p8
    assert "Updated At:** `None`" not in p8
    assert "rt_googl_null_primary" not in p8 or "Google (GOOGL) Valuation Check" in p8
    assert "Macro Regime" in p8 or "Reflation" in p8

    p9 = format_structured_appendix(rich_snap)
    app_json = json.loads(p9.split("```json\n", 1)[1].rsplit("\n```", 1)[0])
    assert len(app_json["options_chain_summary"]["contracts"]) == 50
    assert "insider_filings" in app_json


def test_equity_vault_discovers_extracted_tickers_youtube_mentions_and_share_class_aliases(tmp_path: Path):
    from tools._atomic_io import _atomic_write_to
    from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter

    news_note = tmp_path / "30_Knowledge_Base/News/2026/10/2026-10-07_Alphabet_Cloud.md"
    _atomic_write_to(
        news_note,
        "---\n"
        "entity_type: company_news\n"
        "publisher: reuters.com\n"
        "source_url: https://reuters.com/alphabet-cloud\n"
        "title: Alphabet Expands AI Cloud Capacity\n"
        "---\n\n"
        "image-wrap.jpg\n"
        "date: '2026-10-07'\n"
        "last_updated: '2026-10-07T18:00:00'\n"
        "extracted_tickers:\n"
        "- GOOG\n"
        "---\n\n"
        "# Alphabet Expands AI Cloud Capacity\n"
        "## ใจความสำคัญ\n"
        "- ขยาย Data Center รองรับ AI Cloud\n",
    )

    yt_note = tmp_path / "30_Knowledge_Base/YouTube_Summaries/2026-09-03_AI_Morning.md"
    _atomic_write_to(
        yt_note,
        "---\n"
        "entity_type: youtube_summary\n"
        "channel: BLSdaily\n"
        "published_at: '2026-09-03'\n"
        "source_url: https://www.youtube.com/watch?v=abc123xyz99\n"
        "video_id: abc123xyz99\n"
        "title: AI Morning Brief\n"
        "---\n\n"
        "## ใจความสำคัญ\n"
        "- กลุ่ม Big Tech เดินหน้าลงทุน AI\n"
        "## หุ้นและสินทรัพย์\n"
        "- **MSFT**, **GOOGL** — Cloud demand strong\n",
    )

    query = EquityVaultQueryAdapter(vault_path=tmp_path)
    news_payload, notes_payload = query.capture_news_and_notes("GOOGL", days=0)
    assert news_payload is not None
    assert any(it["title"] == "Alphabet Expands AI Cloud Capacity" for it in news_payload["items"])
    assert any(yt["video_id"] == "abc123xyz99" for yt in news_payload.get("youtube_mentions", []))

    note_paths = {n["relative_path"]: n for n in notes_payload["items"]}
    assert news_note.relative_to(tmp_path).as_posix() in note_paths
    assert yt_note.relative_to(tmp_path).as_posix() in note_paths
    assert "extracted_tickers:" not in note_paths[news_note.relative_to(tmp_path).as_posix()]["full_body"]


def test_equity_corpus_deduplicates_identical_insider_db_and_eliminates_false_sec_warnings(
    tmp_path: Path, monkeypatch
):
    from tools.market.adapters.equity_corpus_adapter import EquityCorpusAdapter
    from tools.market.adapters.equity_vault_query_adapter import EquityVaultQueryAdapter
    from tools.market.notebooklm.market import format_structured_appendix

    query = EquityVaultQueryAdapter(vault_path=tmp_path)
    monkeypatch.setattr(query, "get_detail", lambda ticker: {"ticker": ticker, "quant_signals": {}})
    monkeypatch.setattr(query, "_sidecar_files", lambda ticker: [])
    monkeypatch.setattr(query, "get_news", lambda ticker: None)
    monkeypatch.setattr(EquityCorpusAdapter, "_load_local_promise_scores", lambda *a: None)

    sample_insider_db = {
        "ticker": "FTNT",
        "source_provenance": "SEC_FORM4_XML",
        "total_rows": 1,
        "open_market_buy_count": 0,
        "open_market_sale_count": 1,
        "transactions": [{"accession_number": "0001-26-0001", "has_raw_xml": True}],
    }
    adapter = EquityCorpusAdapter(
        query_adapter=query,
        financials_provider=lambda ticker, mkt: {"provider": "edgartools", "income_statement": [{"rev": 100}]},
        insider_db_provider=lambda ticker: sample_insider_db,
    )
    snap = adapter.capture_snapshot("FTNT", market="US")
    warnings = snap.metadata.get("warnings") or []
    assert not any("SEC EDGAR financial statements not cached" in w for w in warnings)
    assert not any("SEC Form 4 insider transactions not cached" in w for w in warnings)
    assert snap.metadata["has_sec_filings"] is True
    assert snap.metadata["has_sec_data"] is True
    assert snap.metadata["has_insider_trades"] is True

    app_md = format_structured_appendix(snap)
    app_json = json.loads(app_md.split("```json\n", 1)[1].rsplit("\n```", 1)[0])
    assert app_json["insider_filings"] == sample_insider_db
    assert "insider_db" not in app_json
