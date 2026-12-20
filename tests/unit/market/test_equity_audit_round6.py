"""Round 6 equity audit regressions (2026-12-19).

1. Reverse DCF reinvestment: ROIC on operating capital, EBITA margin basis and a year-1
   reinvestment anchored on TTM cash after SBC (serial acquirers such as ROP were valued at
   ~17 % of price; AI-capex names such as GOOGL were projected at 6x their actual FCF).
2. Asset-light financials (V/MA/PYPL, exchanges, rating agencies) get the industrial models;
   lenders filed under the same Yahoo industry (COF/SYF/AXP) stay excluded.
3. A deeply overvalued name no longer earns ACCUMULATE_ON_DIP from Stage 2 alone.
"""
from typing import List

import pytest

from core.equity_analytics.sector_policy import (
    is_asset_light_financial,
    is_balance_sheet_business,
    is_balance_sheet_sector,
)
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import (
    HistoricalFinancialItem,
    PiotroskiFScoreBreakdown,
    QuantSignals,
    ReverseDCFResult,
    TacticalSetup,
)
from tools.market.dcf_valuation import (
    _calculate_per_share_value,
    compute_institutional_reverse_dcf,
    is_dcf_excluded_sector,
)
from tools.market.equity_rules_engine import compute_deterministic_scorecard
from tools.market.financial_autopsy import FinancialAutopsyPeriod, calculate_piotroski_f_score


def _hist(rows: List[tuple]) -> List[HistoricalFinancialItem]:
    return [
        HistoricalFinancialItem(
            fiscal_year=year, revenue=rev, ebit=ebit, ebit_margin_pct=round(ebit / rev * 100, 2),
            depreciation=da, capex=capex, fcf=fcf,
        )
        for year, rev, ebit, da, capex, fcf in rows
    ]


# ROP-like: amortisation-heavy acquirer whose FCF exceeds EBIT every year.
ROP_HISTORY = _hist([
    ("2023A", 6_177.8e6, 1_745.2e6, 755.2e6, 108.0e6, 1_927.1e6),
    ("2024A", 7_039.2e6, 1_996.8e6, 812.8e6, 111.0e6, 2_282.2e6),
    ("2025A", 7_902.5e6, 2_235.4e6, 898.2e6, 104.7e6, 2_435.6e6),
])


def _obs(oid: str, indicator: str, value: str, bucket: str) -> MarketObservable:
    return MarketObservable(
        observable_id=oid, asset_bucket=bucket, region="US", indicator=indicator, value=value,
        unit="%", observed_at="2026-12-18", source_file="test", provider="test", is_valid=True,
    )


MACRO = {
    "obs_dgs10": _obs("obs_dgs10", "DGS10", "4.50", "fixed_income"),
    "obs_capm_erp": _obs("obs_capm_erp", "ERP_GSPC", "5.00", "equities"),
}


# ---------------------------------------------------------------------------
# 1. Reverse DCF reinvestment (stage B: cash-anchored path replaced the historical cap)
# ---------------------------------------------------------------------------

ACQUIRER = dict(
    ticker="ROPX", market="US", current_price=455.0, shares_outstanding=99_036_429.0,
    base_revenue=7_902.5e6, base_ebit_margin_pct=28.3, beta=0.8, total_debt=9_000e6,
    cash_and_equivalents=300e6, macro_registry=MACRO, sector="Technology",
    forecast_revenue_growth_pct=9.0, base_roic_pct=30.0, historical_financials=ROP_HISTORY,
)


def test_projection_year1_uses_anchor_and_converges_on_fundamental_rate():
    common = dict(
        revenue_growth=0.10, ebit_margin=0.28, base_revenue=8e9, tax_rate=0.21, reinvestment_rate=0.10,
        wacc_dec=0.10, g_terminal=0.025, net_cash_debt=-8e9, shares_out=1e8, staged_fade=True, base_roic=0.25,
    )
    _, free, _, _, _ = _calculate_per_share_value(**common)
    _, anchored, _, _, _ = _calculate_per_share_value(**common, anchor_reinvestment_rate=0.85)

    def rate(p):
        return p.projected_reinvestment_currency / p.projected_nopat

    assert rate(anchored[0]) == pytest.approx(0.85, abs=0.01)
    assert rate(anchored[4]) == pytest.approx(rate(free[4]), abs=0.01)
    assert rate(anchored[0]) > rate(anchored[1]) > rate(anchored[2]) > rate(anchored[3])


def test_reverse_dcf_anchor_follows_ttm_cash_after_sbc():
    heavy_capex, flags = compute_institutional_reverse_dcf(**ACQUIRER, ttm_fcf_after_sbc=-500e6)
    cash_rich, _ = compute_institutional_reverse_dcf(**ACQUIRER, ttm_fcf_after_sbc=2_300e6)
    assert "reinvestment_cash_anchored:dcf" in flags
    assert heavy_capex.fixed_parameters["anchor_reinvestment_rate_pct"] == 90.0  # bounded
    assert heavy_capex.explicit_forecast_5y[0].projected_fcf < cash_rich.explicit_forecast_5y[0].projected_fcf
    assert heavy_capex.intrinsic_value_today < cash_rich.intrinsic_value_today
    assert heavy_capex.market_implied_growth_pct > cash_rich.market_implied_growth_pct


def test_reverse_dcf_without_ttm_fcf_keeps_fundamental_rate():
    result, flags = compute_institutional_reverse_dcf(**ACQUIRER)
    assert "reinvestment_cash_anchored:dcf" not in flags
    assert result.fixed_parameters["anchor_reinvestment_rate_pct"] is None


def test_reverse_dcf_anchor_on_thin_margin_uses_floored_nopat():
    thin = {**ACQUIRER, "base_ebit_margin_pct": 0.5}
    result, flags = compute_institutional_reverse_dcf(**thin, ttm_fcf_after_sbc=100e6)
    assert "reinvestment_cash_anchored:dcf" in flags  # margin floored at 1 %, NOPAT still positive
    assert result.fixed_parameters["anchor_reinvestment_rate_pct"] == 0.0  # FCF above NOPAT


def test_ebita_addback_raises_value_but_keeps_reported_margin():
    base, _ = compute_institutional_reverse_dcf(**ACQUIRER)
    ebita, flags = compute_institutional_reverse_dcf(**ACQUIRER, acquired_amortization_pct=10.5)
    assert "ebita_margin_basis:dcf" in flags
    assert ebita.intrinsic_value_today > base.intrinsic_value_today
    assert ebita.reported_ebit_margin_pct == base.reported_ebit_margin_pct == 28.3
    # The kill-switch falsifier reads base_ebit_margin_pct as the GAAP margin: it must stay reported.
    assert ebita.fixed_parameters["base_ebit_margin_pct"] == pytest.approx(28.3)
    assert ebita.fixed_parameters["projection_margin_pct"] == pytest.approx(38.8)
    assert ebita.fixed_parameters["acquired_amortization_pct"] == 10.5


def test_negative_or_missing_addback_is_ignored():
    base, _ = compute_institutional_reverse_dcf(**ACQUIRER)
    for addback in (None, -3.0, float("nan")):
        other, flags = compute_institutional_reverse_dcf(**ACQUIRER, acquired_amortization_pct=addback)
        assert "ebita_margin_basis:dcf" not in flags
        assert other.intrinsic_value_today == base.intrinsic_value_today


# ---------------------------------------------------------------------------
# 2. Asset-light financials
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ticker", ["V", "MA", "PYPL", "SPGI", "MCO", "ICE", "CME", "v"])
def test_asset_light_financials_get_industrial_models(ticker):
    assert is_asset_light_financial(ticker)
    assert is_balance_sheet_business("Financial Services", ticker) is False
    assert is_dcf_excluded_sector("Financial Services", ticker) is False


@pytest.mark.parametrize("ticker", ["COF", "SYF", "AXP", "JPM", None])
def test_lenders_stay_excluded(ticker):
    assert is_balance_sheet_business("Financial Services", ticker) is True
    assert is_dcf_excluded_sector("Financial Services", ticker) is True


def test_sector_only_predicate_unchanged():
    assert is_balance_sheet_sector("Financial Services") is True
    assert is_balance_sheet_business("Technology", "V") is False
    assert is_balance_sheet_business("Real Estate", "PLD") is True


def test_piotroski_follows_the_same_predicate():
    periods = [
        FinancialAutopsyPeriod(fiscal_period_end="2025-09-30", net_income=20e9, operating_cash_flow=23e9, total_assets=95e9),
        FinancialAutopsyPeriod(fiscal_period_end="2024-09-30", net_income=19e9, operating_cash_flow=20e9, total_assets=94e9),
    ]
    assert calculate_piotroski_f_score(periods, sector="Financial Services", ticker="V").status != "not_applicable"
    assert calculate_piotroski_f_score(periods, sector="Financial Services", ticker="COF").status == "not_applicable"


def test_reverse_dcf_values_card_network_but_not_lender():
    kwargs = dict(
        market="US", current_price=430.0, shares_outstanding=1.95e9, base_revenue=40e9,
        base_ebit_margin_pct=60.0, beta=0.9, macro_registry=MACRO, sector="Financial Services",
    )
    visa, _ = compute_institutional_reverse_dcf(ticker="V", **kwargs)
    lender, lender_flags = compute_institutional_reverse_dcf(ticker="COF", **kwargs)
    assert visa.status == "available" and visa.intrinsic_value_today is not None
    assert lender.status == "not_applicable"
    assert "sector_excluded_from_dcf:reverse_dcf" in lender_flags or lender.is_eligible is False


# ---------------------------------------------------------------------------
# 3. Stance gate
# ---------------------------------------------------------------------------

def _scorecard_with_upside(upside: float):
    signals = QuantSignals(
        ticker="TST", market="US", currency="USD", company_name="Test Co", as_of_date="2026-12-19",
        evaluated_at="2026-12-19T10:00:00Z", quality_score=76.0, roic_pct=15.0, ocf_to_net_income=0.85,
        eps_revision_net_30d=40,
    )
    dcf = ReverseDCFResult(
        status="available", is_eligible=True, is_actionable=True, target_price_12m=100.0,
        upside_12m_pct=upside, market_implied_growth_pct=12.0,
    )
    tactical = TacticalSetup(
        status="available", price_stage="STAGE_2_MARKUP", current_price=172.78, atr_14=6.14,
        key_support_level=154.46, key_resistance_level=169.91, buy_zone_min=154.46, buy_zone_max=157.53,
        invalidation_stop_loss=149.855, tactical_target_price=169.91, current_rr_ratio=None,
        pullback_entry_status="at_or_above_target", is_in_buy_zone=False, breakout_trigger_price=170.524,
        breakout_target_price=184.032, breakout_stop_loss=163.770, breakout_planned_rr=2.00,
        breakout_current_rr=1.25, max_breakout_chase_price=173.594, breakout_entry_status="chased",
        breakout_entry_eligible=False,
    )
    scorecard, _, _ = compute_deterministic_scorecard(
        ticker="TST", market="US", quant_signals=signals,
        piotroski=PiotroskiFScoreBreakdown(status="available", f_score=8), dcf=dcf, tactical=tactical,
    )
    return scorecard


def test_deeply_overvalued_stage2_name_waits_instead_of_dip_buy():
    scorecard = _scorecard_with_upside(-35.0)
    assert scorecard.business_conviction_score >= 6.5
    assert scorecard.action_stance == "HOLD_WAIT"
    assert "-35.0%" in scorecard.action_stance_reason


def test_fairly_valued_stage2_name_keeps_dip_buy_plan():
    assert _scorecard_with_upside(-5.0).action_stance == "ACCUMULATE_ON_DIP"


def test_overvalued_name_in_buy_zone_does_not_get_buy_now():
    # Stage E: the valuation gate covers ACCUMULATE_NOW too (it used to cover the dip plan only).
    import tools.market.equity_rules_engine as engine
    from core.equity_analytics.valuation_bands import OVERVALUED_UPSIDE_PCT, upside_verdict

    assert engine.OVERVALUED_UPSIDE_PCT == OVERVALUED_UPSIDE_PCT == -15.0
    assert upside_verdict(-15.1) == "overvalued" and upside_verdict(-15.0) == "fairly_valued"
    signals = QuantSignals(
        ticker="TST", market="US", currency="USD", company_name="Test Co", as_of_date="2026-12-19",
        evaluated_at="2026-12-19T10:00:00Z", quality_score=90.0, roic_pct=30.0, ocf_to_net_income=1.1,
        eps_revision_net_30d=40,
    )
    tactical = TacticalSetup(
        status="available", price_stage="STAGE_1_BASE", current_price=155.0, atr_14=6.14,
        key_support_level=154.46, key_resistance_level=169.91, buy_zone_min=154.0, buy_zone_max=157.5,
        invalidation_stop_loss=149.855, tactical_target_price=169.91, current_rr_ratio=2.5,
        pullback_entry_status="in_buy_zone", is_in_buy_zone=True,
    )

    def stance(upside):
        dcf = ReverseDCFResult(
            status="available", is_eligible=True, is_actionable=True, target_price_12m=100.0,
            upside_12m_pct=upside, market_implied_growth_pct=6.0,
        )
        card, _, _ = compute_deterministic_scorecard(
            ticker="TST", market="US", quant_signals=signals,
            piotroski=PiotroskiFScoreBreakdown(status="available", f_score=9), dcf=dcf, tactical=tactical,
        )
        return card

    overvalued = stance(-40.0)
    assert overvalued.action_stance == "HOLD_WAIT"
    assert "-40.0%" in overvalued.action_stance_reason
    assert stance(40.0).action_stance == "ACCUMULATE_NOW"  # same setup, fair valuation: buy now


def test_overvalued_breakout_blocked_at_moderate_business_conviction():
    # The gate no longer needs business conviction >= 6.5: moderate-conviction names with a strong
    # investment score could reach BREAKOUT_BUY / ACCUMULATE_NOW past it.
    signals = QuantSignals(
        ticker="TST", market="US", currency="USD", company_name="Test Co", as_of_date="2026-12-19",
        evaluated_at="2026-12-19T10:00:00Z", quality_score=30.0, roic_pct=8.0, ocf_to_net_income=0.9,
        eps_revision_net_30d=0,
    )
    tactical = TacticalSetup(
        status="available", price_stage="STAGE_2_MARKUP", current_price=171.0, atr_14=6.14,
        key_support_level=154.46, key_resistance_level=169.91, buy_zone_min=154.46, buy_zone_max=157.53,
        invalidation_stop_loss=149.855, tactical_target_price=169.91, current_rr_ratio=None,
        pullback_entry_status="at_or_above_target", is_in_buy_zone=False, breakout_trigger_price=170.524,
        breakout_target_price=190.0, breakout_stop_loss=166.0, breakout_planned_rr=4.0,
        breakout_current_rr=3.8, max_breakout_chase_price=173.594, breakout_entry_status="eligible",
        breakout_entry_eligible=True,
    )

    def card(upside):
        dcf = ReverseDCFResult(
            status="available", is_eligible=True, is_actionable=True, target_price_12m=100.0,
            upside_12m_pct=upside, market_implied_growth_pct=6.0,
        )
        c, _, _ = compute_deterministic_scorecard(
            ticker="TST", market="US", quant_signals=signals,
            piotroski=PiotroskiFScoreBreakdown(status="available", f_score=6), dcf=dcf, tactical=tactical,
        )
        return c

    blocked = card(-40.0)
    assert 5.0 <= blocked.business_conviction_score < 6.5
    assert blocked.action_stance == "HOLD_WAIT" and "-40.0%" in blocked.action_stance_reason
    assert card(40.0).action_stance == "BREAKOUT_BUY"  # same setup, fair valuation


# ---------------------------------------------------------------------------
# 4. Solver at its bound: price outside what the DCF can explain
# ---------------------------------------------------------------------------

def _card_with_reverse(upside: float, implied_g: float, solver_status: str):
    signals = QuantSignals(
        ticker="TST", market="US", currency="USD", company_name="Test Co", as_of_date="2026-12-19",
        evaluated_at="2026-12-19T10:00:00Z", quality_score=90.0, roic_pct=30.0, ocf_to_net_income=1.1,
        eps_revision_net_30d=40,
    )
    tactical = TacticalSetup(
        status="available", price_stage="STAGE_1_BASE", current_price=155.0, atr_14=6.14,
        key_support_level=154.46, key_resistance_level=169.91, buy_zone_min=154.0, buy_zone_max=157.5,
        invalidation_stop_loss=149.855, tactical_target_price=169.91, current_rr_ratio=2.5,
        pullback_entry_status="in_buy_zone", is_in_buy_zone=True,
    )
    dcf = ReverseDCFResult(
        status="available", is_eligible=True, is_actionable=True, target_price_12m=100.0,
        upside_12m_pct=upside, market_implied_growth_pct=implied_g, solver_status=solver_status,
    )
    card, _, _ = compute_deterministic_scorecard(
        ticker="TST", market="US", quant_signals=signals,
        piotroski=PiotroskiFScoreBreakdown(status="available", f_score=9), dcf=dcf, tactical=tactical,
    )
    return card


def test_price_below_dcf_range_caps_valuation_score_at_neutral():
    solved = _card_with_reverse(150.0, -12.0, "converged")
    bounded = _card_with_reverse(150.0, -20.0, "bounded_extreme")
    assert solved.valuation_margin_score == 90.0  # (95 + 85) / 2
    assert bounded.valuation_margin_score == 60.0
    assert "valuation_capped_price_below_dcf_range:scorecard" in bounded.data_quality_flags
    assert bounded.investment_conviction_score < solved.investment_conviction_score


def test_price_above_dcf_range_keeps_score_and_explains_the_wait():
    bounded = _card_with_reverse(-80.0, 60.0, "bounded_extreme")
    solved = _card_with_reverse(-80.0, 45.0, "converged")
    assert bounded.valuation_margin_score == solved.valuation_margin_score == 30.0  # direction is robust
    assert "price_above_dcf_range:scorecard" in bounded.data_quality_flags
    assert bounded.action_stance == "HOLD_WAIT"
    assert "อธิบายได้" in bounded.action_stance_reason and "อธิบายได้" not in solved.action_stance_reason


def test_solver_bounds_come_from_the_shared_policy():
    from core.equity_analytics.valuation_bands import IMPLIED_GROWTH_LOWER_BOUND_PCT, IMPLIED_GROWTH_UPPER_BOUND_PCT

    assert (IMPLIED_GROWTH_LOWER_BOUND_PCT, IMPLIED_GROWTH_UPPER_BOUND_PCT) == (-20.0, 60.0)


# ---------------------------------------------------------------------------
# 5. HOLD_WAIT reason names the real block
# ---------------------------------------------------------------------------

def _hold_card(stage: str, in_zone: bool, quality: float):
    signals = QuantSignals(
        ticker="TST", market="US", currency="USD", company_name="Test Co", as_of_date="2026-12-19",
        evaluated_at="2026-12-19T10:00:00Z", quality_score=quality, roic_pct=30.0 if quality > 50 else 8.0,
        ocf_to_net_income=1.0, eps_revision_net_30d=40 if quality > 50 else 0,
    )
    tactical = TacticalSetup(
        status="available", price_stage=stage, current_price=155.0, atr_14=6.14,
        key_support_level=154.46, key_resistance_level=169.91, buy_zone_min=154.0, buy_zone_max=157.5,
        invalidation_stop_loss=149.855, tactical_target_price=169.91, current_rr_ratio=2.6 if in_zone else None,
        pullback_entry_status="in_buy_zone" if in_zone else "between_zone_and_target", is_in_buy_zone=in_zone,
    )
    dcf = ReverseDCFResult(
        status="available", is_eligible=True, is_actionable=True, target_price_12m=100.0,
        upside_12m_pct=-5.0, market_implied_growth_pct=25.0,
    )
    card, _, _ = compute_deterministic_scorecard(
        ticker="TST", market="US", quant_signals=signals,
        piotroski=PiotroskiFScoreBreakdown(status="available", f_score=8 if quality > 50 else 6), dcf=dcf,
        tactical=tactical,
    )
    return card


def test_strong_business_in_markdown_says_trend_not_conviction():
    card = _hold_card("STAGE_4_MARKDOWN", in_zone=False, quality=90.0)
    assert card.business_conviction_score >= 6.5 and card.action_stance == "HOLD_WAIT"
    assert "Stage 4" in card.action_stance_reason and "ปานกลาง" not in card.action_stance_reason


def test_strong_business_in_buy_zone_explains_missing_buy_now():
    card = _hold_card("STAGE_3_DISTRIBUTION", in_zone=True, quality=90.0)
    assert card.action_stance == "HOLD_WAIT"
    assert "Stage 3" in card.action_stance_reason and "Buy Zone" in card.action_stance_reason


def test_moderate_conviction_keeps_moderate_reason():
    card = _hold_card("STAGE_4_MARKDOWN", in_zone=False, quality=30.0)
    assert 5.0 <= card.business_conviction_score < 6.5 and card.action_stance == "HOLD_WAIT"
    assert "ปานกลาง" in card.action_stance_reason
