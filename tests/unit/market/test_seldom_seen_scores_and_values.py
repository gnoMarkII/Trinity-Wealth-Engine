"""Cases that no recorded stock and no other test goes through (every figure here is made up)."""
import pytest

from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import (
    AnalysisEvidenceSnapshot, EarningsGuidanceContext, PiotroskiFScoreBreakdown, QuantSignals, ReverseDCFResult, TacticalSetup,
)
from tools.market.dcf_valuation import compute_institutional_reverse_dcf
from tools.market.equity_rules_engine import compute_deterministic_scorecard


def _signals(**other):
    return QuantSignals(**{"ticker": "EXMP", "market": "US", "evaluated_at": "2026-12-30T00:00:00Z", "quality_score": 70.0, **other})


def _card(signals=None, **other):
    return compute_deterministic_scorecard("EXMP", "US", signals or _signals(), **other)[0]


@pytest.mark.parametrize("margin, growth, score", [
    ("stable", None, 70.0), ("contracting", None, 35.0), (None, 20.0, 95.0), (None, 10.0, 80.0), (None, 5.0, 60.0), (None, -3.0, 30.0),
    ("stable", 25.0, 82.5),
])
def test_what_the_managers_expect_is_the_whole_score_when_no_analyst_says_anything(margin, growth, score):
    card = _card(guidance=EarningsGuidanceContext(operating_margin_trajectory=margin, revenue_growth_guidance_pct=growth))
    assert (card.management_guidance_score, card.guidance_expectation_score, card.analyst_expectations_score) == (score, score, None)


def test_the_consensus_kept_with_the_evidence_counts_when_there_are_no_revisions():
    evidence = AnalysisEvidenceSnapshot.model_construct(derived_features={"consensus_expectation": {"eps_momentum_score": 64.0}})
    signals = _signals()
    signals.evidence_snapshot = evidence
    assert _card(signals).analyst_expectations_score == 64.0
    evidence.derived_features["consensus_expectation"] = {}
    assert _card(signals).guidance_expectation_score is None


@pytest.mark.parametrize("pullback, breakout, reward, eligible, score, reason", [
    ("unavailable", "eligible", 1.5, True, 90.0, "breakout_eligible"),
    ("below_stop", "eligible", 1.4, True, 10.0, "setup_expired_or_below_stop"),
    ("unavailable", "pre_trigger", None, False, 55.0, "pre_trigger_structure_intact"),
    ("between_zone_and_target", "expired", None, False, 35.0, "between_buy_zone_and_target"),
    ("at_or_above_target", "chased", None, False, 20.0, "breakout_chased_and_pullback_above_target"),
    ("between_zone_and_target", "chased", None, False, 20.0, "breakout_chased"),
    ("at_or_above_target", "expired", None, False, 25.0, "pullback_above_target"),
    ("unavailable", "expired", None, False, 10.0, "setup_expired_or_below_stop"),
    ("unavailable", "eligible", None, False, 35.0, "tactical_non_actionable"),
])
def test_how_ready_the_price_is(pullback, breakout, reward, eligible, score, reason):
    card = _card(tactical=TacticalSetup(
        price_stage="STAGE_1_BASE", current_price=50.0, pullback_entry_status=pullback, breakout_entry_status=breakout,
        breakout_current_rr=reward, breakout_entry_eligible=eligible,
    ))
    assert (card.setup_readiness_score, card.execution_score_breakdown["setup_reason"]) == (score, reason)
    assert card.execution_readiness_score == round((65.0 + score) / 20, 1)


@pytest.mark.parametrize("quality, stance", [(49.0, "REDUCE"), (50.0, "HOLD_WAIT"), (64.0, "HOLD_WAIT"), (65.0, "ACCUMULATE_ON_DIP")])
@pytest.mark.parametrize("dcf", [None, ReverseDCFResult(status="available", is_eligible=True, upside_12m_pct=5.0)])
def test_the_stance_follows_the_business_with_and_without_a_value(quality, stance, dcf):
    card = _card(
        _signals(quality_score=quality), dcf=dcf,
        tactical=TacticalSetup(price_stage="STAGE_2_MARKUP", current_price=50.0, breakout_entry_status="chased"),
        guidance=EarningsGuidanceContext(status="partial"),
    )
    assert (card.business_conviction_score, card.action_stance) == (quality / 10, stance)
    assert (card.investment_conviction_score is None) is (dcf is None)


def test_a_score_out_of_some_of_the_nine_is_counted_against_those():
    unknown = dict.fromkeys((
        "delta_leverage_improved", "delta_liquidity_improved", "no_share_dilution", "delta_gross_margin_improved", "delta_asset_turnover_improved",
    ))
    card = _card(piotroski=PiotroskiFScoreBreakdown(
        f_score=3, roa_positive=True, cfo_positive=True, accrual_quality=True, delta_roa_positive=False, **unknown,
    ))
    assert card.fundamental_quality_score == 75.0


def _observed(key, value, **other):
    return MarketObservable(
        observable_id=key, asset_bucket="fixed_income", region="TH", indicator="x", value=str(value), unit="%",
        observed_at="2026-12-28", source_file="t", **other,
    )


def _value(**other):
    return compute_institutional_reverse_dcf(**{
        "ticker": "EXMP", "market": "US", "current_price": 50.0, "shares_outstanding": 1e8, "base_revenue": 2e9,
        "base_ebit_margin_pct": 20.0, "beta": 1.0, "total_debt": 5e8, "interest_expense": 2e7, "sector": "Industrials",
        "base_roic_pct": 15.0, "forecast_revenue_growth_pct": 6.0, "macro_registry": {}, **other,
    })


def test_a_thai_share_is_valued_with_thai_rates_and_the_risk_of_the_country():
    rates = {
        "obs_th_gov_yield_10y": _observed("obs_th_gov_yield_10y", 2.1), "obs_th_crp": _observed("obs_th_crp", 1.9),
        "obs_capm_erp": _observed("obs_capm_erp", 4.0),
    }
    value, flags = _value(market="TH", macro_registry=rates)
    used = value.fixed_parameters
    assert (used["risk_free_rate_pct"], used["erp_pct"], used["cost_of_equity_pct"], used["amounts_currency"]) == (2.1, 5.9, 8.0, "THB")
    assert used["observable_refs"] == ["obs_th_gov_yield_10y", "obs_capm_erp"]
    assert used["terminal_growth_pct"] == 2.1 and not [flag for flag in flags if flag.startswith("hardcoded")]


@pytest.mark.parametrize("rates", [{}, {
    "obs_th_gov_yield_10y": _observed("obs_th_gov_yield_10y", 9.0, is_valid=False), "obs_th_crp": _observed("obs_th_crp", 9.0, is_valid=False),
}])
def test_a_thai_share_without_usable_rates_says_that_fixed_ones_were_used(rates):
    value, flags = _value(market="TH", macro_registry=rates)
    assert value.fixed_parameters["risk_free_rate_pct"] == 2.75
    assert flags[:2] == ["hardcoded_th_risk_free:dcf", "hardcoded_country_risk_premium:dcf"]


def test_an_american_share_without_a_rate_says_that_a_fixed_one_was_used():
    value, flags = _value()
    assert value.fixed_parameters["risk_free_rate_pct"] == 4.25 and flags[0] == "hardcoded_us_risk_free:dcf"


def test_the_growth_that_the_price_asks_for_gives_the_price_back():
    value, _ = _value(current_price=40.0)
    assert value.solver_status == "converged"
    again, _ = _value(current_price=40.0, forecast_revenue_growth_pct=value.market_implied_growth_pct)
    assert again.intrinsic_value_today == pytest.approx(40.0, abs=0.05)


@pytest.mark.parametrize("price, growth, note", [
    (0.5, -20.0, "implied_growth_below_lower_bound:dcf"), (5000.0, 60.0, "implied_growth_above_upper_bound:dcf"),
])
def test_a_price_that_no_growth_explains_stops_at_the_limit(price, growth, note):
    value, flags = _value(current_price=price)
    assert (value.solver_status, value.market_implied_growth_pct) == ("bounded_extreme", growth)
    assert note in flags and value.market_implied_margin_pct is None
