"""Unit tests for deterministic scorecard action stance gating and rules engine."""
import pytest
from schemas.micro_quant_schemas import (
    AtomicMarketSnapshot,
    BankValueBasis,
    DCFResult,
    DCFScenario,
    DeterministicScorecard,
    QuantSignals,
    ReverseDCFResult,
    TacticalSetup,
    EarningsGuidanceContext,
)
from tools.market.financial_autopsy import PiotroskiFScoreBreakdown
from tools.market.equity_rules_engine import compute_deterministic_scorecard


def _mock_quant_signals(ticker="FTNT", market="US"):
    return QuantSignals(
        ticker=ticker,
        market=market,
        quality_score=90.0,
        value_score=52.5,
        growth_score=80.0,
        momentum_score=75.0,
        dividend_score=50.0,
        roic_pct=25.0,
        eps_revision_net_30d=3,
        beta=1.1,
        volatility_pct=28.0,
        mdd_pct=-15.0,
        evaluated_at="2026-08-30T12:00:00Z",
        data_quality_flags=[],
    )


def test_ftnt_at_166_is_accumulate_on_dip_not_accumulate_now():
    """FTNT at $166.00 has R:R = 0.24:1 and is outside buy zone ($154.46-$157.53). Must be ACCUMULATE_ON_DIP."""
    signals = _mock_quant_signals()
    piotroski = PiotroskiFScoreBreakdown(status="available", f_score=8)
    reverse_dcf = ReverseDCFResult(
        status="available",
        is_eligible=True,
        target_price_12m=157.7,
        upside_12m_pct=-5.0,
        market_implied_growth_pct=16.48,
        valuation_verdict="fairly_valued",
        reported_ebit_margin_pct=33.86,
    )
    guidance = EarningsGuidanceContext(
        status="available",
        guidance_status="provided",
        operating_margin_trajectory="expanding",
        management_stance="confident",
    )
    tactical = TacticalSetup(
        status="available",
        price_stage="STAGE_2_MARKUP",
        current_price=166.0,
        atr_14=6.14,
        key_support_level=154.46,
        key_resistance_level=169.91,
        buy_zone_min=154.46,
        buy_zone_max=157.53,
        invalidation_stop_loss=149.85,
        tactical_target_price=169.91,
        current_rr_ratio=0.24,
        is_in_buy_zone=False,
        breakout_trigger_price=170.52,
        breakout_target_price=184.03,
        breakout_stop_loss=163.77,
        breakout_planned_rr=2.00,
        breakout_current_rr=None,
    )

    scorecard, falsifiers, flags = compute_deterministic_scorecard(
        ticker="FTNT",
        market="US",
        quant_signals=signals,
        piotroski=piotroski,
        dcf=reverse_dcf,
        guidance=guidance,
        tactical=tactical,
    )

    assert scorecard.action_stance == "ACCUMULATE_ON_DIP"
    assert scorecard.action_stance_reason is not None
    assert "0.24:1" in scorecard.action_stance_reason or "Buy Zone" in scorecard.action_stance_reason


def test_ftnt_at_172_is_accumulate_on_dip_due_to_low_breakout_rr():
    """FTNT at $172.78 is above trigger $170.52, but Breakout Current R:R is 1.25:1 (< 1.50). Must be ACCUMULATE_ON_DIP."""
    signals = _mock_quant_signals()
    piotroski = PiotroskiFScoreBreakdown(status="available", f_score=8)
    reverse_dcf = ReverseDCFResult(
        status="available",
        is_eligible=True,
        target_price_12m=157.7,
        upside_12m_pct=-5.0,
        market_implied_growth_pct=16.48,
        valuation_verdict="fairly_valued",
        reported_ebit_margin_pct=33.86,
    )
    guidance = EarningsGuidanceContext(
        status="available",
        guidance_status="provided",
        operating_margin_trajectory="expanding",
        management_stance="confident",
    )
    tactical = TacticalSetup(
        status="available",
        price_stage="STAGE_2_MARKUP",
        current_price=172.78,
        atr_14=6.14,
        key_support_level=154.46,
        key_resistance_level=169.91,
        buy_zone_min=154.46,
        buy_zone_max=157.53,
        invalidation_stop_loss=149.85,
        tactical_target_price=169.91,
        current_rr_ratio=None,
        is_in_buy_zone=False,
        breakout_trigger_price=170.524,
        breakout_target_price=184.032,
        breakout_stop_loss=163.770,
        breakout_planned_rr=2.00,
        breakout_current_rr=1.25,
    )

    scorecard, falsifiers, flags = compute_deterministic_scorecard(
        ticker="FTNT",
        market="US",
        quant_signals=signals,
        piotroski=piotroski,
        dcf=reverse_dcf,
        guidance=guidance,
        tactical=tactical,
    )

    assert scorecard.action_stance == "ACCUMULATE_ON_DIP"
    assert scorecard.action_stance != "BREAKOUT_BUY"


def test_valid_breakout_buy_passes_gating():
    """Stock entering breakout trigger with R:R >= 1.50 gets BREAKOUT_BUY."""
    signals = _mock_quant_signals()
    piotroski = PiotroskiFScoreBreakdown(status="available", f_score=8)
    reverse_dcf = ReverseDCFResult(
        status="available",
        target_price_12m=200.0,
        upside_12m_pct=25.0,
        valuation_verdict="undervalued",
        reported_ebit_margin_pct=30.0,
    )
    guidance = EarningsGuidanceContext(
        status="available",
        guidance_status="provided",
        management_stance="confident",
    )
    tactical = TacticalSetup(
        status="available",
        price_stage="STAGE_2_MARKUP",
        current_price=170.60,
        atr_14=6.14,
        key_support_level=154.46,
        key_resistance_level=169.91,
        buy_zone_min=154.46,
        buy_zone_max=157.53,
        invalidation_stop_loss=149.85,
        tactical_target_price=169.91,
        breakout_trigger_price=170.524,
        breakout_target_price=184.032,
        breakout_stop_loss=163.770,
        breakout_planned_rr=2.00,
        breakout_current_rr=1.97,
        breakout_entry_eligible=True,
    )

    scorecard, falsifiers, flags = compute_deterministic_scorecard(
        ticker="FTNT",
        market="US",
        quant_signals=signals,
        piotroski=piotroski,
        dcf=reverse_dcf,
        guidance=guidance,
        tactical=tactical,
    )

    assert scorecard.action_stance == "BREAKOUT_BUY"
    assert "Breakout R:R 1.97:1" in (scorecard.action_stance_reason or "")


def test_insufficient_data_when_tactical_unavailable():
    """When tactical setup is unavailable or coverage is low, stance must be INSUFFICIENT_DATA."""
    signals = _mock_quant_signals()
    scorecard, _, _ = compute_deterministic_scorecard(
        ticker="UNK",
        market="US",
        quant_signals=signals,
        tactical=None,
    )
    assert scorecard.action_stance == "INSUFFICIENT_DATA"


def _stage_two(price=50.0):
    return TacticalSetup(
        status="available", price_stage="STAGE_2_MARKUP", current_price=price, atr_14=1.0, key_support_level=45.0,
        key_resistance_level=52.0, buy_zone_min=45.0, buy_zone_max=46.0, invalidation_stop_loss=43.0,
        tactical_target_price=52.0, current_rr_ratio=0.3, is_in_buy_zone=False,
    )


def _scored(dcf, **other):
    signals = _mock_quant_signals("EXMP").model_copy(update=other)
    guidance = EarningsGuidanceContext(status="available", guidance_status="provided", management_stance="confident")
    return compute_deterministic_scorecard(
        "EXMP", "US", signals, PiotroskiFScoreBreakdown(status="available", f_score=8), dcf, guidance, _stage_two(),
    )


def _scorecard_with(dcf, **other):
    return _scored(dcf, **other)[0]


@pytest.mark.parametrize("model, name", [("justified_pbv", "Justified P/BV"), ("ddm_yield_spread", "DDM")])
def test_a_bank_or_property_company_far_above_its_value_is_no_dip_plan(model, name):
    def stance(upside):
        return _scorecard_with(ReverseDCFResult(
            status="not_applicable", is_eligible=False, alternative_valuation_model=model, alternative_upside_12m_pct=upside,
        ))

    dear = stance(-70.0)
    assert (dear.action_stance, dear.stance_mode) == ("HOLD_WAIT", "wait")
    assert name in dear.action_stance_reason and "-70.0%" in dear.action_stance_reason and "Reverse DCF" not in dear.action_stance_reason
    assert stance(-15.0).action_stance == stance(10.0).action_stance == "ACCUMULATE_ON_DIP"


def _lender(*, upside=None, value=None, disagree=False, withheld=None):
    return ReverseDCFResult(
        status="not_applicable", is_eligible=False, alternative_valuation_model="justified_pbv" if value else None,
        alternative_upside_12m_pct=upside, alternative_intrinsic_value=value, alternative_withheld_reason=withheld,
        bank_value_basis=BankValueBasis(
            country="สมมติ", country_risk_premium_pct=1.0, risk_free_rate_pct=4.0, equity_risk_premium_pct=5.0, values_disagree=disagree,
        ),
    )


@pytest.mark.parametrize("upside, disagree, score", [
    (40.0, False, 95.0), (40.0, True, 60.0), (5.0, True, 60.0), (-5.0, True, 40.0), (-70.0, True, 40.0), (-70.0, False, 20.0),
])
def test_a_bank_that_is_cheap_or_dear_only_by_this_years_profit_gets_no_extreme_score(upside, disagree, score):
    card = _scorecard_with(_lender(upside=upside, value=140.0, disagree=disagree))
    assert card.valuation_margin_score == score
    assert ("valuation_capped_values_disagree:scorecard" in card.data_quality_flags) is disagree


@pytest.mark.parametrize("upside, on_average, score", [
    (40.0, 104.0, 60.0),  # 134 in a year on this year's profit, 104 on the average one, and a price of 100
    (40.0, 150.0, 95.0), (16.0, 160.0, 80.0), (-20.0, 92.0, 40.0), (-20.0, 40.0, 20.0),
])
def test_a_bank_is_scored_on_the_value_nearer_to_its_price(upside, on_average, score):
    lender = _lender(upside=upside, value=100 + upside)
    lender.alternative_target_price_12m = 100 + upside
    lender.bank_value_basis.value_on_average_roe = on_average
    lender.bank_value_basis.cost_of_equity_pct = 0.01
    snapshot = AtomicMarketSnapshot(analysis_price=100.0, analysis_price_as_of="2026-12-30", retrieved_at="2026-12-30T21:00:00+00:00")
    card = _scorecard_with(lender, atomic_market_snapshot=snapshot)
    by_this_year = 95.0 if upside == 40.0 else 80.0 if upside > 0 else 20.0
    assert card.valuation_margin_score == score
    assert ("valuation_scored_on_careful_value:scorecard" in card.data_quality_flags) is (score != by_this_year)


def test_the_reasons_of_a_score_leave_with_it():
    """The page and the check of the AI's text read the flags of the analysis, not those of the score."""
    card, _, reasons = _scored(_lender(upside=40.0, value=140.0, disagree=True), data_quality_flags=["known_before:dcf"])
    assert reasons == card.data_quality_flags
    assert {"known_before:dcf", "valuation_capped_values_disagree:scorecard"} <= set(reasons)


@pytest.mark.parametrize("value, is_capped", [(199.0, False), (201.0, True)])
def test_a_bank_worth_more_than_twice_its_price_is_not_scored_as_cheap(value, is_capped):
    snapshot = AtomicMarketSnapshot(analysis_price=100.0, analysis_price_as_of="2026-12-30", retrieved_at="2026-12-30T21:00:00+00:00")
    card = _scorecard_with(_lender(upside=110.0, value=value), atomic_market_snapshot=snapshot)
    assert card.valuation_margin_score == (60.0 if is_capped else 95.0)
    assert ("valuation_capped_value_far_above_price:scorecard" in card.data_quality_flags) is is_capped


@pytest.mark.parametrize("by_price_to_earnings, score", [(92.0, 60.0), (46.0, 46.0), (31.0, 40.0)])
def test_an_unusual_return_makes_the_price_no_reason_to_buy_or_to_sell(by_price_to_earnings, score):
    card = _scorecard_with(_lender(withheld="กำไรสูงผิดปกติ"), value_score=by_price_to_earnings)
    assert card.valuation_margin_score == score
    assert ("valuation_capped_unusual_return:scorecard" in card.data_quality_flags) is (score != by_price_to_earnings)


@pytest.mark.parametrize("dcf, reason", [
    (ReverseDCFResult(status="unavailable", is_actionable=False, actionability_reason="งบเก่าเกินไป"), "งบเก่าเกินไป"),
    (ReverseDCFResult(status="unavailable", exclusion_reason="missing_or_non_positive_ebit_margin"), "ไม่มีกำไรจากการดำเนินงาน"),
    (ReverseDCFResult(status="not_applicable", exclusion_reason="Sector 'Real Estate' is excluded"), "ข้อมูลไม่พอสำหรับวิธีที่ใช้แทน"),
    (ReverseDCFResult(status="unavailable", exclusion_reason="something new"), "ข้อมูลไม่พอสำหรับประเมินมูลค่า"),
    (None, "ข้อมูลไม่พอสำหรับประเมินมูลค่า"),
])
def test_a_missing_value_says_why(dcf, reason):
    card = _scorecard_with(dcf, value_score=None)
    assert reason in card.action_stance_reason and "Macro Anomaly" not in card.action_stance_reason
    assert reason in card.reweighting_metadata["reason"]
