"""Management credibility enters the scorecard as a penalty only."""
from datetime import date, timedelta

import pytest

from core.equity_analytics.management_credibility import assess_management_credibility

TODAY = date(2026, 12, 20)
RECENT = TODAY - timedelta(days=30)


@pytest.mark.parametrize("cred, item", [(63.0, 36.0), (69.9, 49.8), (40.0, 0.0), (10.0, 0.0)])
def test_low_credibility_with_enough_evidence_becomes_a_penalty(cred, item):
    a = assess_management_credibility(cred, "Medium", RECENT, TODAY)
    assert a.status == "penalty" and a.penalty_score == pytest.approx(item)


def test_high_credibility_adds_nothing():
    a = assess_management_credibility(95.0, "High", RECENT, TODAY)
    assert a.status == "no_penalty" and a.penalty_score is None
    assert assess_management_credibility(70.0, "High", RECENT, TODAY).status == "no_penalty"


def test_low_confidence_stale_or_missing_is_ignored():
    assert assess_management_credibility(40.0, "Low", RECENT, TODAY).status == "low_confidence"
    assert assess_management_credibility(40.0, "High", TODAY - timedelta(days=201), TODAY).status == "stale"
    assert assess_management_credibility(40.0, "High", None, TODAY).status == "stale"
    assert assess_management_credibility(None, None, RECENT, TODAY).status == "unavailable"


def _card(assessment, eps_change_pct=0.0):
    from schemas.micro_quant_schemas import PiotroskiFScoreBreakdown, QuantSignals, ReverseDCFResult
    from tools.market.equity_rules_engine import compute_deterministic_scorecard

    signals = QuantSignals(
        ticker="TST", market="US", currency="USD", company_name="Test Co", as_of_date="2026-12-19",
        evaluated_at="2026-12-19T10:00:00Z", quality_score=76.0, roic_pct=15.0, ocf_to_net_income=0.85,
        eps_estimate_change_30d_pct=eps_change_pct,
    )
    dcf = ReverseDCFResult(status="available", is_eligible=True, is_actionable=True, target_price_12m=100.0,
                           upside_12m_pct=5.0, market_implied_growth_pct=10.0)
    c, _, _ = compute_deterministic_scorecard(
        ticker="TST", market="US", quant_signals=signals,
        piotroski=PiotroskiFScoreBreakdown(status="available", f_score=7), dcf=dcf,
        management_credibility=assessment,
    )
    return c


def test_scorecard_applies_penalty_and_ignores_high_scores():
    from core.equity_analytics.management_credibility import CredibilityAssessment

    card = _card

    base = card(None)
    penalised = card(CredibilityAssessment(63.0, "Medium", 36.0, "penalty"))
    high = card(CredibilityAssessment(95.0, "High", None, "no_penalty"))
    low_conf = card(CredibilityAssessment(40.0, "Low", None, "low_confidence"))
    assert base.management_guidance_score is None
    assert penalised.management_guidance_score == 36.0
    assert penalised.guidance_expectation_score == pytest.approx((36.0 + 50.0) / 2)
    assert penalised.business_conviction_score < base.business_conviction_score
    assert "management_credibility_penalty:scorecard" in penalised.data_quality_flags
    assert high.business_conviction_score == base.business_conviction_score
    assert high.management_credibility_score == 95.0
    assert low_conf.business_conviction_score == base.business_conviction_score
    assert "management_credibility_low_confidence:scorecard" in low_conf.data_quality_flags


def test_ledger_reader_does_not_create_directories(tmp_path):
    from tools.market.adapters.transcript_vault_adapter import read_promise_ledger_if_present

    assert read_promise_ledger_if_present("NOPE", base_dir=tmp_path) is None
    assert not (tmp_path / "NOPE").exists()


def test_penalty_never_lifts_a_weak_expectations_pillar():
    from core.equity_analytics.management_credibility import CredibilityAssessment

    base = _card(None, eps_change_pct=-3.0)  # analyst score 20
    penalised = _card(CredibilityAssessment(65.0, "Medium", 40.0, "penalty"), eps_change_pct=-3.0)
    assert base.guidance_expectation_score == 20.0
    assert penalised.guidance_expectation_score == 20.0
    assert penalised.business_conviction_score == base.business_conviction_score
    assert penalised.management_guidance_score is None
    assert "management_credibility_penalty:scorecard" not in penalised.data_quality_flags


def test_penalty_does_not_create_a_missing_expectations_pillar():
    from core.equity_analytics.management_credibility import CredibilityAssessment

    penalised = _card(CredibilityAssessment(40.0, "High", 0.0, "penalty"), eps_change_pct=None)
    assert penalised.guidance_expectation_score is None
    assert penalised.management_guidance_score is None
    assert "management_credibility_penalty:scorecard" not in penalised.data_quality_flags
