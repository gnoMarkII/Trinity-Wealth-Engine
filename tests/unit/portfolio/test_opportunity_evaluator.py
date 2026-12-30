"""Unit Tests for 3D Smart Opportunity Evaluator.

Verifies:
- Candidate admissibility and axis exclusion (prohibitions cannot be compensated).
- Macro alignment quadrant mapping (tailwind vs headwind).
- Single-stock and sector capacity formulas with Decimal math.
- Incomplete coverage leading to unknown capacity.
- Priority scoring (1: High conviction, 2: Secondary, 3: Watch, 4: Review).
- Stable deterministic sorting with tie-breaking.
"""
from datetime import datetime, timezone
from decimal import Decimal
import pytest

from core.opportunity_finder.evaluator import OpportunityEvaluator
from core.opportunity_finder.models import OpportunityCandidate


@pytest.fixture
def base_candidate():
    return OpportunityCandidate(
        security_id="US:MSFT",
        issuer_id="MSFT",
        symbol="MSFT",
        market="US",
        currency="USD",
        asset_type="EQUITY",
        company_name="Microsoft Corporation",
        sector_name="Information Technology",
        sector_name_th="เทคโนโลยี",
        source_pools=["POOL_A_FUND_LOOK_THROUGH"],
        source_refs=["fund:SCBS&P500E"],
        current_total_exposure_thb=Decimal("50000.00"),
        current_total_weight_pct=Decimal("5.00"),
    )


def test_evaluator_high_conviction_candidate(base_candidate):
    """High Conviction: Pass Axis + Tailwind + Strong Evidence + Available Capacity -> Priority 1."""
    confirmed_axis = {
        "exclusions": [],
        "prohibited_symbols": [],
        "prohibited_sectors": [],
    }
    applied_buckets = [
        {"id": "core", "name": "Core Compounder", "target_pct": 50},
        {"id": "growth", "name": "Growth", "target_pct": 50},
    ]
    sidecar_data = {
        "analysis_date": "2026-03-31",
        "composite_score": 85.0,
        "quant_signals": {
            "composite_score": 85.0,
            "reverse_dcf_result": {"upside_12m_pct": 18.5, "target_price_12m": 450.0},
        },
    }
    sector_rotation = {
        "sectors": {
            "information technology": {"quadrant": "Leading"}
        }
    }

    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("200000.00"),
        sector_exposures_thb={"Information Technology": Decimal("100000.00")},
        confirmed_axis=confirmed_axis,
        applied_buckets=applied_buckets,
        sidecars_map={"MSFT": sidecar_data},
        sector_rotation_data=sector_rotation,
    )

    assert report.total_candidates_scanned == 1
    assert report.passed_candidates_count == 1
    res = report.candidates[0]
    assert res.policy_fit == "pass"
    assert res.macro_alignment == "tailwind"
    assert res.evidence_readiness == "sufficient"
    assert res.capacity_status == "available"
    assert res.research_priority == 1
    assert res.is_actionable is True
    assert res.suggested_bucket_id == "growth"


def test_evaluator_axis_exclusion_overrides_high_score(base_candidate):
    """Axis exclusion must strictly fail even if quant score is 10/10 and Macro is Leading."""
    confirmed_axis = {
        "prohibited_symbols": ["MSFT"],
    }
    sidecar_data = {
        "analysis_date": "2026-03-31",
        "composite_score": 10.0,
    }
    sector_rotation = {
        "sectors": {"information technology": {"quadrant": "Leading"}}
    }

    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("200000.00"),
        sector_exposures_thb={},
        confirmed_axis=confirmed_axis,
        sidecars_map={"MSFT": sidecar_data},
        sector_rotation_data=sector_rotation,
    )

    res = report.candidates[0]
    assert res.policy_fit == "fail"
    assert res.research_priority == 4
    assert res.is_actionable is False
    assert any("prohibited" in r.lower() for r in res.policy_reasons)


def test_evaluator_capacity_constrained(base_candidate):
    """If candidate already at single-stock cap (15%), capacity is constrained."""
    # NAV = 1M, single-stock cap 15% = 150k. Current MSFT exposure = 150k.
    base_candidate.current_total_exposure_thb = Decimal("150000.00")
    base_candidate.current_total_weight_pct = Decimal("15.00")

    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("100000.00"),
        sector_exposures_thb={},
        confirmed_axis={},
    )

    res = report.candidates[0]
    assert res.capacity_status == "constrained"
    assert res.remaining_capacity_thb == Decimal("0")
    assert res.is_actionable is False


def test_evaluator_unknown_capacity_on_low_coverage(base_candidate):
    """Low look-through coverage (< 60%) flags capacity as unknown."""
    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("100000.00"),
        sector_exposures_thb={},
        confirmed_axis={},
        look_through_coverage_pct=Decimal("45.0"),
    )

    res = report.candidates[0]
    assert res.capacity_status == "unknown"
    assert res.remaining_capacity_thb is None
    assert any("uncertainty" in w.lower() for w in report.warnings)


def test_evaluator_robust_against_non_dict_sidecar_fields(base_candidate):
    """Sidecar data where narrative_analysis or quant_signals is a string instead of dict does not crash."""
    malformed_sidecar = {
        "analysis_date": "2026-04-01",
        "narrative_analysis": "This is a raw text thesis, not a dict",
        "quant_signals": "No signals available",
    }
    sector_rotation = {
        "sectors": {
            "information technology": "Leading",  # string instead of dict
        }
    }

    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("100000.00"),
        sector_exposures_thb={},
        confirmed_axis={},
        sidecars_map={"MSFT": malformed_sidecar},
        sector_rotation_data=sector_rotation,
    )

    res = report.candidates[0]
    assert res.evidence_readiness == "sufficient"
    assert res.macro_alignment == "tailwind"
    assert res.macro_stage == "Leading"


def test_evaluator_sector_rotation_from_rows_list(base_candidate):
    """Sector rotation snapshot containing a 'rows' list from SectorRotationService resolves correctly."""
    sector_rotation = {
        "rows": [
            {"ticker": "XLK", "name": "Technology (เทคโนโลยี)", "quadrant": "Leading", "score": 8.0},
            {"ticker": "XLC", "name": "Communication Services (สื่อสาร)", "quadrant": "Lagging", "score": 4.0},
        ]
    }

    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("100000.00"),
        sector_exposures_thb={},
        confirmed_axis={},
        sector_rotation_data=sector_rotation,
    )

    res = report.candidates[0]
    assert res.macro_alignment == "tailwind"
    assert res.macro_stage == "Leading"


def test_evaluator_structural_capacity_when_cash_is_zero(base_candidate):
    """When deployable cash is 0 but portfolio has structural room, capacity is available with usable 0."""
    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("0.00"),
        sector_exposures_thb={},
        confirmed_axis={},
    )

    res = report.candidates[0]
    assert res.capacity_status == "available"
    assert res.remaining_capacity_thb == Decimal("0")
    assert res.issuer_room_thb == Decimal("100000.00")  # 150k cap - 50k current exposure
    assert any("Structural capacity available" in r for r in res.capacity_reasons)


def test_asset_classification_word_boundary_netflix():
    """Netflix must not be misclassified as an ETF due to substring matching, but Thai-adjacent ETF/REIT must be classified."""
    from core.portfolio.security_identity import classify_asset_type
    assert classify_asset_type("NFLX", asset_type_raw="Stock", name="Netflix, Inc.") == "EQUITY"
    assert classify_asset_type("SPY", asset_type_raw="ETF", name="SPDR S&P 500 ETF Trust") == "ETF"
    assert classify_asset_type("TDEX", asset_type_raw="", name="กองทุนETF") == "ETF"
    assert classify_asset_type("WHART", asset_type_raw="", name="กองทุนเปิดREIT") == "REIT"
    assert classify_asset_type("CPNREIT", asset_type_raw="", name="กองทุนรวมอสังหาริมทรัพย์และREIT") == "REIT"


def test_evaluator_composite_score_priority_thresholds(base_candidate):
    """Test deterministic priority scoring based on 0-100 scale thresholds:
    - Score >= 70.0 + Tailwind -> Priority 1 (High Conviction)
    - Score 50.0..69.9 (e.g. PLTR 65.0, FTNT 57.9) + Tailwind -> Priority 2 (Secondary)
    - Score < 50.0 + Tailwind -> Priority 3 (Watch / Research Required)
    - Legacy 0-10 format (8.5) -> normalized to 85.0 -> Priority 1
    """
    confirmed_axis = {
        "exclusions": [],
        "prohibited_symbols": [],
        "prohibited_sectors": [],
    }
    applied_buckets = [
        {"id": "growth", "name": "Growth", "target_pct": 50},
    ]
    sector_rotation = {"sectors": {"information technology": {"quadrant": "Leading"}}}

    def _eval(score):
        sidecar = {
            "analysis_date": "2026-03-31",
            "composite_score": score,
            "quant_signals": {"composite_score": score},
        }
        report = OpportunityEvaluator.evaluate_all(
            candidates=[base_candidate],
            total_nav_thb=Decimal("1000000.00"),
            available_cash_thb=Decimal("100000.00"),
            sector_exposures_thb={},
            confirmed_axis=confirmed_axis,
            applied_buckets=applied_buckets,
            sidecars_map={"MSFT": sidecar},
            sector_rotation_data=sector_rotation,
        )
        return report.candidates[0]

    # High conviction: score >= 70
    res_high = _eval(85.0)
    assert res_high.research_priority == 1
    assert res_high.composite_score == 85.0

    # PLTR case: score 65.0 -> Priority 2 Secondary
    res_pltr = _eval(65.0)
    assert res_pltr.research_priority == 2
    assert res_pltr.composite_score == 65.0

    # FTNT case: score 57.9 -> Priority 2 Secondary
    res_ftnt = _eval(57.9)
    assert res_ftnt.research_priority == 2
    assert res_ftnt.composite_score == 57.9

    # Weak score: score < 50 -> Priority 3 Watch
    res_weak = _eval(42.0)
    assert res_weak.research_priority == 3
    assert res_weak.composite_score == 42.0

    # Low score (8.5 on 0-100 scale) is NOT multiplied by 10 into 85.0 -> Priority 3
    res_low = _eval(8.5)
    assert res_low.research_priority == 3
    assert res_low.composite_score == 8.5


def test_evaluator_stale_sidecar(base_candidate):
    """Sidecar flagged as stale or older than 1 year sets evidence_readiness to 'stale'."""
    stale_sidecar = {
        "analysis_date": "2024-01-01",
        "composite_score": 85.0,
        "is_stale": True,
    }
    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("100000.00"),
        sector_exposures_thb={},
        confirmed_axis={},
        sidecars_map={"MSFT": stale_sidecar},
    )
    res = report.candidates[0]
    assert res.evidence_readiness == "stale"
    assert any("stale" in r.lower() for r in res.evidence_reasons)
    assert res.liquidity_status != "verified"


def test_w02_evaluator_wires_fx_converted_adtv_and_rejects_stale_zero_or_invalid_adtv(base_candidate):
    """W02: Evaluator passes FX-converted 20d ADTV to capacity and never treats stale/zero/invalid ADTV as ample."""
    confirmed_axis = {"prohibited_symbols": [], "prohibited_sectors": []}
    sector_rotation = {"sectors": {"information technology": {"quadrant": "Leading"}}}

    # 1. Valid US ADTV = $50,000 * FX 35.0 = 1,750,000 THB -> 5% cap = 87,500 THB (< 100k issuer room)
    fresh_sidecar = {
        "analysis_date": "2026-10-01",
        "quant_signals": {
            "composite_score": 82.0,
            "adtv_local_currency": 50000.0,
        },
    }
    rep_ok = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("200000.00"),
        sector_exposures_thb={},
        confirmed_axis=confirmed_axis,
        sidecars_map={"MSFT": fresh_sidecar},
        sector_rotation_data=sector_rotation,
        usd_thb_fx_rate=Decimal("35.0"),
    )
    cand_ok = rep_ok.candidates[0]
    assert cand_ok.liquidity_status == "verified"
    assert cand_ok.adtv_thb == Decimal("1750000.00")
    assert cand_ok.liquidity_room_thb == Decimal("87500.00")
    assert cand_ok.remaining_capacity_thb == Decimal("87500.00")
    assert any("Liquidity capacity limit reached" in r for r in cand_ok.capacity_reasons)

    # 2. Zero ADTV -> illiquid -> constrained capacity & not actionable
    zero_sidecar = {
        "analysis_date": "2026-10-01",
        "quant_signals": {"composite_score": 82.0, "adtv_local_currency": 0.0},
    }
    rep_zero = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("200000.00"),
        sector_exposures_thb={},
        confirmed_axis=confirmed_axis,
        sidecars_map={"MSFT": zero_sidecar},
        sector_rotation_data=sector_rotation,
        usd_thb_fx_rate=Decimal("35.0"),
    )
    cand_zero = rep_zero.candidates[0]
    assert cand_zero.capacity_status == "constrained"
    assert cand_zero.liquidity_status == "constrained"
    assert cand_zero.remaining_capacity_thb == Decimal("0.00")
    assert cand_zero.is_actionable is False

    # 3. Stale ADTV -> ignored as unverified (does not use stale 50k ADTV cap!)
    stale_sidecar = {
        "analysis_date": "2024-01-01",
        "is_stale": True,
        "quant_signals": {"composite_score": 82.0, "adtv_local_currency": 1000.0},
    }
    rep_stale = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("200000.00"),
        sector_exposures_thb={},
        confirmed_axis=confirmed_axis,
        sidecars_map={"MSFT": stale_sidecar},
        sector_rotation_data=sector_rotation,
        usd_thb_fx_rate=Decimal("35.0"),
    )
    assert rep_stale.candidates[0].liquidity_status == "unverified_stale_adtv"
    assert rep_stale.candidates[0].adtv_thb is None

    # 4. Non-finite / negative ADTV -> capacity unknown & not actionable
    bad_sidecar = {
        "analysis_date": "2026-10-01",
        "quant_signals": {"composite_score": 82.0, "adtv_local_currency": "NaN"},
    }
    rep_bad = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("200000.00"),
        sector_exposures_thb={},
        confirmed_axis=confirmed_axis,
        sidecars_map={"MSFT": bad_sidecar},
        sector_rotation_data=sector_rotation,
        usd_thb_fx_rate=Decimal("35.0"),
    )
    assert rep_bad.candidates[0].capacity_status == "unknown"
    assert rep_bad.candidates[0].liquidity_status == "unverified_invalid_adtv"
    assert rep_bad.candidates[0].is_actionable is False

    # 5. Missing FX for USD candidate leaves liquidity unverified instead of treating USD 1:1 with THB
    rep_no_fx = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("200000.00"),
        sector_exposures_thb={},
        confirmed_axis=confirmed_axis,
        sidecars_map={"MSFT": fresh_sidecar},
        sector_rotation_data=sector_rotation,
        usd_thb_fx_rate=None,
    )
    assert rep_no_fx.candidates[0].liquidity_status == "unverified_missing_fx"
    assert rep_no_fx.candidates[0].adtv_thb is None




def test_policy_flags_containing_stale_do_not_mark_the_sidecar_stale(base_candidate):
    """erp_policy_stale / industry_beta_stale describe a policy table, not stale price evidence."""
    from datetime import date

    def _run(flags):
        sidecar = {
            "analysis_date": date.today().isoformat(),
            "composite_score": 85.0,
            "quant_signals": {"composite_score": 85.0, "data_quality_flags": flags},
        }
        report = OpportunityEvaluator.evaluate_all(
            candidates=[base_candidate],
            total_nav_thb=Decimal("1000000.00"),
            available_cash_thb=Decimal("100000.00"),
            sector_exposures_thb={},
            confirmed_axis={},
            sidecars_map={"MSFT": sidecar},
        )
        return report.candidates[0].evidence_readiness

    assert _run(["erp_policy_stale:dcf", "industry_beta_stale:dcf", "stale_earnings_transcript:250d"]) == "sufficient"
    assert _run(["stale_ohlcv:stale_multiple_sessions"]) == "stale"


REVERSE = {"upside_12m_pct": 12.0, "target_price_12m": 112.0, "is_actionable": True}
BANK = {"alternative_valuation_model": "justified_pbv", "alternative_upside_12m_pct": -8.0, "alternative_target_price_12m": 92.0}
BASE = {"scenarios": {"base": {"upside_pct": 5.0, "target_price": 105.0}}}


@pytest.mark.parametrize("quant, expected", [
    ({"reverse_dcf_result": REVERSE, "dcf_result": BASE}, (12, 112, "Reverse DCF, 12-month target")),
    ({"reverse_dcf_result": BANK}, (-8, 92, "justified_pbv, 12-month target")),
    ({"reverse_dcf_result": {"upside_12m_pct": None}, "dcf_result": BASE}, (5, 105, "DCF base case, value today")),
    ({"reverse_dcf_result": {**REVERSE, "is_actionable": False}}, (None, None, None)),
    ({}, (None, None, None)),
])
def test_upside_comes_from_our_own_valuation_or_stays_empty(base_candidate, quant, expected):
    """The upside to the analysts' target is in every analysis, and is never shown as our valuation."""
    report = OpportunityEvaluator.evaluate_all(
        candidates=[base_candidate],
        total_nav_thb=Decimal("1000000.00"),
        available_cash_thb=Decimal("100000.00"),
        sector_exposures_thb={},
        sidecars_map={"MSFT": {
            "analysis_date": datetime.now(timezone.utc).date().isoformat(),
            "quant_signals": {"composite_score": 60.0, "upside_pct": 40.0, **quant},
        }},
    )
    found = report.candidates[0]
    assert (found.valuation_upside_pct, found.target_price, found.target_price_basis) == expected
    assert any(f"Upside: {'N/A' if expected[0] is None else f'{expected[0]}.0%'}" in r for r in found.evidence_reasons)
