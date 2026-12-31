"""Deterministic 4-Pillar Equity Rules Engine & Thesis Scorecard.

คำนวณ Core Conviction Score, Execution Readiness Score, Action Stance, Coverage %, และ Thesis Falsifiers
ด้วย Python 100% (Deterministic Invariant) ปราศจากการสุ่มหรือการประเมินตัวเลขโดย LLM
"""
from typing import Any, Dict, List, Literal, Optional, Tuple
import json
import os
from decimal import Decimal
from pathlib import Path

from schemas.micro_quant_schemas import (
    DeterministicScorecard,
    EarningsGuidanceContext,
    InsiderConviction,
    PiotroskiFScoreBreakdown,
    QuantSignals,
    ReverseDCFResult,
    TacticalSetup,
    ThesisFalsifier,
)
from core.equity_analytics.bank_value import careful_upside_pct, is_far_above_the_price
from core.equity_analytics.management_credibility import CredibilityAssessment
from core.equity_analytics.no_value import OTHER_VALUE_NAMES, why_no_value
from core.equity_analytics.valuation_bands import (
    BELOW_DCF_RANGE_MAX_VALUATION_SCORE,
    IMPLIED_GROWTH_LOWER_BOUND_PCT,
    IMPLIED_GROWTH_UPPER_BOUND_PCT,
    OVERVALUED_UPSIDE_PCT,
    UNCERTAIN_VALUE_MIN_VALUATION_SCORE,
)
from core.portfolio_advisory.sector_mapping import (
    normalize_to_canonical_sector,
    map_etf_to_canonical_sector,
    is_sector_match,
)


def load_latest_macro_regime_context(vault_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Loads the latest Macro Strategy Direction output from the Vault (fail-open)."""
    try:
        base = vault_path or Path(os.getenv("OBSIDIAN_VAULT_PATH", "memories"))
        data: Optional[dict[str, Any]] = None

        # 1. Try reading through StrategyVaultAdapter.latest()
        try:
            from tools.macro.adapters.strategy_vault_adapter import StrategyVaultAdapter
            adapter = StrategyVaultAdapter(base)
            report = adapter.latest()
            if report:
                data = report if isinstance(report, dict) else report.model_dump()
        except Exception:
            data = None

        # 2. Fallback to candidate file discovery if adapter didn't find it
        if not data:
            candidate_dirs = [
                base / "30_Knowledge_Base" / "Macro_Strategy",
                base / "30_Knowledge_Base" / "Macroeconomics" / "Strategies",
                base / "10_Macro_Analysis",
            ]
            found_files: list[Path] = []
            for d in candidate_dirs:
                if d.exists():
                    found_files.extend(d.rglob("Macro_Strategy_Direction_*.json"))
                    latest_f = d / "latest.json"
                    if latest_f.exists():
                        found_files.append(latest_f)

            if not found_files:
                return None

            files = sorted(found_files, key=lambda p: p.stat().st_mtime, reverse=True)
            data = json.loads(files[0].read_text(encoding="utf-8"))

        regime = data.get("overall_regime") or data.get("regime_name")
        evaluated_at = data.get("evaluated_at")
        sector_analysis = data.get("sector_analysis") or {}
        raw_leading = sector_analysis.get("leading_sectors", [])
        raw_lagging = sector_analysis.get("lagging_sectors", [])

        # Normalize sectors with 3-way canonical mapping
        leading: list[str] = []
        for s in raw_leading:
            s_str = str(s).strip()
            if s_str.lower() not in leading:
                leading.append(s_str.lower())
            can = normalize_to_canonical_sector(s_str)
            if can and can.lower() not in leading:
                leading.append(can.lower())

        lagging: list[str] = []
        for s in raw_lagging:
            s_str = str(s).strip()
            if s_str.lower() not in lagging:
                lagging.append(s_str.lower())
            can = normalize_to_canonical_sector(s_str)
            if can and can.lower() not in lagging:
                lagging.append(can.lower())

        # Asset allocation mapping per D6
        asset_allocation = data.get("asset_allocation") or []
        regional_alloc = dict(data.get("regional_allocation") or {})
        if not regional_alloc and asset_allocation:
            for item in asset_allocation:
                if isinstance(item, dict):
                    reg = item.get("region")
                    stance = item.get("stance")
                    if reg and stance:
                        regional_alloc[str(reg)] = stance

        return {
            "overall_regime": regime,
            "evaluated_at": evaluated_at,
            "leading_sectors": leading,
            "lagging_sectors": lagging,
            "regional_allocation": regional_alloc,
            "asset_allocation": asset_allocation,
        }
    except Exception:
        return None


def _score_of_upside(upside_pct: float) -> float:
    if upside_pct >= 30.0:
        return 95.0
    if upside_pct >= 15.0:
        return 80.0
    if upside_pct >= 0.0:
        return 60.0
    return 40.0 if upside_pct >= -15.0 else 20.0


def compute_deterministic_scorecard(
    ticker: str,
    market: str,
    quant_signals: QuantSignals,
    piotroski: Optional[PiotroskiFScoreBreakdown] = None,
    dcf: Optional[ReverseDCFResult] = None,
    guidance: Optional[EarningsGuidanceContext] = None,
    tactical: Optional[TacticalSetup] = None,
    insider: Optional[InsiderConviction] = None,
    macro_context: Optional[dict[str, Any]] = None,
    management_credibility: Optional[CredibilityAssessment] = None,
) -> Tuple[DeterministicScorecard, List[ThesisFalsifier], List[str]]:
    """คำนวณคะแนน 4 เสาหลักและสร้าง Thesis Falsifiers พร้อม Source References บังคับ"""
    data_quality_flags: List[str] = list(quant_signals.data_quality_flags)

    # -------------------------------------------------------------
    # 1. Pillar 1: Fundamental Quality Score (0 - 100)
    # -------------------------------------------------------------
    fund_scores = []
    if piotroski and piotroski.is_eligible and piotroski.f_score is not None:
        # A partial F-Score counts passes among the criteria with data; scale by those, not by 9,
        # so missing statements are not scored as failed tests.
        pio_criteria = [
            piotroski.roa_positive, piotroski.cfo_positive, piotroski.delta_roa_positive,
            piotroski.accrual_quality, piotroski.delta_leverage_improved, piotroski.delta_liquidity_improved,
            piotroski.no_share_dilution, piotroski.delta_gross_margin_improved, piotroski.delta_asset_turnover_improved,
        ]
        pio_available = sum(1 for c in pio_criteria if c is not None) or 9
        fund_scores.append((piotroski.f_score / pio_available) * 100.0)
    elif quant_signals.quality_score is not None:
        fund_scores.append(quant_signals.quality_score)

    if quant_signals.ocf_to_net_income is not None:
        ratio = quant_signals.ocf_to_net_income
        if ratio >= 1.2:
            fund_scores.append(100.0)
        elif ratio >= 0.9:
            fund_scores.append(80.0)
        elif ratio >= 0.5:
            fund_scores.append(50.0)
        else:
            fund_scores.append(20.0)

    if quant_signals.roic_pct is not None:
        roic = quant_signals.roic_pct
        if roic >= 20.0:
            fund_scores.append(95.0)
        elif roic >= 12.0:
            fund_scores.append(80.0)
        elif roic >= 6.0:
            fund_scores.append(55.0)
        else:
            fund_scores.append(30.0)

    # Missing data is not neutral evidence: an absent pillar is excluded and the rest reweighted.
    fund_quality_score: Optional[float] = (sum(fund_scores) / len(fund_scores)) if fund_scores else None

    # -------------------------------------------------------------
    # 2. Pillar 2: Guidance & Expectation Gap Score (0 - 100)
    # -------------------------------------------------------------
    mgmt_scores = []
    if guidance and guidance.status == "available":
        margin_traj = getattr(guidance, "operating_margin_trajectory", None) or getattr(guidance, "margin_guidance_direction", None)
        if margin_traj == "expanding":
            mgmt_scores.append(90.0)
        elif margin_traj == "stable":
            mgmt_scores.append(70.0)
        elif margin_traj == "contracting":
            mgmt_scores.append(35.0)

        rev_g = getattr(guidance, "revenue_growth_guidance_pct", None) or getattr(guidance, "revenue_guidance_yoy_pct", None)
        if rev_g is not None:
            if rev_g >= 20.0:
                mgmt_scores.append(95.0)
            elif rev_g >= 10.0:
                mgmt_scores.append(80.0)
            elif rev_g >= 0.0:
                mgmt_scores.append(60.0)
            else:
                mgmt_scores.append(30.0)

    # The 30-day drift of the consensus EPS estimate is the primary signal (continuous: -5 % -> 0,
    # +5 % -> 100). Revision counts are a fallback; no revisions at all is neutral, not positive.
    analyst_scores = []
    if quant_signals.eps_estimate_change_30d_pct is not None:
        chg = quant_signals.eps_estimate_change_30d_pct
        analyst_scores.append(round(max(0.0, min(100.0, 50.0 + chg * 10.0)), 1))
    elif quant_signals.eps_revision_net_30d is not None:
        rev_net = quant_signals.eps_revision_net_30d
        if rev_net > 2:
            analyst_scores.append(90.0)
        elif rev_net > 0:
            analyst_scores.append(65.0)
        elif rev_net == 0:
            analyst_scores.append(50.0)
        else:
            analyst_scores.append(35.0)
    else:
        derived_features = getattr(quant_signals.evidence_snapshot, "derived_features", None) or {}
        consensus_meta = derived_features.get("consensus_expectation")
        if isinstance(consensus_meta, dict) and consensus_meta.get("eps_momentum_score") is not None:
            analyst_scores.append(float(consensus_meta["eps_momentum_score"]))

    management_guidance_score = round(sum(mgmt_scores) / len(mgmt_scores), 1) if mgmt_scores else None
    analyst_expectations_score = round(sum(analyst_scores) / len(analyst_scores), 1) if analyst_scores else None

    if management_guidance_score is not None and analyst_expectations_score is not None:
        guidance_expectation_score = round((management_guidance_score * 0.5) + (analyst_expectations_score * 0.5), 1)
    elif management_guidance_score is not None:
        guidance_expectation_score = management_guidance_score
    elif analyst_expectations_score is not None:
        guidance_expectation_score = analyst_expectations_score
    else:
        guidance_expectation_score = None

    # Earnings-call promise ledger (core.equity_analytics.management_credibility): broken promises
    # add a management item, but the pillar keeps the lower of with/without it, so the item can only
    # pull the score down -- never lift a weak pillar or create one where no expectations data exists.
    if management_credibility is not None:
        if management_credibility.status == "low_confidence":
            data_quality_flags.append("management_credibility_low_confidence:scorecard")
        elif (
            management_credibility.status == "penalty"
            and management_credibility.penalty_score is not None
            and guidance_expectation_score is not None
        ):
            penalised_mgmt_scores = mgmt_scores + [management_credibility.penalty_score]
            penalised_mgmt = round(sum(penalised_mgmt_scores) / len(penalised_mgmt_scores), 1)
            penalised_expectation = (
                round((penalised_mgmt * 0.5) + (analyst_expectations_score * 0.5), 1)
                if analyst_expectations_score is not None
                else penalised_mgmt
            )
            if penalised_expectation < guidance_expectation_score:
                management_guidance_score = penalised_mgmt
                guidance_expectation_score = penalised_expectation
                data_quality_flags.append("management_credibility_penalty:scorecard")

    # -------------------------------------------------------------
    # 3. Pillar 3: Valuation Margin of Safety Score (0 - 100)
    # -------------------------------------------------------------
    val_scores = []
    dcf_is_actionable = getattr(dcf, "is_actionable", True) if dcf else True
    # The implied-growth solver hit a bound: the price sits outside what the DCF can explain. The
    # base-case upside is still the model's value at consensus growth; the implied growth is censored.
    solver_bounded = bool(dcf) and getattr(dcf, "solver_status", None) == "bounded_extreme"
    implied_g_val = getattr(dcf, "market_implied_growth_pct", None) if dcf else None
    price_above_dcf_range = solver_bounded and implied_g_val is not None and implied_g_val >= IMPLIED_GROWTH_UPPER_BOUND_PCT
    price_below_dcf_range = solver_bounded and implied_g_val is not None and implied_g_val <= IMPLIED_GROWTH_LOWER_BOUND_PCT
    if dcf and dcf.is_eligible and dcf.status == "available" and dcf.upside_12m_pct is not None and dcf_is_actionable:
        val_scores.append(_score_of_upside(dcf.upside_12m_pct))

        if dcf.market_implied_growth_pct is not None:
            imp_g = dcf.market_implied_growth_pct
            # If market implies < 8% growth for solid company -> attractive expectation gap
            if imp_g <= 8.0:
                val_scores.append(85.0)
            elif imp_g <= 18.0:
                val_scores.append(65.0)
            else:
                val_scores.append(40.0)
        if price_below_dcf_range:
            # The market prices a decline steeper than -20 %/yr: likely distress the model does not
            # see. The cheapness signal stays capped at neutral instead of driving a buy.
            val_scores = [min(s, BELOW_DCF_RANGE_MAX_VALUATION_SCORE) for s in val_scores]
            data_quality_flags.append("valuation_capped_price_below_dcf_range:scorecard")
        elif price_above_dcf_range:
            data_quality_flags.append("price_above_dcf_range:scorecard")
    elif dcf and dcf.status == "not_applicable" and getattr(dcf, "alternative_upside_12m_pct", None) is not None:
        price = quant_signals.atomic_market_snapshot and quant_signals.atomic_market_snapshot.analysis_price
        value, target, basis = dcf.alternative_intrinsic_value, dcf.alternative_target_price_12m, dcf.bank_value_basis
        by_this_year = _score_of_upside(dcf.alternative_upside_12m_pct)
        val_scores.append(by_this_year)
        figures = (price, target, value, basis.value_on_average_roe, basis.cost_of_equity_pct) if basis else ()
        if figures and all(figures):
            careful = careful_upside_pct(*(Decimal(str(f)) for f in (dcf.alternative_upside_12m_pct, *figures)))
            val_scores = [_score_of_upside(float(careful))]
            if val_scores != [by_this_year]:
                data_quality_flags.append("valuation_scored_on_careful_value:scorecard")
        if basis and basis.values_disagree:
            # Cheap, or dear, only if this year's profit lasts: no reason to buy or to sell on its own.
            val_scores = [max(UNCERTAIN_VALUE_MIN_VALUATION_SCORE, min(s, BELOW_DCF_RANGE_MAX_VALUATION_SCORE)) for s in val_scores]
            data_quality_flags.append("valuation_capped_values_disagree:scorecard")
        if basis and price and value and is_far_above_the_price(Decimal(str(price)), Decimal(str(value))):
            val_scores = [min(s, BELOW_DCF_RANGE_MAX_VALUATION_SCORE) for s in val_scores]
            data_quality_flags.append("valuation_capped_value_far_above_price:scorecard")
    elif quant_signals.value_score is not None and dcf_is_actionable:
        val_scores.append(quant_signals.value_score)
        withheld = dcf and dcf.bank_value_basis and dcf.alternative_withheld_reason
        # The same unusual profit makes the P/E low and the price to book high.
        neutral = max(UNCERTAIN_VALUE_MIN_VALUATION_SCORE, min(quant_signals.value_score, BELOW_DCF_RANGE_MAX_VALUATION_SCORE))
        if withheld and quant_signals.value_score != neutral:
            val_scores = [neutral]
            data_quality_flags.append("valuation_capped_unusual_return:scorecard")

    has_actionable_valuation = len(val_scores) > 0
    valuation_margin_score = round(sum(val_scores) / len(val_scores), 1) if has_actionable_valuation else None

    if not has_actionable_valuation and "valuation_not_actionable:scorecard" not in data_quality_flags:
        data_quality_flags.append("valuation_not_actionable:scorecard")

    # -------------------------------------------------------------
    # Dual Conviction Scores (Business vs Investment)
    # -------------------------------------------------------------
    def _weighted_conviction(parts: List[Tuple[str, Optional[float], float]]) -> Tuple[Optional[float], dict[str, float]]:
        present = [(name, score, w) for name, score, w in parts if score is not None]
        if not present:
            return None, {}
        total_w = sum(w for _, _, w in present)
        blended = sum(score * w for _, score, w in present) / total_w
        weights = {name: round(w / total_w, 4) for name, _, w in present}
        return round(max(1.0, min(10.0, blended / 10.0)), 1), weights

    excluded_pillars: List[str] = []
    if fund_quality_score is None:
        excluded_pillars.append("fundamental")
        data_quality_flags.append("fundamental_pillar_unavailable:scorecard")
    if guidance_expectation_score is None:
        excluded_pillars.append("expectations")
        data_quality_flags.append("expectations_pillar_unavailable:scorecard")

    business_conviction, business_weights = _weighted_conviction([
        ("fundamental", fund_quality_score, 0.55),
        ("expectations", guidance_expectation_score, 0.45),
    ])

    if valuation_margin_score is not None:
        investment_conviction, investment_weights = _weighted_conviction([
            ("fundamental", fund_quality_score, 0.40),
            ("expectations", guidance_expectation_score, 0.30),
            ("valuation", valuation_margin_score, 0.30),
        ])
        reweighting_metadata = (
            {
                "excluded_pillars": excluded_pillars,
                "weights_used": investment_weights,
                "reason": "pillar_data_unavailable",
            }
            if excluded_pillars
            else None
        )
        core_conviction = investment_conviction
    else:
        investment_conviction = None
        reweighting_metadata = {
            "excluded_pillars": ["valuation", *excluded_pillars],
            "weights_used": business_weights,
            "reason": why_no_value(dcf),
        }
        core_conviction = business_conviction
    if core_conviction is None:
        core_conviction = 5.0  # schema default; stance is forced to INSUFFICIENT_DATA below

    # -------------------------------------------------------------
    # 4. Pillar 4: Execution Readiness Score (0 - 100 -> 1.0 - 10.0)
    # -------------------------------------------------------------
    setup_readiness_score: Optional[float] = None
    setup_reason: Optional[str] = None

    if tactical and tactical.status == "available":
        pb_status = getattr(tactical, "pullback_entry_status", "unavailable")
        bo_status = getattr(tactical, "breakout_entry_status", "pre_trigger")
        bo_eligible = getattr(tactical, "breakout_entry_eligible", False)
        curr_rr = tactical.current_rr_ratio
        bo_rr = tactical.breakout_current_rr

        # Evaluate actionable / non-actionable setup matrix
        if bo_eligible and bo_rr is not None and bo_rr >= 1.50:
            setup_readiness_score = 90.0
            setup_reason = "breakout_eligible"
        elif pb_status == "in_buy_zone" and curr_rr is not None and curr_rr >= 2.0:
            setup_readiness_score = 90.0
            setup_reason = "in_buy_zone_high_rr"
        elif pb_status == "in_buy_zone" and curr_rr is not None and curr_rr >= 1.50:
            setup_readiness_score = 75.0
            setup_reason = "in_buy_zone_moderate_rr"
        elif bo_status == "pre_trigger" and pb_status not in ("at_or_above_target", "below_stop"):
            setup_readiness_score = 55.0
            setup_reason = "pre_trigger_structure_intact"
        elif pb_status == "between_zone_and_target" and bo_status != "chased":
            setup_readiness_score = 35.0
            setup_reason = "between_buy_zone_and_target"
        elif pb_status == "at_or_above_target" and bo_status == "chased":
            setup_readiness_score = 20.0
            setup_reason = "breakout_chased_and_pullback_above_target"
        elif bo_status == "chased":
            setup_readiness_score = 20.0
            setup_reason = "breakout_chased"
        elif pb_status == "at_or_above_target":
            setup_readiness_score = 25.0
            setup_reason = "pullback_above_target"
        elif bo_status == "expired" or pb_status == "below_stop":
            setup_readiness_score = 10.0
            setup_reason = "setup_expired_or_below_stop"
        else:
            setup_readiness_score = 35.0
            setup_reason = "tactical_non_actionable"

    exec_scores = []
    stage_score = 50.0
    if tactical and tactical.status == "available":
        stage_map = {
            "STAGE_2_MARKUP": 85.0,
            "STAGE_1_BASE": 65.0,
            "STAGE_3_DISTRIBUTION": 45.0,
            "STAGE_4_MARKDOWN": 25.0,
            "UNKNOWN": 50.0,
        }
        stage_score = stage_map.get(tactical.price_stage, 50.0)
        exec_scores.append(stage_score)

        if setup_readiness_score is not None:
            exec_scores.append(setup_readiness_score)

    insider_score = 50.0
    if insider and insider.data_status == "available":
        insider_map = {
            "bullish_cluster": 90.0,
            "moderate_buying": 75.0,
            "neutral_no_signal": 50.0,
            "selling_activity": 50.0,
            "not_applicable": 50.0,
            "unavailable": 50.0,
        }
        insider_score = insider_map.get(insider.status, 50.0)
        exec_scores.append(insider_score)

    execution_readiness = round(
        max(1.0, min(10.0, (sum(exec_scores) / len(exec_scores)) / 10.0)) if exec_scores else 5.0,
        1,
    )

    execution_score_breakdown = {
        "stage": round(stage_score, 1),
        "setup": round(setup_readiness_score, 1) if setup_readiness_score is not None else None,
        "insider": round(insider_score, 1),
        "setup_reason": setup_reason,
    }

    # -------------------------------------------------------------
    # Coverage Calculation (Excludes not_applicable pillars)
    # -------------------------------------------------------------
    total_applicable = 0
    usable_count = 0
    verified_count = 0

    # Pillar 1: Fundamental
    if piotroski is None or piotroski.status != "not_applicable":
        total_applicable += 1
        if (piotroski and piotroski.status in ("available", "partial")) or quant_signals.quality_score is not None:
            usable_count += 1
        if (piotroski and piotroski.status == "available") or quant_signals.quality_score is not None:
            verified_count += 1

    # Pillar 2: Guidance
    total_applicable += 1
    if (guidance and guidance.status in ("available", "partial")) or quant_signals.eps_revision_net_30d is not None or quant_signals.eps_estimate_change_30d_pct is not None:
        usable_count += 1
    if guidance and guidance.status == "available":
        verified_count += 1

    # Pillar 3: Valuation
    if dcf is None or dcf.status != "not_applicable":
        total_applicable += 1
        if (dcf and dcf.status in ("available", "partial")) or quant_signals.value_score is not None:
            usable_count += 1
        if (dcf and dcf.status == "available" and dcf_is_actionable) or (quant_signals.value_score is not None and dcf_is_actionable):
            verified_count += 1

    # Pillar 4: Execution Timing
    total_applicable += 1
    if (tactical and tactical.status in ("available", "partial")) or (quant_signals.beta is not None or quant_signals.adtv_local_currency is not None):
        usable_count += 1
    if tactical and tactical.status == "available":
        verified_count += 1

    usable_coverage_pct = round((usable_count / total_applicable) * 100.0, 1) if total_applicable > 0 else 100.0
    verified_coverage_pct = round((verified_count / total_applicable) * 100.0, 1) if total_applicable > 0 else 100.0
    coverage_pct = usable_coverage_pct

    # -------------------------------------------------------------
    # Action Stance Determination
    # -------------------------------------------------------------
    MIN_ACTIONABLE_RR = 1.50
    freshness_status = "fresh"
    if quant_signals.atomic_market_snapshot:
        freshness_status = getattr(quant_signals.atomic_market_snapshot, "data_freshness_status", "fresh")

    stance_mode: Literal["active", "conditional", "wait", "reduce"] = "wait"

    # -------------------------------------------------------------
    # 5. Deterministic Action Stance Truth Table Gating (Phase 5)
    # -------------------------------------------------------------
    MIN_ACTIONABLE_RR = 1.50
    # Below the "overvalued" band (shared with the DCF verdicts) no buy stance is issued: the
    # tactical buy zone is a chart level, not a margin of safety.
    MIN_BUY_UPSIDE_PCT = OVERVALUED_UPSIDE_PCT
    reverse_dcf_upside = (
        dcf.upside_12m_pct
        if (dcf and dcf.is_eligible and dcf.status == "available" and dcf_is_actionable)
        else None
    )
    value_name = "Reverse DCF"
    if reverse_dcf_upside is None and dcf and dcf.status == "not_applicable":
        # Banks, insurers and property companies are valued in another way, and it says "too expensive" just as well.
        reverse_dcf_upside = dcf.alternative_upside_12m_pct
        value_name = OTHER_VALUE_NAMES.get(dcf.alternative_valuation_model or "", "มูลค่าทางเลือก")
    price_stage_labels = {
        "STAGE_1_BASE": "Stage 1 (สะสมฐาน)",
        "STAGE_3_DISTRIBUTION": "Stage 3 (ระยะแจกจ่าย)",
        "STAGE_4_MARKDOWN": "Stage 4 (ขาลง)",
        "UNKNOWN": "ยังระบุไม่ได้",
    }

    def _hold_wait_reason() -> str:
        """Why a name with conviction >= 5.0 waits: moderate conviction, or a strong business whose
        price trend is not Stage 2 (and, in the buy zone, what kept it from a buy-now)."""
        if business_conviction < 6.5:
            return f"Business Conviction {business_conviction:.1f}/10 ปานกลาง (ต่ำกว่า 6.5) — ถือหรือรอความชัดเจน"
        stage = price_stage_labels.get(tactical.price_stage, tactical.price_stage)
        reason = (
            f"Business Conviction {business_conviction:.1f}/10 แข็งแรง แต่แนวโน้มราคาอยู่ใน {stage} ไม่ใช่ Stage 2 "
            "— ถือหรือรอให้แนวโน้มกลับเป็นขาขึ้นก่อนวางแผนซื้อ"
        )
        if tactical.is_in_buy_zone and has_actionable_valuation:
            ic = f"{investment_conviction:.1f}" if investment_conviction is not None else "N/A"
            rr = f"{tactical.current_rr_ratio:.2f}" if tactical.current_rr_ratio is not None else "N/A"
            reason += (
                f" (ราคาอยู่ใน Buy Zone แต่ Investment Conviction {ic} / R:R {rr}:1 "
                f"ยังไม่ถึงเกณฑ์ซื้อทันที 7.5 / {MIN_ACTIONABLE_RR:.2f}:1)"
            )
        return reason

    if coverage_pct < 60.0 or not tactical or tactical.status != "available" or business_conviction is None:
        action_stance = "INSUFFICIENT_DATA"
        stance_mode = "wait"
        stance_reason = "Coverage ต่ำกว่าเกณฑ์ 60% หรือข้อมูล Tactical ไม่พร้อมใช้งาน หรือไม่มีข้อมูลพื้นฐานและ Expectations เลย"
    elif freshness_status == "stale_multiple_sessions":
        action_stance = "HOLD_WAIT"
        stance_mode = "wait"
        stance_reason = f"ข้อมูลตลาดล้าสมัยเกิน 1 trading session ({freshness_status}) — ระงับคำสั่งซื้อทุกประเภท"
    elif business_conviction < 5.0:
        action_stance = "REDUCE"
        stance_mode = "reduce"
        stance_reason = f"Business Conviction ({business_conviction:.1f}/10) ต่ำกว่าเกณฑ์ 5.0 — ปรับลดน้ำหนักการลงทุน"
    elif not has_actionable_valuation:
        # Valuation is non-actionable -> forbid active buy stances (ACCUMULATE_NOW / BREAKOUT_BUY)
        if business_conviction >= 6.5 and tactical.price_stage == "STAGE_2_MARKUP":
            action_stance = "ACCUMULATE_ON_DIP"
            stance_mode = "conditional"
            stance_reason = f"Valuation ไม่เป็น Actionable ({why_no_value(dcf)}) แต่ Business Conviction แข็งแกร่งและอยู่ใน Stage 2 — กำหนดเป็นแผนตั้งรับเมื่อย่อตัว (Conditional Plan) ไม่ใช่คำสั่งซื้อทันที"
        elif business_conviction >= 5.0:
            action_stance = "HOLD_WAIT"
            stance_mode = "wait"
            stance_reason = f"Valuation ไม่เป็น Actionable ({why_no_value(dcf)}) — {_hold_wait_reason()}"
        else:
            action_stance = "REDUCE"
            stance_mode = "reduce"
            stance_reason = "Business Conviction ต่ำและ Valuation ไม่พร้อมใช้งาน"
    elif reverse_dcf_upside is not None and reverse_dcf_upside < MIN_BUY_UPSIDE_PCT:
        # Applies to every buy stance (buy now, breakout, dip plan) whatever the conviction
        # (conviction < 5.0 already went to REDUCE): a deeply overvalued name waits.
        action_stance = "HOLD_WAIT"
        stance_mode = "wait"
        stance_reason = (
            f"Business Conviction {business_conviction:.1f}/10 แต่ {value_name} 12M upside ({reverse_dcf_upside:+.1f}%) "
            f"ต่ำกว่าเกณฑ์ {MIN_BUY_UPSIDE_PCT:+.0f}% (overvalued) — รอราคาหรือ valuation ดีขึ้นก่อนวางแผนซื้อ"
        )
        if price_above_dcf_range:
            stance_reason += (
                f" (ราคาสูงเกินกว่าที่ DCF อธิบายได้ แม้สมมติโตปีละ {IMPLIED_GROWTH_UPPER_BOUND_PCT:.0f}% "
                "— ส่วนที่เกินคือความคาดหวังที่โมเดลไม่ได้รวม)"
            )
    elif (
        investment_conviction is not None
        and investment_conviction >= 7.5
        and execution_readiness >= 7.0
        and tactical.is_in_buy_zone is True
        and tactical.current_rr_ratio is not None
        and tactical.current_rr_ratio >= MIN_ACTIONABLE_RR
        and freshness_status == "fresh"
        and has_actionable_valuation
    ):
        action_stance = "ACCUMULATE_NOW"
        stance_mode = "active"
        stance_reason = f"คุณภาพพื้นฐานและจังหวะราคาพร้อมสมบูรณ์ใน Buy Zone (R:R {tactical.current_rr_ratio:.2f}:1)"
    elif (
        investment_conviction is not None
        and investment_conviction >= 6.5
        and tactical.price_stage == "STAGE_2_MARKUP"
        and bool(getattr(tactical, "breakout_entry_eligible", False))
        and tactical.breakout_current_rr is not None
        and tactical.breakout_current_rr >= MIN_ACTIONABLE_RR
        and freshness_status == "fresh"
        and has_actionable_valuation
        and (getattr(tactical, "breakout_volume_ratio", None) is None or getattr(tactical, "breakout_volume_ratio", 0) >= 1.50)
    ):
        action_stance = "BREAKOUT_BUY"
        stance_mode = "active"
        stance_reason = f"Stage 2 Breakout เหนือแนวต้าน (${tactical.key_resistance_level}) พร้อม Breakout R:R {tactical.breakout_current_rr:.2f}:1"
    elif business_conviction >= 6.5 and tactical.price_stage == "STAGE_2_MARKUP":
        action_stance = "ACCUMULATE_ON_DIP"
        stance_mode = "conditional"
        current_p = tactical.current_price
        if current_p and tactical.tactical_target_price and current_p >= tactical.tactical_target_price:
            stance_reason = f"ราคา (${current_p}) ชนหรือเกินแนวต้าน (${tactical.tactical_target_price}); ควรรอย่อตัวลงมาใน Buy Zone (${tactical.buy_zone_min}-${tactical.buy_zone_max})"
        elif tactical.current_rr_ratio is None:
            stance_reason = f"อยู่ใน Stage 2 แต่ราคา (${current_p}) อยู่นอก Buy Zone — แผนตั้งรับเมื่อย่อตัวเข้ากรอบ Buy Zone"
        else:
            stance_reason = f"อยู่ใน Stage 2 แต่ราคา (${current_p}) ให้ R:R ({tactical.current_rr_ratio:.2f}:1) ต่ำกว่าเกณฑ์ {MIN_ACTIONABLE_RR:.2f}:1 — แผนตั้งรับเมื่อย่อตัว"
    elif business_conviction >= 5.0:
        action_stance = "HOLD_WAIT"
        stance_mode = "wait"
        stance_reason = _hold_wait_reason()
    else:
        action_stance = "REDUCE"
        stance_mode = "reduce"
        stance_reason = "Business Conviction ต่ำกว่าเกณฑ์"

    # DCF Discrepancy & Actionability Check (Generic DCF vs Reverse DCF)
    warnings_list = []
    if dcf and dcf.is_actionable is False:
        warnings_list.append(
            f"Reverse DCF model flagged informational-only: {why_no_value(dcf)}"
        )
        if "non_actionable_dcf:valuation" not in data_quality_flags:
            data_quality_flags.append("non_actionable_dcf:valuation")

    if quant_signals.dcf_result and dcf:
        dcf_res = quant_signals.dcf_result
        base_scenario = dcf_res.scenarios.get("base")
        base_upside = base_scenario.upside_pct if base_scenario else 0.0
        rdcf_upside = dcf.upside_12m_pct or 0.0
        if dcf_res.valuation_verdict != dcf.valuation_verdict and (dcf_res.is_actionable is False or abs(base_upside - rdcf_upside) >= 30.0):
            warnings_list.append(
                f"Generic DCF ({dcf_res.valuation_verdict.replace('_', ' ')}) และ Reverse DCF ({dcf.valuation_verdict.replace('_', ' ')}) "
                f"ให้ข้อสรุปต่างกันอย่างมีนัยสำคัญ (Generic Upside {base_upside:+.1f}% vs Reverse DCF Upside {rdcf_upside:+.1f}%)"
            )

    if warnings_list:
        quant_signals.dcf_discrepancy_warning = " | ".join(warnings_list)

    # -------------------------------------------------------------
    # Macro Top-Down Linkage
    # -------------------------------------------------------------
    macro_regime_name: Optional[str] = None
    macro_status: Literal["tailwind", "neutral", "headwind", "unavailable"] = "unavailable"
    macro_note: Optional[str] = None

    if macro_context:
        macro_regime_name = macro_context.get("overall_regime") or macro_context.get("regime_name")
        leading = [str(s).lower() for s in macro_context.get("leading_sectors", [])]
        lagging = [str(s).lower() for s in macro_context.get("lagging_sectors", [])]
        stock_sector = (quant_signals.peer_sector or "").strip().lower()

        is_fragile = (
            (quant_signals.solvency_score is not None and quant_signals.solvency_score <= 40.0)
            or (quant_signals.fcf_yield_pct is not None and quant_signals.fcf_yield_pct < 0.0)
        )

        def _sector_in_list(sec_name: str, sec_list: list[str]) -> bool:
            if not sec_name:
                return False
            can = (normalize_to_canonical_sector(sec_name) or "").lower()
            return any(
                item == sec_name or (can and item == can) or item in sec_name or (can and item in can)
                for item in sec_list
            )

        is_leading = _sector_in_list(stock_sector, leading)
        is_lagging = _sector_in_list(stock_sector, lagging)

        regime_str = str(macro_regime_name or "").lower()
        if is_leading or (
            any(k in regime_str for k in ("goldilocks", "reflation", "expansion")) and not is_fragile
        ):
            macro_status = "tailwind"
            macro_note = f"หุ้นหรืออุตสาหกรรม ({stock_sector or 'N/A'}) สอดคล้องกับสภาวะมหภาคเชิงบวก ({macro_regime_name or 'Tailwind'})"
        elif is_lagging or (
            any(k in regime_str for k in ("stagflation", "deflation", "slowdown")) and is_fragile
        ):
            macro_status = "headwind"
            macro_note = f"สภาวะมหภาคเป็นอุปสรรค ({macro_regime_name or 'Headwind'}) ร่วมกับงบการเงินเปราะบาง"
            if is_fragile:
                execution_readiness = min(6.0, execution_readiness)
                if "macro_regime_headwind:scorecard" not in data_quality_flags:
                    data_quality_flags.append("macro_regime_headwind:scorecard")
        else:
            macro_status = "neutral"
            macro_note = f"สภาวะมหภาคเป็นกลางต่อกลุ่มอุตสาหกรรม ({macro_regime_name or 'Neutral'})"

    scorecard = DeterministicScorecard(
        core_conviction_score=core_conviction,
        business_conviction_score=business_conviction,
        investment_conviction_score=investment_conviction,
        execution_readiness_score=execution_readiness,
        action_stance=action_stance,
        action_stance_reason=stance_reason,
        stance_mode=stance_mode,
        setup_readiness_score=round(setup_readiness_score, 1) if setup_readiness_score is not None else None,
        execution_score_breakdown=execution_score_breakdown,
        fundamental_quality_score=round(fund_quality_score, 1) if fund_quality_score is not None else None,
        guidance_expectation_score=round(guidance_expectation_score, 1) if guidance_expectation_score is not None else None,
        analyst_expectations_score=round(analyst_expectations_score, 1) if analyst_expectations_score is not None else None,
        management_guidance_score=round(management_guidance_score, 1) if management_guidance_score is not None else None,
        management_credibility_score=(
            management_credibility.credibility if management_credibility is not None else None
        ),
        valuation_margin_score=round(valuation_margin_score, 1) if valuation_margin_score is not None else None,
        coverage_pct=coverage_pct,
        usable_coverage_pct=usable_coverage_pct,
        verified_coverage_pct=verified_coverage_pct,
        applicable_pillars_count=total_applicable,
        methodology_version="2.1.0",
        reweighting_metadata=reweighting_metadata,
        data_quality_flags=data_quality_flags,
        macro_regime=macro_regime_name,
        macro_alignment_status=macro_status,
        macro_alignment_note=macro_note,
    )

    # -------------------------------------------------------------
    # Deterministic Thesis Falsifiers Generation with Mandatory Source Ref
    # -------------------------------------------------------------
    falsifiers: List[ThesisFalsifier] = []

    # 1. Operating Margin Floor Falsifier
    if dcf and dcf.fixed_parameters.get("base_ebit_margin_pct"):
        base_m = float(dcf.fixed_parameters["base_ebit_margin_pct"])
        if dcf.intrinsic_value_at_peak_margin is not None:
            # The value already counts on the margin going back to the middle of the cycle
            base_m = float(dcf.normalized_mid_cycle_ebit_margin_pct)
        floor_m = round(base_m - 2.5, 1)  # 250 bps margin compression threshold
        falsifiers.append(
            ThesisFalsifier(
                falsifier_id=f"{ticker}_MARGIN_FLOOR",
                metric_name="Operating Margin (EBIT %)",
                condition=f"EBIT margin falls below {floor_m}%",
                threshold_value=floor_m,
                source_basis="forecast_driver_delta",
                source_ref="json-pointer:///fixed_parameters/base_ebit_margin_pct",
                narrative_explanation=f"หากอัตรากำไรจากการดำเนินงานลดลงต่ำกว่า {floor_m}% (ลดลงเกิน 250 bps จากฐานเดิม) แสดงว่าสูญเสีย Pricing Power หรือต้นทุนโครงสร้างเร่งตัวเกินคาด ซึ่งจะลบล้างสมมติฐาน DCF ทันที",
            )
        )

    # 2. Earnings Call Guidance Delivery Falsifier
    if guidance and guidance.status in ("available", "partial") and guidance.source_note_path:
        quotes = getattr(guidance, "key_executive_quotes", None) or getattr(guidance, "guidance_quotes", None) or []
        first_quote = quotes[0] if quotes else None
        falsifiers.append(
            ThesisFalsifier(
                falsifier_id=f"{ticker}_GUIDANCE_MISS",
                metric_name="Management Guidance Delivery",
                condition="Quarterly revenue or billings miss guidance baseline",
                threshold_value=None,
                source_basis="guidance_quote",
                source_ref=guidance.source_note_path,
                source_quote=first_quote,
                narrative_explanation="หากผลประกอบการไตรมาสถัดไปพลาดเป้า Guidance ที่ผู้บริหารให้ไว้ จะส่งผลให้นักวิเคราะห์ปรับลดประมาณการ (Negative Estimate Revisions)",
            )
        )

    # 3. Technical Structure Invalidation Falsifier
    if tactical and tactical.invalidation_stop_loss is not None:
        stop_p = tactical.invalidation_stop_loss
        # A price that is below already must not read like something that may still come
        is_broken = tactical.pullback_entry_status == "below_stop"
        falsifiers.append(
            ThesisFalsifier(
                falsifier_id=f"{ticker}_STOP_LOSS_BREAK",
                metric_name="Structural Support Breakdown",
                condition=f"Already below ${stop_p:.2f}" if is_broken else f"Weekly close below ${stop_p:.2f}",
                threshold_value=stop_p,
                source_basis="statement_baseline",
                source_ref="json-pointer:///tactical_setup/invalidation_stop_loss",
                narrative_explanation=(
                    f"ราคาหลุดแนวรับโครงสร้างสำคัญที่ ${stop_p:.2f} ไปแล้ว รูปแบบการสร้างฐานเดิมใช้ไม่ได้ จนกว่าราคาจะกลับขึ้นมายืนเหนือแนวนี้"
                ) if is_broken else f"หากราคาหลุดแนวรับโครงสร้างสำคัญที่ ${stop_p:.2f} จะถือว่ารูปแบบการสร้างฐานล้มเหลวและเข้าสู่แนวโน้มขาลง",
            )
        )

    return scorecard, falsifiers, data_quality_flags
