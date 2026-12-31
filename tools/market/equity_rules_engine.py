"""Deterministic 4-Pillar Equity Rules Engine & Thesis Scorecard.

คำนวณ Core Conviction Score, Execution Readiness Score, Action Stance, Coverage %, และ Thesis Falsifiers
ด้วย Python 100% (Deterministic Invariant) ปราศจากการสุ่มหรือการประเมินตัวเลขโดย LLM
"""
from typing import Any, List, Optional, Tuple
import json
import os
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
from core.equity_analytics.management_credibility import CredibilityAssessment
from core.portfolio_advisory.sector_mapping import normalize_to_canonical_sector
from tools.market.scorecard.conviction import convictions, coverage
from tools.market.scorecard.falsifiers import thesis_falsifiers
from tools.market.scorecard.macro_link import macro_link
from tools.market.scorecard.pillars import expectations, fundamental_quality
from tools.market.scorecard.readiness import execution_readiness
from tools.market.scorecard.stance import decide_stance
from tools.market.scorecard.valuation_pillar import valuation_margin, warning_about_the_models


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
    quality = fundamental_quality(quant_signals, piotroski)
    expected = expectations(quant_signals, guidance, management_credibility)
    valuation = valuation_margin(quant_signals, dcf)
    conviction = convictions(quality, expected.score, valuation.score, dcf)
    readiness = execution_readiness(tactical, insider)
    covered = coverage(quant_signals, piotroski, guidance, dcf, valuation.dcf_is_actionable, tactical)
    stance = decide_stance(quant_signals, dcf, tactical, valuation, conviction, readiness.score, covered.usable_pct)
    macro = macro_link(quant_signals, macro_context)

    data_quality_flags: List[str] = [*quant_signals.data_quality_flags, *expected.flags, *valuation.flags]

    def note_once(flag: str) -> None:
        if flag not in data_quality_flags:
            data_quality_flags.append(flag)

    if valuation.score is None:
        note_once("valuation_not_actionable:scorecard")
    data_quality_flags.extend(conviction.flags)
    if dcf and dcf.is_actionable is False:
        note_once("non_actionable_dcf:valuation")
    if macro.max_readiness is not None:
        note_once("macro_regime_headwind:scorecard")

    models_disagree = warning_about_the_models(quant_signals, dcf)
    if models_disagree:
        quant_signals.dcf_discrepancy_warning = models_disagree

    scorecard = DeterministicScorecard(
        core_conviction_score=conviction.core,
        business_conviction_score=conviction.business,
        investment_conviction_score=conviction.investment,
        execution_readiness_score=(
            readiness.score if macro.max_readiness is None else min(macro.max_readiness, readiness.score)
        ),
        action_stance=stance.action,
        action_stance_reason=stance.reason,
        stance_mode=stance.mode,
        setup_readiness_score=_one_decimal(readiness.setup_score),
        execution_score_breakdown=readiness.breakdown,
        fundamental_quality_score=_one_decimal(quality),
        guidance_expectation_score=_one_decimal(expected.score),
        analyst_expectations_score=_one_decimal(expected.analysts),
        management_guidance_score=_one_decimal(expected.management),
        management_credibility_score=(
            management_credibility.credibility if management_credibility is not None else None
        ),
        valuation_margin_score=_one_decimal(valuation.score),
        coverage_pct=covered.usable_pct,
        usable_coverage_pct=covered.usable_pct,
        verified_coverage_pct=covered.verified_pct,
        applicable_pillars_count=covered.applicable_pillars,
        methodology_version="2.1.0",
        reweighting_metadata=conviction.reweighting,
        data_quality_flags=data_quality_flags,
        macro_regime=macro.regime,
        macro_alignment_status=macro.status,
        macro_alignment_note=macro.note,
    )
    return scorecard, thesis_falsifiers(ticker, dcf, guidance, tactical), data_quality_flags


def _one_decimal(score: Optional[float]) -> Optional[float]:
    return round(score, 1) if score is not None else None
