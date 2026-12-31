"""Two of the four pillars, 0 to 100: the quality of the business, and what is expected of it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from core.equity_analytics.management_credibility import CredibilityAssessment
from schemas.micro_quant_schemas import EarningsGuidanceContext, PiotroskiFScoreBreakdown, QuantSignals


@dataclass(frozen=True)
class Expectations:
    management: Optional[float]
    analysts: Optional[float]
    score: Optional[float]
    flags: Tuple[str, ...]


def fundamental_quality(signals: QuantSignals, piotroski: Optional[PiotroskiFScoreBreakdown]) -> Optional[float]:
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
    elif signals.quality_score is not None:
        fund_scores.append(signals.quality_score)

    if signals.ocf_to_net_income is not None:
        ratio = signals.ocf_to_net_income
        if ratio >= 1.2:
            fund_scores.append(100.0)
        elif ratio >= 0.9:
            fund_scores.append(80.0)
        elif ratio >= 0.5:
            fund_scores.append(50.0)
        else:
            fund_scores.append(20.0)

    if signals.roic_pct is not None:
        roic = signals.roic_pct
        if roic >= 20.0:
            fund_scores.append(95.0)
        elif roic >= 12.0:
            fund_scores.append(80.0)
        elif roic >= 6.0:
            fund_scores.append(55.0)
        else:
            fund_scores.append(30.0)

    # Missing data is not neutral evidence: an absent pillar is excluded and the rest reweighted.
    return (sum(fund_scores) / len(fund_scores)) if fund_scores else None


def expectations(
    signals: QuantSignals, guidance: Optional[EarningsGuidanceContext], credibility: Optional[CredibilityAssessment],
) -> Expectations:
    flags: List[str] = []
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
    if signals.eps_estimate_change_30d_pct is not None:
        chg = signals.eps_estimate_change_30d_pct
        analyst_scores.append(round(max(0.0, min(100.0, 50.0 + chg * 10.0)), 1))
    elif signals.eps_revision_net_30d is not None:
        rev_net = signals.eps_revision_net_30d
        if rev_net > 2:
            analyst_scores.append(90.0)
        elif rev_net > 0:
            analyst_scores.append(65.0)
        elif rev_net == 0:
            analyst_scores.append(50.0)
        else:
            analyst_scores.append(35.0)
    else:
        derived_features = getattr(signals.evidence_snapshot, "derived_features", None) or {}
        consensus_meta = derived_features.get("consensus_expectation")
        if isinstance(consensus_meta, dict) and consensus_meta.get("eps_momentum_score") is not None:
            analyst_scores.append(float(consensus_meta["eps_momentum_score"]))

    management = round(sum(mgmt_scores) / len(mgmt_scores), 1) if mgmt_scores else None
    analysts = round(sum(analyst_scores) / len(analyst_scores), 1) if analyst_scores else None

    if management is not None and analysts is not None:
        score = round((management * 0.5) + (analysts * 0.5), 1)
    elif management is not None:
        score = management
    elif analysts is not None:
        score = analysts
    else:
        score = None

    # Earnings-call promise ledger (core.equity_analytics.management_credibility): broken promises
    # add a management item, but the pillar keeps the lower of with/without it, so the item can only
    # pull the score down -- never lift a weak pillar or create one where no expectations data exists.
    if credibility is not None:
        if credibility.status == "low_confidence":
            flags.append("management_credibility_low_confidence:scorecard")
        elif (
            credibility.status == "penalty"
            and credibility.penalty_score is not None
            and score is not None
        ):
            penalised_mgmt_scores = mgmt_scores + [credibility.penalty_score]
            penalised_mgmt = round(sum(penalised_mgmt_scores) / len(penalised_mgmt_scores), 1)
            penalised_expectation = (
                round((penalised_mgmt * 0.5) + (analysts * 0.5), 1)
                if analysts is not None
                else penalised_mgmt
            )
            if penalised_expectation < score:
                management = penalised_mgmt
                score = penalised_expectation
                flags.append("management_credibility_penalty:scorecard")

    return Expectations(management, analysts, score, tuple(flags))
