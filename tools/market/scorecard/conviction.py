"""The pillars weighed together, and how much of the data they rest on."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from core.equity_analytics.no_value import why_no_value
from schemas.micro_quant_schemas import (
    EarningsGuidanceContext, PiotroskiFScoreBreakdown, QuantSignals, ReverseDCFResult, TacticalSetup,
)


@dataclass(frozen=True)
class Convictions:
    business: Optional[float]  # the business alone
    investment: Optional[float]  # with the price; None without a value
    core: float
    reweighting: Optional[Dict[str, Any]]
    flags: Tuple[str, ...]


@dataclass(frozen=True)
class Coverage:
    usable_pct: float
    verified_pct: float
    applicable_pillars: int


def _weighted_conviction(parts: List[Tuple[str, Optional[float], float]]) -> Tuple[Optional[float], dict[str, float]]:
    present = [(name, score, w) for name, score, w in parts if score is not None]
    if not present:
        return None, {}
    total_w = sum(w for _, _, w in present)
    blended = sum(score * w for _, score, w in present) / total_w
    weights = {name: round(w / total_w, 4) for name, _, w in present}
    return round(max(1.0, min(10.0, blended / 10.0)), 1), weights


def convictions(
    quality: Optional[float], expected: Optional[float], value: Optional[float], dcf: Optional[ReverseDCFResult],
) -> Convictions:
    """Missing data is not neutral evidence: an absent pillar is left out and the others weigh more."""
    flags: List[str] = []
    excluded_pillars: List[str] = []
    if quality is None:
        excluded_pillars.append("fundamental")
        flags.append("fundamental_pillar_unavailable:scorecard")
    if expected is None:
        excluded_pillars.append("expectations")
        flags.append("expectations_pillar_unavailable:scorecard")

    business, business_weights = _weighted_conviction([
        ("fundamental", quality, 0.55),
        ("expectations", expected, 0.45),
    ])

    if value is not None:
        investment, investment_weights = _weighted_conviction([
            ("fundamental", quality, 0.40),
            ("expectations", expected, 0.30),
            ("valuation", value, 0.30),
        ])
        reweighting = (
            {
                "excluded_pillars": excluded_pillars,
                "weights_used": investment_weights,
                "reason": "pillar_data_unavailable",
            }
            if excluded_pillars
            else None
        )
        core = investment
    else:
        investment = None
        reweighting = {
            "excluded_pillars": ["valuation", *excluded_pillars],
            "weights_used": business_weights,
            "reason": why_no_value(dcf),
        }
        core = business
    if core is None:
        core = 5.0  # schema default; the stance is INSUFFICIENT_DATA then
    return Convictions(business, investment, core, reweighting, tuple(flags))


def coverage(
    signals: QuantSignals, piotroski: Optional[PiotroskiFScoreBreakdown], guidance: Optional[EarningsGuidanceContext],
    dcf: Optional[ReverseDCFResult], dcf_is_actionable: bool, tactical: Optional[TacticalSetup],
) -> Coverage:
    """Pillars that do not apply to the stock are not counted."""
    total_applicable = 0
    usable_count = 0
    verified_count = 0

    # Pillar 1: Fundamental
    if piotroski is None or piotroski.status != "not_applicable":
        total_applicable += 1
        if (piotroski and piotroski.status in ("available", "partial")) or signals.quality_score is not None:
            usable_count += 1
        if (piotroski and piotroski.status == "available") or signals.quality_score is not None:
            verified_count += 1

    # Pillar 2: Guidance
    total_applicable += 1
    if (guidance and guidance.status in ("available", "partial")) or signals.eps_revision_net_30d is not None or signals.eps_estimate_change_30d_pct is not None:
        usable_count += 1
    if guidance and guidance.status == "available":
        verified_count += 1

    # Pillar 3: Valuation
    if dcf is None or dcf.status != "not_applicable":
        total_applicable += 1
        if (dcf and dcf.status in ("available", "partial")) or signals.value_score is not None:
            usable_count += 1
        if (dcf and dcf.status == "available" and dcf_is_actionable) or (signals.value_score is not None and dcf_is_actionable):
            verified_count += 1

    # Pillar 4: Execution Timing
    total_applicable += 1
    if (tactical and tactical.status in ("available", "partial")) or (signals.beta is not None or signals.adtv_local_currency is not None):
        usable_count += 1
    if tactical and tactical.status == "available":
        verified_count += 1

    usable = round((usable_count / total_applicable) * 100.0, 1) if total_applicable > 0 else 100.0
    verified = round((verified_count / total_applicable) * 100.0, 1) if total_applicable > 0 else 100.0
    return Coverage(usable, verified, total_applicable)
