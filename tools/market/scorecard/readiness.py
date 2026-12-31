"""The fourth pillar: how well the price stands for buying now, 1 to 10."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from schemas.micro_quant_schemas import InsiderConviction, TacticalSetup


@dataclass(frozen=True)
class Readiness:
    score: float
    setup_score: Optional[float]
    breakdown: Dict[str, Any]


def execution_readiness(tactical: Optional[TacticalSetup], insider: Optional[InsiderConviction]) -> Readiness:
    setup_readiness_score, setup_reason = _setup(tactical) if tactical and tactical.status == "available" else (None, None)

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

    score = round(
        max(1.0, min(10.0, (sum(exec_scores) / len(exec_scores)) / 10.0)) if exec_scores else 5.0,
        1,
    )

    return Readiness(score, setup_readiness_score, {
        "stage": round(stage_score, 1),
        "setup": round(setup_readiness_score, 1) if setup_readiness_score is not None else None,
        "insider": round(insider_score, 1),
        "setup_reason": setup_reason,
    })


def _setup(tactical: TacticalSetup) -> Tuple[float, str]:
    pb_status = getattr(tactical, "pullback_entry_status", "unavailable")
    bo_status = getattr(tactical, "breakout_entry_status", "pre_trigger")
    bo_eligible = getattr(tactical, "breakout_entry_eligible", False)
    curr_rr = tactical.current_rr_ratio
    bo_rr = tactical.breakout_current_rr

    # Evaluate actionable / non-actionable setup matrix
    if bo_eligible and bo_rr is not None and bo_rr >= 1.50:
        return 90.0, "breakout_eligible"
    if pb_status == "in_buy_zone" and curr_rr is not None and curr_rr >= 2.0:
        return 90.0, "in_buy_zone_high_rr"
    if pb_status == "in_buy_zone" and curr_rr is not None and curr_rr >= 1.50:
        return 75.0, "in_buy_zone_moderate_rr"
    if bo_status == "pre_trigger" and pb_status not in ("at_or_above_target", "below_stop"):
        return 55.0, "pre_trigger_structure_intact"
    if pb_status == "between_zone_and_target" and bo_status != "chased":
        return 35.0, "between_buy_zone_and_target"
    if pb_status == "at_or_above_target" and bo_status == "chased":
        return 20.0, "breakout_chased_and_pullback_above_target"
    if bo_status == "chased":
        return 20.0, "breakout_chased"
    if pb_status == "at_or_above_target":
        return 25.0, "pullback_above_target"
    if bo_status == "expired" or pb_status == "below_stop":
        return 10.0, "setup_expired_or_below_stop"
    return 35.0, "tactical_non_actionable"
