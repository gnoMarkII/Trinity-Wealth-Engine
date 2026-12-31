"""The third pillar, 0 to 100: how far the price is from what the stock is worth."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import List, Optional, Tuple

from core.equity_analytics.bank_value import careful_upside_pct, is_far_above_the_price
from core.equity_analytics.no_value import why_no_value
from core.equity_analytics.valuation_bands import (
    BELOW_DCF_RANGE_MAX_VALUATION_SCORE,
    IMPLIED_GROWTH_LOWER_BOUND_PCT,
    IMPLIED_GROWTH_UPPER_BOUND_PCT,
    UNCERTAIN_VALUE_MIN_VALUATION_SCORE,
)
from schemas.micro_quant_schemas import QuantSignals, ReverseDCFResult


@dataclass(frozen=True)
class Valuation:
    score: Optional[float]  # None: nothing that a decision may rest on
    dcf_is_actionable: bool
    price_above_dcf_range: bool
    flags: Tuple[str, ...]


def _score_of_upside(upside_pct: float) -> float:
    if upside_pct >= 30.0:
        return 95.0
    if upside_pct >= 15.0:
        return 80.0
    if upside_pct >= 0.0:
        return 60.0
    return 40.0 if upside_pct >= -15.0 else 20.0


def valuation_margin(signals: QuantSignals, dcf: Optional[ReverseDCFResult]) -> Valuation:
    flags: List[str] = []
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
            flags.append("valuation_capped_price_below_dcf_range:scorecard")
        elif price_above_dcf_range:
            flags.append("price_above_dcf_range:scorecard")
    elif dcf and dcf.status == "not_applicable" and getattr(dcf, "alternative_upside_12m_pct", None) is not None:
        price = signals.atomic_market_snapshot and signals.atomic_market_snapshot.analysis_price
        value, target, basis = dcf.alternative_intrinsic_value, dcf.alternative_target_price_12m, dcf.bank_value_basis
        by_this_year = _score_of_upside(dcf.alternative_upside_12m_pct)
        val_scores.append(by_this_year)
        figures = (price, target, value, basis.value_on_average_roe, basis.cost_of_equity_pct) if basis else ()
        if figures and all(figures):
            careful = careful_upside_pct(*(Decimal(str(f)) for f in (dcf.alternative_upside_12m_pct, *figures)))
            val_scores = [_score_of_upside(float(careful))]
            if val_scores != [by_this_year]:
                flags.append("valuation_scored_on_careful_value:scorecard")
        if basis and basis.values_disagree:
            # Cheap, or dear, only if this year's profit lasts: no reason to buy or to sell on its own.
            val_scores = [max(UNCERTAIN_VALUE_MIN_VALUATION_SCORE, min(s, BELOW_DCF_RANGE_MAX_VALUATION_SCORE)) for s in val_scores]
            flags.append("valuation_capped_values_disagree:scorecard")
        if basis and price and value and is_far_above_the_price(Decimal(str(price)), Decimal(str(value))):
            val_scores = [min(s, BELOW_DCF_RANGE_MAX_VALUATION_SCORE) for s in val_scores]
            flags.append("valuation_capped_value_far_above_price:scorecard")
    elif signals.value_score is not None and dcf_is_actionable:
        val_scores.append(signals.value_score)
        withheld = dcf and dcf.bank_value_basis and dcf.alternative_withheld_reason
        # The same unusual profit makes the P/E low and the price to book high.
        neutral = max(UNCERTAIN_VALUE_MIN_VALUATION_SCORE, min(signals.value_score, BELOW_DCF_RANGE_MAX_VALUATION_SCORE))
        if withheld and signals.value_score != neutral:
            val_scores = [neutral]
            flags.append("valuation_capped_unusual_return:scorecard")

    score = round(sum(val_scores) / len(val_scores), 1) if val_scores else None
    return Valuation(score, dcf_is_actionable, price_above_dcf_range, tuple(flags))


def warning_about_the_models(signals: QuantSignals, dcf: Optional[ReverseDCFResult]) -> Optional[str]:
    """What to say when the DCF is for information only, or the two DCF models come to different answers."""
    warnings_list = []
    if dcf and dcf.is_actionable is False:
        warnings_list.append(
            f"Reverse DCF model flagged informational-only: {why_no_value(dcf)}"
        )

    if signals.dcf_result and dcf:
        dcf_res = signals.dcf_result
        base_scenario = dcf_res.scenarios.get("base")
        base_upside = base_scenario.upside_pct if base_scenario else 0.0
        rdcf_upside = dcf.upside_12m_pct or 0.0
        if dcf_res.valuation_verdict != dcf.valuation_verdict and (dcf_res.is_actionable is False or abs(base_upside - rdcf_upside) >= 30.0):
            warnings_list.append(
                f"Generic DCF ({dcf_res.valuation_verdict.replace('_', ' ')}) และ Reverse DCF ({dcf.valuation_verdict.replace('_', ' ')}) "
                f"ให้ข้อสรุปต่างกันอย่างมีนัยสำคัญ (Generic Upside {base_upside:+.1f}% vs Reverse DCF Upside {rdcf_upside:+.1f}%)"
            )

    return " | ".join(warnings_list) or None
