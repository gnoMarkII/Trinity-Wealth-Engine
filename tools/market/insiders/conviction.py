"""What the trades of the last 90 days say."""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, Tuple

from schemas.micro_quant_schemas import InsiderConviction
from tools.market.insiders.tally import Tally

CLUSTER_OF_HEADS = 2
CLUSTER_OF_BUYERS = 3
CLUSTER_CENTS = 100_000_00


def _signal(tally: Tally, needs_review: bool, is_authoritative: bool) -> Tuple[str, str]:
    """(status, confidence)"""
    if needs_review:
        return "requires_review", "unavailable"
    confidence = "high" if is_authoritative else "moderate"
    many_buyers = len(tally.buyers) >= CLUSTER_OF_BUYERS and tally.bought.cents >= CLUSTER_CENTS
    if len(tally.heads_buying) >= CLUSTER_OF_HEADS or many_buyers:
        return "bullish_cluster", confidence
    if tally.bought.lots:
        return "moderate_buying", confidence
    if tally.sold.lots:
        return "selling_activity", confidence
    return "neutral_no_signal", confidence


def _usd(cents: int) -> float:
    return float(Decimal(cents) / Decimal(100))


def _usd_text(cents: int) -> str:
    return f"{Decimal(cents) / Decimal(100):.2f}"


def make_conviction(tally: Tally, set_aside: Any, is_authoritative: bool) -> InsiderConviction:
    review: Dict[str, Any] = set_aside if isinstance(set_aside, dict) else {}
    needs_review = review.get("requires_review", False)
    status, confidence = _signal(tally, needs_review, is_authoritative)
    bought, sold, by_plan, otherwise = tally.bought, tally.sold, tally.sold_by_plan, tally.sold_otherwise
    return InsiderConviction(
        open_market_p_count_90d=bought.lots,
        open_market_p_value_usd=_usd(bought.cents),
        open_market_p_value_cents=bought.cents,
        open_market_p_value_usd_str=_usd_text(bought.cents),
        open_market_s_count_90d=sold.lots,
        open_market_s_value_usd=_usd(sold.cents),
        open_market_s_value_cents=sold.cents,
        open_market_s_value_usd_str=_usd_text(sold.cents),
        rule_10b5_1_s_count_90d=by_plan.lots,
        rule_10b5_1_s_value_usd=_usd(by_plan.cents),
        rule_10b5_1_s_value_cents=by_plan.cents,
        rule_10b5_1_s_value_usd_str=_usd_text(by_plan.cents),
        unflagged_s_count_90d=otherwise.lots,
        unflagged_s_value_usd=_usd(otherwise.cents),
        unflagged_s_value_cents=otherwise.cents,
        unflagged_s_value_usd_str=_usd_text(otherwise.cents),
        tax_withholding_count_90d=tally.withheld_for_tax.lots,
        tax_withholding_value_usd=_usd(tally.withheld_for_tax.cents),
        exercise_count_90d=tally.exercised.lots,
        c_suite_p_count=tally.lots_of_heads,
        filing_count_90d=len(bought.filings | sold.filings),
        transaction_lot_count_90d=bought.lots + sold.lots,
        rule_10b5_1_filing_count_90d=len(by_plan.filings),
        rule_10b5_1_lot_count_90d=by_plan.lots,
        quarantined_filing_count_90d=review.get("quarantined_filing_count_90d", 0),
        quarantined_lot_count_90d=review.get("quarantined_lot_count_90d", 0),
        insider_buy_range_min=round(min(tally.prices_paid), 2) if tally.prices_paid else None,
        insider_buy_range_max=round(max(tally.prices_paid), 2) if tally.prices_paid else None,
        signal_confidence=confidence,
        amendment_unresolved=needs_review,
        status=status,
        data_status="partial" if needs_review else "available",
    )
