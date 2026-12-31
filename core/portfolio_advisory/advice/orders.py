"""Go through the holdings one by one: decide, and turn a decision to trade into an order."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_DOWN
from typing import Any, Dict, List, Literal, Optional

from core.portfolio_advisory.advice.decision import Decision, decide, hold_back_in_drawdown, with_change
from core.portfolio_advisory.advice.holding import (
    Holding,
    Place,
    Signals,
    above_zero,
    find_place,
    find_unusable_price,
    read_signals,
    stale_price_limit,
)
from core.portfolio_advisory.advice.inputs import Buckets, extract
from core.portfolio_advisory.advice.overall_risk import OverallRisk, SectorView
from core.portfolio_advisory.guardrails import safe_decimal
from core.portfolio_advisory.lot_rounding import calculate_fee_inclusive_lot_sizing, calculate_market_lot_sizing
from core.portfolio_advisory.models import (
    AdvisoryActionCode,
    DataAnomalyWarning,
    HoldingAdvisoryItem,
    LotSizingBreakdown,
    QuarantinedHoldingItem,
)
from core.portfolio_advisory.order_budget import BuyOrder


@dataclass
class Advice:
    """The advice so far; a holding is known by its position in the list."""

    items: List[HoldingAdvisoryItem] = field(default_factory=list)
    quarantined: List[QuarantinedHoldingItem] = field(default_factory=list)
    markets: Dict[int, Literal["TH", "US", "GLOBAL"]] = field(default_factory=dict)
    betas: Dict[int, Decimal] = field(default_factory=dict)
    buy_orders: List[BuyOrder] = field(default_factory=list)
    # Holdings to trim because their bucket is over target: bucket -> {position in the list: % over its own target}
    bucket_trims: Dict[str, Dict[int, Decimal]] = field(default_factory=dict)


def advise_holdings(
    raw_holdings: List[Any],
    holdings: List[Holding],
    *,
    buckets: Buckets,
    risk: OverallRisk,
    sectors: SectorView,
    stock_value_thb: Dict[str, Decimal],
    fx_rate: Optional[Decimal],
    warnings: List[DataAnomalyWarning],
) -> Advice:
    """``stock_value_thb`` is what each stock already adds up to, through funds too; advice to buy adds to it."""
    advice = Advice()
    for position, (raw, h) in enumerate(zip(raw_holdings, holdings)):
        bucket_id = extract(raw, "bucket_id")
        if unusable := find_unusable_price(h):
            warning, quarantined = unusable
            warnings.append(warning)
            advice.quarantined.append(quarantined)
            advice.items.append(_quarantined_item(h, bucket_id, buckets, warning))
            continue

        stale_limit_days = stale_price_limit(h, warnings)
        signals = read_signals(h)
        place = find_place(bucket_id, h, buckets, risk)
        decision = decide(h, signals, place, risk, stale_limit_days)
        if decision.is_bucket_trim:
            advice.bucket_trims.setdefault(str(bucket_id), {})[position] = place.weight_drift_pct
        decision = hold_back_in_drawdown(decision, signals, place, risk.drawdown)
        decision, sizing = _size(h, signals, decision, stock_value_thb, risk.total_nav_thb, fx_rate)
        if sizing and decision.change_thb > Decimal("0") and sizing.amount_native > Decimal("0"):
            stock_value_thb[h.bare_symbol] = stock_value_thb.get(h.bare_symbol, h.value_thb) + decision.change_thb
            advice.buy_orders.append(BuyOrder(
                key=position,
                wanted=sizing,
                market=h.execution_market,
                is_immediate=decision.is_immediate,
                conviction=signals.core_conviction,
                adtv_native=_traded_value(h),
                volatility_pct=_volatility(h),
            ))

        advice.markets[position] = h.execution_market
        if signals.beta:
            advice.betas[position] = signals.beta
        advice.items.append(_item(h, signals, place, decision, sizing, buckets, sectors))
    return advice


def _traded_value(h: Holding) -> Optional[Decimal]:
    return above_zero(h.analysis.daily_traded_value if h.analysis is not None else None, "0.01")


def _volatility(h: Holding) -> Optional[Decimal]:
    return above_zero(h.analysis.volatility_pct if h.analysis is not None else None, "0.0001")


def _size(
    h: Holding,
    s: Signals,
    decision: Decision,
    stock_value_thb: Dict[str, Decimal],
    total_nav_thb: Decimal,
    fx_rate: Optional[Decimal],
) -> tuple[Decision, Optional[LotSizingBreakdown]]:
    """The size of the order in whole lots; a buy may fill a stock up to its limit, never past it."""
    held_thb = stock_value_thb.get(h.bare_symbol, h.value_thb)
    is_limited = False
    if h.is_direct_stock and decision.change_thb > Decimal("0"):
        room_thb = h.cap.pct / Decimal("100") * total_nav_thb - held_thb
        if room_thb < decision.change_thb:
            is_limited = True
            decision = with_change(
                decision,
                max(room_thb, Decimal("0")).quantize(Decimal("0.01"), rounding=ROUND_DOWN),
                f" (ลดยอดซื้อไม่ให้เกินเพดานหุ้นรายตัว {h.cap.pct:g}% ของพอร์ต)",
            )

    sizing = _lots(h, s, decision, fx_rate)
    if is_limited and (sizing is None or sizing.amount_native <= Decimal("0")):
        held_pct = safe_decimal(held_thb / total_nav_thb * Decimal("100"), quantum="0.1")
        return Decision(
            AdvisoryActionCode.HOLD_WITHIN_BAND,
            f"มีสัญญาณซื้อ แต่ถือหุ้นตัวนี้รวมที่อยู่ในกองทุนแล้ว {held_pct}% "
            f"เต็มเพดานหุ้นรายตัว {h.cap.pct:g}% ของพอร์ต — ไม่ซื้อเพิ่ม",
        ), None
    return decision, sizing


def _lots(h: Holding, s: Signals, decision: Decision, fx_rate: Optional[Decimal]) -> Optional[LotSizingBreakdown]:
    """Fee-inclusive for buys, and by the rules of the exchange or fund."""
    if decision.change_thb == Decimal("0") or h.price <= Decimal("0"):
        return None
    waits_for_the_zone = (
        decision.action == AdvisoryActionCode.ACCUMULATE_ON_DIP and s.buy_zone_max is not None and s.buy_zone_max > Decimal("0")
    )
    price = s.buy_zone_max if waits_for_the_zone else h.price
    amount_native = abs(decision.change_thb / fx_rate if h.currency == "USD" else decision.change_thb)
    if decision.change_thb < Decimal("0"):
        return calculate_market_lot_sizing(
            market=h.execution_market,
            native_currency=h.currency,
            target_amount_native=amount_native,
            current_price_native=price,
            fx_rate=fx_rate,
            is_tax_locked=h.is_locked,
        )
    return calculate_fee_inclusive_lot_sizing(
        market=h.execution_market,
        native_currency=h.currency,
        max_cash_budget_native=safe_decimal(amount_native, quantum="0.01") or Decimal("0.00"),
        current_price_native=price,
        fx_rate=fx_rate,
        adtv_native=_traded_value(h),
        annualized_volatility_pct=_volatility(h),
        is_tax_locked=h.is_locked,
    )


def _quarantined_item(h: Holding, bucket_id: Any, buckets: Buckets, warning: DataAnomalyWarning) -> HoldingAdvisoryItem:
    return HoldingAdvisoryItem(
        symbol=h.symbol,
        asset_name=h.name,
        asset_type=h.asset_type,
        market=h.market,
        native_currency=h.currency,
        evaluation_track=h.track,
        bucket_id=bucket_id,
        bucket_name=buckets.names.get(str(bucket_id)),
        current_units=h.units,
        current_price_native=h.price,
        current_value_thb=h.value_thb,
        current_weight_pct=h.weight_pct,
        target_weight_pct=h.weight_pct,
        weight_drift_pct=Decimal("0.0"),
        action_code=AdvisoryActionCode.QUARANTINED_DATA_ANOMALY,
        action_rationale=f"กักกันสินทรัพย์ชั่วคราว: {warning.message}",
        data_warnings=[warning.message],
    )


def _item(
    h: Holding, s: Signals, place: Place, decision: Decision, sizing: Optional[LotSizingBreakdown], buckets: Buckets, sectors: SectorView,
) -> HoldingAdvisoryItem:
    quadrant = sectors.quadrant_of(h.sector)
    is_waiting = decision.action == AdvisoryActionCode.WAIT_PRICE_REFRESH
    return HoldingAdvisoryItem(
        symbol=h.symbol,
        asset_name=h.name,
        asset_type=h.asset_type,
        market=h.market,
        native_currency=h.currency,
        evaluation_track=h.track,
        bucket_id=place.bucket_id,
        bucket_name=buckets.names.get(str(place.bucket_id)),
        current_units=h.units,
        current_price_native=h.price,
        current_value_thb=h.value_thb,
        current_weight_pct=h.weight_pct,
        target_weight_pct=place.target_weight_pct,
        weight_drift_pct=place.weight_drift_pct,
        action_code=decision.action,
        action_rationale=decision.reason,
        lot_sizing=sizing,
        is_immediate_execution=decision.is_immediate,
        conditional_buy_zone_min=s.buy_zone_min,
        conditional_buy_zone_max=s.buy_zone_max,
        core_conviction_score=s.core_conviction,
        business_conviction_score=s.business_conviction,
        price_stage=s.price_stage,
        live_upside_12m_pct=s.live_upside_pct,
        macro_alignment=sectors.alignment_of(h.sector, quadrant),
        sector_quadrant=quadrant,
        breached_falsifiers=[] if is_waiting else list(s.breached),
        data_warnings=[decision.held_back] if decision.held_back else [],
    )
