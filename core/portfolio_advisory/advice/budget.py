"""Bring the orders of all holdings within the targets of the buckets and the cash at hand."""
from __future__ import annotations

from decimal import Decimal
from typing import Dict, List, Literal, Optional, Set

from core.portfolio_advisory.advice.decision import BUCKET_DRIFT_TO_TRIM_PCT
from core.portfolio_advisory.advice.inputs import Buckets, Cash
from core.portfolio_advisory.advice.orders import Advice
from core.portfolio_advisory.advice.overall_risk import OverallRisk
from core.portfolio_advisory.lot_rounding import calculate_market_lot_sizing
from core.portfolio_advisory.models import (
    AdvisoryActionCode,
    DataAnomalyWarning,
    DualCurrencyCashPlan,
    HoldingAdvisoryItem,
)
from core.portfolio_advisory.order_budget import BuyOrder, FundedPlan, fund_buys, limit_buys_to_buckets, share_bucket_trim


def fit_to_buckets(advice: Advice, buckets: Buckets, cash: Cash, risk: OverallRisk, fx_rate: Optional[Decimal]) -> List[BuyOrder]:
    """Size the sales of buckets over their target; returns the purchases that the buckets have room for."""
    for bucket, over_target in advice.bucket_trims.items():
        _size_bucket_trims(
            advice.items, over_target,
            bucket_id=bucket,
            bucket_name=buckets.names.get(bucket, bucket),
            actual_pct=risk.bucket_pct[bucket],
            target_pct=buckets.target_pct[bucket],
            total_nav_thb=risk.total_nav_thb,
            fx_rate=fx_rate,
            markets=advice.markets,
        )
    return _keep_buys_within_buckets(
        advice.items, advice.buy_orders,
        trimmed={
            bucket for bucket, group in advice.bucket_trims.items()
            if any(advice.items[idx].action_code == AdvisoryActionCode.TRIM_OVERWEIGHT for idx in group)
        },
        # Cash kept in a bucket is part of it already, so spending it there does not fill the bucket
        room_thb={
            bucket: (target_pct + BUCKET_DRIFT_TO_TRIM_PCT) / Decimal("100") * risk.total_nav_thb
            - buckets.actual_thb[bucket] + cash.by_bucket_thb.get(bucket, Decimal("0"))
            for bucket, target_pct in buckets.target_pct.items()
        },
        actual_pct=risk.bucket_pct,
        target_pct=buckets.target_pct,
        fx_rate=fx_rate,
    )


def plan_cash(
    items: List[HoldingAdvisoryItem], orders: List[BuyOrder], cash: Cash, fx_rate: Optional[Decimal], warnings: List[DataAnomalyWarning],
) -> DualCurrencyCashPlan:
    """Cash Overdraft & FX Pool Guard (I5): orders, fees included, stay within the cash at hand."""
    funded = fund_buys(orders, cash.thb, cash.usd, fx_rate)
    warnings.extend(_apply_funding(items, funded))
    to_convert_thb = funded.immediate_conversion_thb
    if to_convert_thb > Decimal("0"):
        warnings.append(DataAnomalyWarning(
            guardrail_code="CASH_OVERDRAFT_AND_FX_POOL_GUARD",
            ticker="CASH_USD",
            message=f"คำสั่งซื้อหุ้น US วันนี้รวมค่าธรรมเนียมเกินเงินสดดอลลาร์ในพอร์ต (${cash.usd}). ต้องแลกเงินบาทเพิ่ม {to_convert_thb:,.2f} THB",
            severity="warning",
            remedy_hint="Convert THB to USD in Dime/broker before executing US buy orders.",
        ))
    return DualCurrencyCashPlan(
        cash_thb_available=cash.thb,
        cash_usd_available=cash.usd,
        usd_thb_fx_rate=fx_rate,
        immediate_deploy_thb=funded.total("THB", immediate=True),
        immediate_deploy_usd=funded.total("USD", immediate=True),
        conditional_limit_order_thb=funded.total("THB", immediate=False),
        conditional_limit_order_usd=funded.total("USD", immediate=False),
        thb_surplus_after_immediate=funded.after_immediate.thb,
        usd_surplus_after_immediate=funded.after_immediate.usd,
        fx_conversion_needed_thb=to_convert_thb,
        cash_thb_after_all_orders=funded.after_all.thb,
        cash_usd_after_all_orders=funded.after_all.usd,
    )


def _size_bucket_trims(
    holdings: List[HoldingAdvisoryItem],
    over_target: Dict[int, Decimal],
    *,
    bucket_id: str,
    bucket_name: str,
    actual_pct: Decimal,
    target_pct: Decimal,
    total_nav_thb: Decimal,
    fx_rate: Optional[Decimal],
    markets: Dict[int, Literal["TH", "US", "GLOBAL"]],
) -> None:
    """Size the sales of one bucket so that together they bring it down to its target, not below."""
    sold_elsewhere_thb = sum(
        (
            h.lot_sizing.amount_thb for idx, h in enumerate(holdings)
            if idx not in over_target and str(h.bucket_id) == bucket_id and h.lot_sizing
            and h.action_code in (AdvisoryActionCode.URGENT_REDUCE, AdvisoryActionCode.TRIM_OVERWEIGHT)
        ),
        Decimal("0"),
    )
    shares = share_bucket_trim(
        excess_pct=actual_pct - target_pct,
        sold_elsewhere_pct=sold_elsewhere_thb / total_nav_thb * Decimal("100"),
        over_target=over_target,
        oversized=[idx for idx in over_target if holdings[idx].current_weight_pct > Decimal("30.0")],
    )
    for idx in over_target:
        h = holdings[idx]
        over = f"ทำให้ถัง '{bucket_name}' เกินเป้าหมาย ({actual_pct}% เทียบเป้า {target_pct}%)"
        trim_pct = shares.get(idx)
        if trim_pct is None:
            h.action_code = AdvisoryActionCode.HOLD_WITHIN_BAND
            h.is_immediate_execution = False
            h.action_rationale = (
                f"สัดส่วน ({h.current_weight_pct}%) {over} — แต่รายการขายอื่นในถังลดส่วนที่เกินได้พอแล้ว จึงถือไว้"
            )
            continue
        shared = " (แบ่งส่วนที่เกินกับรายการขายอื่นในถัง)" if len(shares) > 1 or sold_elsewhere_thb > Decimal("0") else ""
        h.action_rationale = (
            f"สัดส่วน ({h.current_weight_pct}%) {over} — แนะนำทยอยปรับลดสัดส่วนลง {trim_pct}% เพื่อสมดุลพอร์ต{shared}"
        )
        if h.current_price_native > Decimal("0"):
            amount_thb = trim_pct / Decimal("100") * total_nav_thb
            h.lot_sizing = calculate_market_lot_sizing(
                market=markets[idx],
                native_currency=h.native_currency,
                target_amount_native=amount_thb / fx_rate if h.native_currency == "USD" else amount_thb,
                current_price_native=h.current_price_native,
                fx_rate=fx_rate,
            )


def _keep_buys_within_buckets(
    holdings: List[HoldingAdvisoryItem],
    orders: List[BuyOrder],
    *,
    trimmed: Set[str],
    room_thb: Dict[str, Decimal],
    actual_pct: Dict[str, Decimal],
    target_pct: Dict[str, Decimal],
    fx_rate: Optional[Decimal],
) -> List[BuyOrder]:
    """Drop purchases in a bucket being trimmed, and keep others from filling a bucket so far that it must be."""
    kept, reduced, left_out = limit_buys_to_buckets(
        orders,
        bucket_of={o.key: str(holdings[o.key].bucket_id) for o in orders if holdings[o.key].bucket_id},
        room_thb={bucket: Decimal("0") if bucket in trimmed else room for bucket, room in room_thb.items()},
        fx_rate=fx_rate,
    )
    for idx in reduced:
        holdings[idx].action_rationale += (
            f" (ลดยอดซื้อไม่ให้ถัง '{holdings[idx].bucket_name}' เกินเป้ามากกว่า {BUCKET_DRIFT_TO_TRIM_PCT}%)"
        )
    for idx in left_out:
        h = holdings[idx]
        bucket = str(h.bucket_id)
        state = f"ถัง '{h.bucket_name}' มีอยู่ {actual_pct.get(bucket, Decimal('0'))}% เทียบเป้า {target_pct[bucket]}%"
        h.action_code = AdvisoryActionCode.HOLD_WITHIN_BAND
        h.is_immediate_execution = False
        h.lot_sizing = None
        h.action_rationale = (
            f"มีสัญญาณซื้อ แต่{state} และกำลังแนะนำให้ลด — ถือไว้ก่อน รอลดถังแล้วค่อยพิจารณาซื้อ"
            if bucket in trimmed
            else f"มีสัญญาณซื้อ แต่{state} จึงไม่มีที่ให้ซื้อเพิ่ม — ถือไว้ก่อน"
        )
    return kept


def _apply_funding(holdings: List[HoldingAdvisoryItem], plan: FundedPlan) -> List[DataAnomalyWarning]:
    """Put the affordable sizes on the holdings and tell what the cash could not cover."""
    warnings: List[DataAnomalyWarning] = []
    for buy in plan.buys:
        h = holdings[buy.order.key]
        unit = "ดอลลาร์" if h.native_currency == "USD" else "บาท"
        if buy.sizing is None:
            wanted = f"{buy.order.wanted.amount_native:,.2f} {unit}"
            h.action_code = AdvisoryActionCode.HOLD_WITHIN_BAND
            h.is_immediate_execution = False
            h.lot_sizing = None
            h.action_rationale = f"มีสัญญาณซื้อ แต่เงินสดไม่พอ — ถือไว้ก่อน รอเงินสดราว {wanted}"
            message = f"เงินสดไม่พอซื้อ {h.symbol} ตามแผน {wanted}"
        else:
            h.lot_sizing = buy.sizing
            if buy.converted_thb > Decimal("0") and not buy.order.is_immediate:
                h.action_rationale += f" (ต้องแลกเงินบาทราว {buy.converted_thb:,.2f} บาทเป็นดอลลาร์)"
            if buy.short_native <= Decimal("0"):
                continue
            h.action_rationale += f" (ลดยอดซื้อตามเงินสดที่มี ยังขาดอีก {buy.short_native:,.2f} {unit} จากยอดที่ต้องการ)"
            message = f"ลดยอดซื้อ {h.symbol} เหลือ {buy.sizing.amount_native:,.2f} {unit} ตามเงินสดที่มี ยังขาดอีก {buy.short_native:,.2f} {unit}"
        warnings.append(DataAnomalyWarning(
            guardrail_code="CASH_OVERDRAFT_AND_FX_POOL_GUARD",
            ticker=h.symbol,
            message=message,
            severity="info",
            remedy_hint="Add cash, or wait until the money from sales arrives.",
        ))
    return warnings
