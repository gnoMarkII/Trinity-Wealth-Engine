"""What to do with one holding. The rules stand in the order of their weight: the first that fits decides."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Optional

from core.portfolio.security_identity import is_coop
from core.portfolio_advisory.advice.holding import Holding, Place, Signals
from core.portfolio_advisory.advice.overall_risk import OverallRisk
from core.portfolio_advisory.circuit_breaker import DrawdownPostureTier, PortfolioDrawdownPosture
from core.portfolio_advisory.guardrails import safe_decimal
from core.portfolio_advisory.models import AdvisoryActionCode

BUCKET_DRIFT_TO_TRIM_PCT = Decimal("5")  # a bucket further over its target than this gets sales
_WINNER_CAP_PCT = Decimal("20.0")
_FALLING = "STAGE_4_MARKDOWN"
_BUYS = (AdvisoryActionCode.ACCUMULATE_NOW, AdvisoryActionCode.BREAKOUT_BUY, AdvisoryActionCode.ACCUMULATE_ON_DIP)


@dataclass(frozen=True)
class Decision:
    action: AdvisoryActionCode
    reason: str
    is_immediate: bool = False
    change_thb: Decimal = Decimal("0")  # above 0 to buy, below 0 to sell
    is_bucket_trim: bool = False  # sized later, when all sales of the bucket are known
    held_back: Optional[str] = None


def decide(h: Holding, s: Signals, place: Place, risk: OverallRisk, stale_limit_days: Optional[int]) -> Decision:
    if h.is_locked:
        return Decision(
            AdvisoryActionCode.HOLD_LOCKED_VEHICLE,
            "หุ้นสหกรณ์ — ถือไว้ ถอนได้ตามระเบียบสหกรณ์"
            if is_coop(h.asset_type)
            else "สินทรัพย์ลดหย่อนภาษี/เงินสำรองเกษียณ — ห้ามสั่งขายเพื่อปรับพอร์ต",
        )
    if stale_limit_days is not None:
        return _wait_for_a_price(h, s, stale_limit_days)
    if _is_failing(s):
        return _reduce(h, s)
    if h.is_direct_stock and h.weight_pct > h.cap.pct:
        return _above_the_cap(h, s, risk.total_nav_thb)
    if h.is_fund_or_gold and (
        (place.bucket_drift_pct > BUCKET_DRIFT_TO_TRIM_PCT and place.weight_drift_pct > Decimal("3.5") and h.weight_pct > Decimal("10.0"))
        or h.weight_pct > Decimal("30.0")
    ):
        return _too_much_in_the_bucket(h, place, risk.total_nav_thb)
    if s.stance in ("ACCUMULATE_NOW", "BREAKOUT_BUY", "ACCUMULATE_ON_DIP") and s.price_stage != _FALLING:
        # Too much money outside every bucket: the holding may only look below its target
        if risk.too_much_unassigned and place.weight_drift_pct < Decimal("0"):
            return Decision(
                AdvisoryActionCode.HOLD_WITHIN_BAND,
                f"มีสัญญาณซื้อ แต่สินทรัพย์ที่ยังไม่จัดเข้าถังมีอยู่ {risk.unassigned_nav_pct:.1f}% ของพอร์ต "
                "สัดส่วนเทียบเป้าจึงยังเชื่อไม่ได้ — ถือไว้ก่อน จัดเข้าถังให้ครบแล้วค่อยพิจารณาซื้อ",
            )
        return _buy(h, s, place, risk.total_nav_thb)
    return Decision(AdvisoryActionCode.HOLD_WITHIN_BAND, _why_hold(h, s, place))


def _wait_for_a_price(h: Holding, s: Signals, limit_days: int) -> Decision:
    """Too old a price: no order in either direction, but say so if it already broke a stop level."""
    age = f"เป็นของวันที่ {h.price_day} เก่าเกิน {limit_days} วัน" if h.price_day else "ไม่ทราบวันที่"
    reason = f"ราคาล่าสุดในพอร์ต{age} — ระงับคำแนะนำซื้อขายจนกว่าจะได้ราคาใหม่ (ถ้ารีเฟรชแล้ววันที่ยังเดิม แปลว่าแหล่งข้อมูลยังไม่มีราคาใหม่)"
    if s.breached or s.is_below_stop:
        reason += f" (ราคาเดิม {h.price} หลุดจุดตัดขาดทุนแล้ว ควรรีเฟรชโดยเร็ว)"
    return Decision(AdvisoryActionCode.WAIT_PRICE_REFRESH, reason)


def _is_failing(s: Signals) -> bool:
    """Anti-Falling-Knife & Urgent Reduce (D5)."""
    if s.breached or s.is_below_stop or s.stance in ("REDUCE", "AVOID", "SELL"):
        return True
    return s.price_stage == _FALLING and any(
        conviction is not None and conviction < Decimal("5.0") for conviction in (s.core_conviction, s.business_conviction)
    )


def _reduce(h: Holding, s: Signals) -> Decision:
    if s.breached:
        reason = f"ตรวจพบสัญญาณ Thesis Falsifier ({', '.join(s.breached[:2])}) — ตัดวงจรความเสียหาย (Stop Loss / Falsifier Breached)"
    elif s.is_below_stop:
        reason = f"ราคาปัจจุบัน ({h.price}) หลุดระดับ Stop Loss ({s.stop_loss}) — ตัดวงจรความเสียหาย (Stop Loss Breached)"
    else:
        reason = "หุ้นอยู่ใน Stage 4 ขาลงรุนแรงและปัจจัยพื้นฐานอ่อนแอ — แนะนำลดสัดส่วนเพื่อตัดวงจรความเสียหาย (Stop Loss / Stage 4 Breakdown)"
    return Decision(AdvisoryActionCode.URGENT_REDUCE, reason, is_immediate=True, change_thb=-(h.value_thb * Decimal("0.5")))


def _above_the_cap(h: Holding, s: Signals, total_nav_thb: Decimal) -> Decision:
    """The default cap stretches to 20% for winners; the investor's own limit never does."""
    is_winner = (
        not h.cap.is_investors_own
        and s.business_conviction is not None and s.business_conviction >= Decimal("8.0")
        and h.profit_pct is not None and h.profit_pct > Decimal("0")
    )
    if is_winner and h.weight_pct <= _WINNER_CAP_PCT:
        return Decision(
            AdvisoryActionCode.LET_WINNER_RUN,
            f"หุ้นผู้ชนะคุณภาพสูง (Conviction {s.business_conviction}/10) — ปรับเพดานสัดส่วนเป็น 20% เพื่อให้กำไรเติบโตเต็มที่",
        )
    cap = _WINNER_CAP_PCT if is_winner else h.cap.pct
    return Decision(
        AdvisoryActionCode.TRIM_OVERWEIGHT,
        f"สัดส่วนหุ้นรายตัว ({h.weight_pct}%) เกินเพดานความเสี่ยงสูงสุด ({cap}%) — ทยอยขายทำกำไรลดความกระจุกตัว",
        is_immediate=True,
        change_thb=-(((h.weight_pct - cap) / Decimal("100")) * total_nav_thb),
    )


def _too_much_in_the_bucket(h: Holding, place: Place, total_nav_thb: Decimal) -> Decision:
    """Funds and gold follow the drift of their bucket, not the cap of a single stock."""
    if place.bucket_drift_pct > Decimal("0"):
        return Decision(AdvisoryActionCode.TRIM_OVERWEIGHT, "", is_immediate=True, is_bucket_trim=True)
    trim_pct = max(Decimal("2.0"), safe_decimal(h.weight_pct - Decimal("25.0"), quantum="0.1"))
    return Decision(
        AdvisoryActionCode.TRIM_OVERWEIGHT,
        f"สัดส่วน ({h.weight_pct}%) สูงเกิน 30% ของพอร์ต — แนะนำทยอยปรับลดสัดส่วนลง {trim_pct}% เพื่อสมดุลพอร์ต",
        is_immediate=True,
        change_thb=-((trim_pct / Decimal("100")) * total_nav_thb),
    )


def _buy(h: Holding, s: Signals, place: Place, total_nav_thb: Decimal) -> Decision:
    """Buy today inside the zone; a signal to buy above the zone becomes a plan to buy the dip."""
    is_above_zone = s.buy_zone_max is not None and h.price > s.buy_zone_max
    if s.stance == "ACCUMULATE_ON_DIP" or is_above_zone:
        return Decision(
            AdvisoryActionCode.ACCUMULATE_ON_DIP,
            f"ปัจจัยพื้นฐานดีแต่ราคาปัจจุบันสูงกว่าโซนซื้อ — ตั้ง Limit Order หรือรอรับในกรอบ ({s.buy_zone_min} – {s.buy_zone_max})",
            change_thb=(_add_pct(place, "1.5", "3.5", "2.0") / Decimal("100")) * total_nav_thb,
        )
    return Decision(
        AdvisoryActionCode.BREAKOUT_BUY if s.stance == "BREAKOUT_BUY" else AdvisoryActionCode.ACCUMULATE_NOW,
        f"สัญญาณ Conviction สูง ({s.core_conviction}/10) และราคาอยู่ในโซนสะสม — แนะนำเคาะซื้อวันนี้ (Immediate Execution)",
        is_immediate=True,
        change_thb=(_add_pct(place, "2.0", "4.0", "2.5") / Decimal("100")) * total_nav_thb,
    )


def _add_pct(place: Place, least: str, most: str, at_target: str) -> Decimal:
    if place.weight_drift_pct < Decimal("0"):
        return min(max(abs(place.weight_drift_pct), Decimal(least)), Decimal(most))
    return Decimal(at_target)


def _why_hold(h: Holding, s: Signals, place: Place) -> str:
    if s.price_stage == _FALLING:
        if s.stop_loss and s.stop_loss > Decimal("0"):
            return (
                f"แนวโน้มราคายังอยู่ใน Stage 4 ขาลง (กฎ Anti-Falling-Knife: งดซื้อถัวเฉลี่ย) "
                f"แต่ราคาปัจจุบัน ({h.price}) ยังยืนเหนือจุด Stop Loss ({s.stop_loss}) — ถือรอดูความชัดเจนและระวังหากหลุด {s.stop_loss}"
            )
        return (
            "แนวโน้มราคายังอยู่ใน Stage 4 ขาลง (กฎ Anti-Falling-Knife: งดซื้อถัวเฉลี่ย) "
            "— ถือรอดูสัญญาณสร้างฐานก่อนพิจารณาเพิ่มสัดส่วน"
        )
    if h.is_fund_or_gold:
        if place.bucket_drift_pct < Decimal("-5.0"):
            return (
                f"สินทรัพย์หลักในถัง '{place.bucket_name}' (สัดส่วน {h.weight_pct}%, ถังรวม {place.bucket_actual_pct}% "
                f"ต่ำกว่าเป้าถัง {place.bucket_target_pct}% อยู่ {place.bucket_drift_pct}%) — ถือครองเป็นแกนหลักของถัง"
            )
        return (
            f"สินทรัพย์กองทุน/มหภาคในถัง '{place.bucket_name}' (สัดส่วน {h.weight_pct}%, "
            f"ถังรวม {place.bucket_actual_pct}% เทียบเป้า {place.bucket_target_pct}%) — ถือครองตามกรอบกลยุทธ์"
        )
    if h.analysis is None:
        if h.profit_pct is not None and h.profit_pct <= Decimal("-15.0"):
            return (
                f"ขาดทุนสะสม {h.profit_pct:+.1f}% (สัดส่วน {h.weight_pct}% ในถัง '{place.bucket_name}') "
                f"— ยังไม่มีผลวิเคราะห์หุ้นรายตัว แนะนำรัน Equity Analysis เพื่อประเมินพื้นฐานและจุด Stop Loss"
            )
        if place.weight_drift_pct < Decimal("-2.5"):
            return (
                f"สัดส่วนปัจจุบัน ({h.weight_pct}%) ต่ำกว่าเป้าเฉลี่ยในถัง '{place.bucket_name}' ({place.target_weight_pct}%) "
                f"อยู่ {place.weight_drift_pct}% — แนะนำรัน Equity Analysis เพื่อประเมินจุดเข้าสะสมเพิ่ม"
            )
        if h.profit_pct is not None:
            return (
                f"สัดส่วน {h.weight_pct}% ในถัง '{place.bucket_name}' (เป้าหมาย {place.target_weight_pct}%, "
                f"กำไร/ขาดทุนสะสม {h.profit_pct:+.1f}%) — ถือครองตามกรอบสมดุล"
            )
    return f"สัดส่วน ({h.weight_pct}%) อยู่ในกรอบสมดุลของถัง {place.bucket_name} (เป้าหมาย {place.target_weight_pct}%)"


def hold_back_in_drawdown(decision: Decision, s: Signals, place: Place, drawdown: PortfolioDrawdownPosture) -> Decision:
    """Drop a purchase that the circuit breaker forbids, or whose conviction is below the raised hurdle (R16 / W03)."""
    tier = drawdown.posture_tier
    if not drawdown.is_peak_available or tier == DrawdownPostureTier.NORMAL or decision.action not in _BUYS:
        return decision
    base_hurdle = Decimal("6.5") if decision.action == AdvisoryActionCode.ACCUMULATE_ON_DIP else Decimal("7.5")
    hurdle = base_hurdle + drawdown.hurdle_adjustment
    is_below_hurdle = s.core_conviction is None or s.core_conviction < hurdle
    is_core_bucket = "core" in str(place.bucket_id or "").strip().lower() or "core" in place.bucket_name.lower()
    below_hurdle = f"Core Conviction ({s.core_conviction}) ต่ำกว่าเกณฑ์ขั้นต่ำที่ปรับเพิ่ม ({hurdle}/10)"

    reason: Optional[str] = None
    if tier == DrawdownPostureTier.TIER_3_DEFENSIVE:
        reason = (
            f"Drawdown Circuit Breaker (TIER_3_DEFENSIVE, DD {drawdown.drawdown_pct}%): "
            "ระงับคำสั่งซื้อใหม่ทั้งหมดเพื่อรักษาเงินต้น"
        )
    elif tier == DrawdownPostureTier.TIER_2_THROTTLE and not is_core_bucket:
        reason = (
            f"Drawdown Circuit Breaker (TIER_2_THROTTLE, DD {drawdown.drawdown_pct}%): "
            f"จำกัดคำสั่งซื้อเฉพาะสินทรัพย์ถัง Core เท่านั้น (ถัง '{place.bucket_name}' ถูกชะลอ)"
        )
    elif tier == DrawdownPostureTier.TIER_2_THROTTLE and is_below_hurdle:
        reason = f"Drawdown Circuit Breaker (TIER_2_THROTTLE, +1.0 hurdle): {below_hurdle}"
    elif tier == DrawdownPostureTier.TIER_1_CAUTION and is_below_hurdle:
        reason = f"Drawdown Circuit Breaker (TIER_1_CAUTION, +0.5 hurdle): {below_hurdle}"
    if reason is None:
        return decision
    return Decision(AdvisoryActionCode.HOLD_WITHIN_BAND, reason, held_back=reason)


def with_change(decision: Decision, change_thb: Decimal, note: str) -> Decision:
    return replace(decision, change_thb=change_thb, reason=decision.reason + note)
