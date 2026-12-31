"""What to do with the stock, and why."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

from core.equity_analytics.no_value import OTHER_VALUE_NAMES, why_no_value
from core.equity_analytics.valuation_bands import IMPLIED_GROWTH_UPPER_BOUND_PCT, OVERVALUED_UPSIDE_PCT
from schemas.micro_quant_schemas import QuantSignals, ReverseDCFResult, TacticalSetup
from tools.market.scorecard.conviction import Convictions
from tools.market.scorecard.valuation_pillar import Valuation

MIN_ACTIONABLE_RR = 1.50
# Below the "overvalued" band (shared with the DCF verdicts) no buy stance is issued: the
# tactical buy zone is a chart level, not a margin of safety.
MIN_BUY_UPSIDE_PCT = OVERVALUED_UPSIDE_PCT
PRICE_STAGE_LABELS = {
    "STAGE_1_BASE": "Stage 1 (สะสมฐาน)",
    "STAGE_3_DISTRIBUTION": "Stage 3 (ระยะแจกจ่าย)",
    "STAGE_4_MARKDOWN": "Stage 4 (ขาลง)",
    "UNKNOWN": "ยังระบุไม่ได้",
}


@dataclass(frozen=True)
class Stance:
    action: str
    mode: Literal["active", "conditional", "wait", "reduce"]
    reason: str


def decide_stance(
    signals: QuantSignals, dcf: Optional[ReverseDCFResult], tactical: Optional[TacticalSetup], valuation: Valuation,
    convictions: Convictions, readiness: float, coverage_pct: float,
) -> Stance:
    """The first rule that fits decides."""
    business, investment = convictions.business, convictions.investment
    has_actionable_valuation = valuation.score is not None
    freshness_status = "fresh"
    if signals.atomic_market_snapshot:
        freshness_status = getattr(signals.atomic_market_snapshot, "data_freshness_status", "fresh")

    if coverage_pct < 60.0 or not tactical or tactical.status != "available" or business is None:
        return Stance("INSUFFICIENT_DATA", "wait", "Coverage ต่ำกว่าเกณฑ์ 60% หรือข้อมูล Tactical ไม่พร้อมใช้งาน หรือไม่มีข้อมูลพื้นฐานและ Expectations เลย")
    if freshness_status == "stale_multiple_sessions":
        return Stance("HOLD_WAIT", "wait", f"ข้อมูลตลาดล้าสมัยเกิน 1 trading session ({freshness_status}) — ระงับคำสั่งซื้อทุกประเภท")
    if business < 5.0:
        return Stance("REDUCE", "reduce", f"Business Conviction ({business:.1f}/10) ต่ำกว่าเกณฑ์ 5.0 — ปรับลดน้ำหนักการลงทุน")
    if not has_actionable_valuation:
        # Valuation is non-actionable -> forbid active buy stances (ACCUMULATE_NOW / BREAKOUT_BUY)
        if business >= 6.5 and tactical.price_stage == "STAGE_2_MARKUP":
            return Stance("ACCUMULATE_ON_DIP", "conditional", f"Valuation ไม่เป็น Actionable ({why_no_value(dcf)}) แต่ Business Conviction แข็งแกร่งและอยู่ใน Stage 2 — กำหนดเป็นแผนตั้งรับเมื่อย่อตัว (Conditional Plan) ไม่ใช่คำสั่งซื้อทันที")
        return Stance("HOLD_WAIT", "wait", f"Valuation ไม่เป็น Actionable ({why_no_value(dcf)}) — {_why_it_waits(tactical, convictions, False)}")

    upside, value_name = _upside_of_the_model(dcf, valuation.dcf_is_actionable)
    if upside is not None and upside < MIN_BUY_UPSIDE_PCT:
        # Applies to every buy stance (buy now, breakout, dip plan) whatever the conviction
        # (conviction < 5.0 already went to REDUCE): a deeply overvalued name waits.
        reason = (
            f"Business Conviction {business:.1f}/10 แต่ {value_name} 12M upside ({upside:+.1f}%) "
            f"ต่ำกว่าเกณฑ์ {MIN_BUY_UPSIDE_PCT:+.0f}% (overvalued) — รอราคาหรือ valuation ดีขึ้นก่อนวางแผนซื้อ"
        )
        if valuation.price_above_dcf_range:
            reason += (
                f" (ราคาสูงเกินกว่าที่ DCF อธิบายได้ แม้สมมติโตปีละ {IMPLIED_GROWTH_UPPER_BOUND_PCT:.0f}% "
                "— ส่วนที่เกินคือความคาดหวังที่โมเดลไม่ได้รวม)"
            )
        return Stance("HOLD_WAIT", "wait", reason)
    if (
        investment is not None
        and investment >= 7.5
        and readiness >= 7.0
        and tactical.is_in_buy_zone is True
        and tactical.current_rr_ratio is not None
        and tactical.current_rr_ratio >= MIN_ACTIONABLE_RR
        and freshness_status == "fresh"
    ):
        return Stance("ACCUMULATE_NOW", "active", f"คุณภาพพื้นฐานและจังหวะราคาพร้อมสมบูรณ์ใน Buy Zone (R:R {tactical.current_rr_ratio:.2f}:1)")
    if (
        investment is not None
        and investment >= 6.5
        and tactical.price_stage == "STAGE_2_MARKUP"
        and bool(getattr(tactical, "breakout_entry_eligible", False))
        and tactical.breakout_current_rr is not None
        and tactical.breakout_current_rr >= MIN_ACTIONABLE_RR
        and freshness_status == "fresh"
        and (getattr(tactical, "breakout_volume_ratio", None) is None or getattr(tactical, "breakout_volume_ratio", 0) >= 1.50)
    ):
        return Stance("BREAKOUT_BUY", "active", f"Stage 2 Breakout เหนือแนวต้าน (${tactical.key_resistance_level}) พร้อม Breakout R:R {tactical.breakout_current_rr:.2f}:1")
    if business >= 6.5 and tactical.price_stage == "STAGE_2_MARKUP":
        return Stance("ACCUMULATE_ON_DIP", "conditional", _why_on_a_dip(tactical))
    return Stance("HOLD_WAIT", "wait", _why_it_waits(tactical, convictions, True))


def _upside_of_the_model(dcf: Optional[ReverseDCFResult], dcf_is_actionable: bool) -> Tuple[Optional[float], str]:
    upside = (
        dcf.upside_12m_pct
        if (dcf and dcf.is_eligible and dcf.status == "available" and dcf_is_actionable)
        else None
    )
    if upside is None and dcf and dcf.status == "not_applicable":
        # Banks, insurers and property companies are valued in another way, and it says "too expensive" just as well.
        return dcf.alternative_upside_12m_pct, OTHER_VALUE_NAMES.get(dcf.alternative_valuation_model or "", "มูลค่าทางเลือก")
    return upside, "Reverse DCF"


def _why_on_a_dip(tactical: TacticalSetup) -> str:
    current_p = tactical.current_price
    if current_p and tactical.tactical_target_price and current_p >= tactical.tactical_target_price:
        return f"ราคา (${current_p}) ชนหรือเกินแนวต้าน (${tactical.tactical_target_price}); ควรรอย่อตัวลงมาใน Buy Zone (${tactical.buy_zone_min}-${tactical.buy_zone_max})"
    if tactical.current_rr_ratio is None:
        return f"อยู่ใน Stage 2 แต่ราคา (${current_p}) อยู่นอก Buy Zone — แผนตั้งรับเมื่อย่อตัวเข้ากรอบ Buy Zone"
    return f"อยู่ใน Stage 2 แต่ราคา (${current_p}) ให้ R:R ({tactical.current_rr_ratio:.2f}:1) ต่ำกว่าเกณฑ์ {MIN_ACTIONABLE_RR:.2f}:1 — แผนตั้งรับเมื่อย่อตัว"


def _why_it_waits(tactical: TacticalSetup, convictions: Convictions, has_actionable_valuation: bool) -> str:
    """Why a name with conviction >= 5.0 waits: moderate conviction, or a strong business whose
    price trend is not Stage 2 (and, in the buy zone, what kept it from a buy-now)."""
    if convictions.business < 6.5:
        return f"Business Conviction {convictions.business:.1f}/10 ปานกลาง (ต่ำกว่า 6.5) — ถือหรือรอความชัดเจน"
    stage = PRICE_STAGE_LABELS.get(tactical.price_stage, tactical.price_stage)
    reason = (
        f"Business Conviction {convictions.business:.1f}/10 แข็งแรง แต่แนวโน้มราคาอยู่ใน {stage} ไม่ใช่ Stage 2 "
        "— ถือหรือรอให้แนวโน้มกลับเป็นขาขึ้นก่อนวางแผนซื้อ"
    )
    if tactical.is_in_buy_zone and has_actionable_valuation:
        ic = f"{convictions.investment:.1f}" if convictions.investment is not None else "N/A"
        rr = f"{tactical.current_rr_ratio:.2f}" if tactical.current_rr_ratio is not None else "N/A"
        reason += (
            f" (ราคาอยู่ใน Buy Zone แต่ Investment Conviction {ic} / R:R {rr}:1 "
            f"ยังไม่ถึงเกณฑ์ซื้อทันที 7.5 / {MIN_ACTIONABLE_RR:.2f}:1)"
        )
    return reason
