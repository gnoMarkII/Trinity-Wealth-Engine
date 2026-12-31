"""Why a stock has no value from the reverse DCF, in words for the reader."""
from __future__ import annotations

from typing import Any, Optional

OTHER_VALUE_NAMES = {"justified_pbv": "มูลค่าจากทุนต่อหุ้น (Justified P/BV)", "ddm_yield_spread": "มูลค่าจากเงินปันผล (DDM)"}
_REASONS = {
    "missing_or_non_positive_ebit_margin": "ไม่มีกำไรจากการดำเนินงานให้ใช้ประเมินมูลค่า",
    "th_dcf_disabled": "ระบบยังไม่ประเมินมูลค่าหุ้นไทยจากกระแสเงินสด",
}


def why_no_value(reverse: Optional[Any]) -> str:
    """The reason of a reverse DCF that gave no usable value."""
    if reverse and reverse.actionability_reason:
        return reverse.actionability_reason
    if reverse and reverse.alternative_withheld_reason:
        return reverse.alternative_withheld_reason
    if reverse and reverse.status == "not_applicable":
        return "กลุ่มธุรกิจนี้ไม่ประเมินจากกระแสเงินสด และข้อมูลไม่พอสำหรับวิธีที่ใช้แทน"
    return _REASONS.get((reverse and reverse.exclusion_reason) or "", "ข้อมูลไม่พอสำหรับประเมินมูลค่า")


def value_card_note(reverse: Optional[Any], dcf: Optional[Any]) -> Optional[str]:
    """What the value card says in place of a target, and which other value it shows. None when there is a target."""
    if reverse and reverse.target_price_12m is not None:
        return None
    if reverse and reverse.status == "not_applicable" and reverse.alternative_intrinsic_value is not None:
        name = OTHER_VALUE_NAMES.get(reverse.alternative_valuation_model or "", "มูลค่าทางเลือก")
        return f"กลุ่มธุรกิจนี้ไม่ประเมินจากกระแสเงินสด ใช้{name} แทน"
    base = dcf.scenarios.get("base") if dcf else None
    if base and base.target_price is not None:
        return f"{why_no_value(reverse)} ดูมูลค่าจาก DCF Scenarios ด้านล่างแทน"
    return why_no_value(reverse)
