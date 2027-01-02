"""Facts about a stock that must not be missed, in Thai and written by the system.

The AI that writes the analysis is given them and the page shows them, so no rule has to tell the AI to mention each one.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Mapping, Optional

from core.equity_analytics.cyclical_text import cyclical_text

LARGE_SALES = Decimal(10_000_000)  # outside plans made in advance, in 90 days
_STANCES = {
    "HOLD_WAIT": "ถือหรือรอ", "REDUCE": "ลดน้ำหนัก", "INSUFFICIENT_DATA": "ข้อมูลไม่พอให้คำแนะนำ",
    "ACCUMULATE_NOW": "ทยอยสะสมได้", "ACCUMULATE_ON_DIP": "รอสะสมเมื่อราคาย่อตัว",
    "BREAKOUT_BUY": "ซื้อเมื่อราคาทะลุแนวต้าน",
}


def _part(figures: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = figures.get(name)
    return value if isinstance(value, Mapping) else {}


def _number(value: Any) -> Optional[Decimal]:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    number = Decimal(str(value))
    return number if number.is_finite() else None


def _money(value: Any, figures: Mapping[str, Any]) -> Optional[str]:
    number = _number(value)
    return None if number is None else f"{number:,.2f} {'บาท' if figures.get('market') == 'TH' else 'ดอลลาร์'}"


def things_to_know(figures: Mapping[str, Any]) -> list[str]:
    """What a reader of the analysis has to know, whether or not the AI says it."""
    found = []
    valuation, plan = _part(figures, "reverse_dcf_result"), _part(figures, "tactical_setup")
    without_gain = _number(_part(figures, "operating_margin_without_one_off_gain").get("value_pct"))
    if without_gain is not None:
        found.append(f"งบล่าสุดมีกำไรครั้งเดียวรวมอยู่ ถ้าไม่นับ อัตรากำไรจากการดำเนินงานคือ {without_gain:,.1f}% และระบบหักออกก่อนคิดมูลค่าแล้ว")
    usual, kept_up = _number(valuation.get("normalized_mid_cycle_ebit_margin_pct")), _money(valuation.get("intrinsic_value_at_peak_margin"), figures)
    if usual is not None and kept_up:
        found.append(
            f"อัตรากำไรตอนนี้สูงกว่าค่ากลางของบริษัทมาก ระบบจึงใช้ค่ากลาง {usual:,.1f}% คิดมูลค่า "
            f"ถ้าอัตรากำไรอยู่เท่าตอนนี้ตลอดไป มูลค่าจะเป็น {kept_up} ซึ่งไม่ได้ใช้ตัดสิน"
        )
    stop, price = (_money(plan.get(name), figures) for name in ("invalidation_stop_loss", "current_price"))
    if plan.get("pullback_entry_status") == "below_stop" and stop and price:
        found.append(f"ราคา {price} หลุดแนวรับสำคัญ {stop} ไปแล้ว")
    insiders = _part(figures, "insider_conviction")
    sold = _number(insiders.get("unflagged_s_value_usd"))
    if sold is not None and sold >= LARGE_SALES:
        found.append(
            f"คนในบริษัทขายหุ้นนอกแผนที่ตั้งไว้ล่วงหน้า {insiders.get('unflagged_s_count_90d')} รายการ "
            f"รวม {sold / 1_000_000:,.2f} ล้านดอลลาร์ใน 90 วัน"
        )
    basis = _part(valuation, "bank_value_basis")
    on_average = _money(basis.get("value_on_average_roe"), figures)
    if basis.get("values_disagree") and on_average:
        found.append(f"ถ้าใช้กำไรเฉลี่ย 3 ปี มูลค่าคือ {on_average} ซึ่งอยู่คนละฝั่งของราคา จึงยังสรุปไม่ได้ว่าถูกหรือแพง")
    if "non_actionable_dcf:valuation" in (figures.get("data_quality_flags") or ()):
        found.append("มูลค่าจาก DCF ของหุ้นนี้ใช้ได้เพียงประกอบ ไม่ควรใช้ตัดสินใจ")
    if valuation.get("alternative_withheld_reason"):
        found.append(f"ระบบไม่ให้มูลค่าหุ้นนี้ เพราะ{valuation['alternative_withheld_reason']}")
    return found


def told_to_the_writer(figures: Mapping[str, Any]) -> list[str]:
    """The same and what the page shows elsewhere. The AI gets wrong what it has to look for among hundreds of figures."""
    valuation, plan = _part(figures, "reverse_dcf_result"), _part(figures, "tactical_setup")
    found = []
    stance = _STANCES.get(str(_part(figures, "deterministic_scorecard").get("action_stance")))
    if stance:
        found.append(f"คำแนะนำของระบบคือ “{stance}”")
    price = _number(plan.get("current_price") or valuation.get("current_stock_price") or figures.get("raw_analysis_price"))
    today, target, upside = (valuation.get(name) for name in ("intrinsic_value_today", "target_price_12m", "upside_12m_pct"))
    if price is not None and _number(today) is not None and _number(target) is not None and _number(upside) is not None:
        found.append(
            f"ราคาตอนนี้ {_money(price, figures)} มูลค่าวันนี้ {_money(today, figures)} "
            f"ราคาเป้าหมาย 12 เดือน {_money(target, figures)} (Upside {_number(upside):+,.1f}%)"
        )
    elif price is not None:
        found.append(f"ราคาตอนนี้ {_money(price, figures)}")
    for name, words in (("net_cash", "เงินสดสุทธิ (เงินสดมากกว่าหนี้)"), ("net_debt", "หนี้สุทธิ (หนี้มากกว่าเงินสด)")):
        size = _number(valuation.get(name))
        if size:
            found.append(f"บริษัทมี{words} {size / 1_000_000_000:,.2f} พันล้าน")
    entry = _number(valuation.get("mos_entry_price_today"))
    if price is not None and entry is not None:
        apart = abs(price / entry - 1) * 100 if entry > 0 else Decimal(0)
        side = f"ต่ำกว่าจุดนี้ {apart:,.1f}%" if price < entry else f"สูงกว่าจุดนี้ {apart:,.1f}%" if price > entry else "เท่ากับจุดนี้"
        found.append(f"จุดซื้อที่ปลอดภัยคือ {_money(entry, figures)} (ต่ำกว่ามูลค่าวันนี้ 15%) ราคาตอนนี้{side}")
    low, high = (_money(plan.get(name), figures) for name in ("buy_zone_min", "buy_zone_max"))
    where = {
        "in_buy_zone": "อยู่ใน", "between_zone_and_target": "ยังไม่ลงมาถึง", "at_or_above_target": "ยังไม่ลงมาถึง", "below_stop": "ต่ำกว่า",
    }.get(str(plan.get("pullback_entry_status")))
    if where and low and high:
        found.append(f"ราคา{where}โซนเข้าซื้อเชิงเทคนิค {low} ถึง {high}")
    value = _money(valuation.get("alternative_intrinsic_value"), figures)
    if value:
        basis = _part(valuation, "bank_value_basis")
        least, most = (_money(basis.get(name), figures) for name in ("value_low", "value_high"))
        between = f" (ช่วง {least} ถึง {most})" if least and most else ""
        target = _money(valuation.get("alternative_target_price_12m"), figures)
        upside = _number(valuation.get("alternative_upside_12m_pct"))
        found.append(
            f"มูลค่าวันนี้คือ {value}{between}" + (f" และราคาเป้าหมาย 12 เดือนคือ {target}" if target else "")
            + (f" (Upside {upside:+,.1f}%)" if upside is not None else "")
            + " คิดจากทุนต่อหุ้น กำไรต่อทุน และต้นทุนเงินทุน ไม่ได้ใช้ DCF และไม่มีส่วนเผื่อความปลอดภัยให้"
        )
    insiders = _part(figures, "insider_conviction")
    if insiders.get("data_status") in ("available", "partial"):
        bought, sold, planned = (
            insiders.get(f"{name}_count_90d") or 0 for name in ("open_market_p", "open_market_s", "rule_10b5_1_s")
        )
        of_them = f"เป็นการขายตามแผนที่ตั้งไว้ล่วงหน้า {planned} รายการ" if planned else "ไม่มีรายการใดระบุว่าขายตามแผนที่ตั้งไว้ล่วงหน้า"
        found.append(
            f"ใน 90 วัน คนในบริษัทซื้อ {bought} รายการ ขาย {sold} รายการ" + (f" ({of_them})" if sold else "")
            + (" แต่ข้อมูลยังไม่ครบ" if insiders["data_status"] == "partial" else "")
        )
    elif insiders:
        found.append("ระบบไม่มีข้อมูลการซื้อขายของคนในบริษัท จึงบอกไม่ได้ว่ามีหรือไม่มี")
    cyclical = _part(figures, "cyclical_business")
    if cyclical:
        found.append(cyclical_text(cyclical))
    return found + things_to_know(figures)
