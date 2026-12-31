"""The value of a bank or another lender in words: how wide it is, and what it rests on. For every report alike."""
from __future__ import annotations

from typing import Any, List, Mapping, Optional

VALUES_DISAGREE = "กำไรปีล่าสุดกับกำไรเฉลี่ย 3 ปีให้มูลค่าคนละฝั่งของราคา จึงยังบอกไม่ได้ว่าถูกหรือแพง"


def bank_value_lines(basis: Optional[Mapping[str, Any]], money: str = "") -> List[str]:
    """Nothing for other companies, and for a lender whose cost of equity could not be worked out."""
    if not basis or basis["cost_of_equity_pct"] is None:
        return []
    lines = []
    if basis["value_low"] is not None and basis["value_high"] is not None:
        lines.append(f"ช่วงมูลค่าเมื่อต้นทุนเงินทุนต่างไป ±1 จุด: {money}{basis['value_low']:,.2f} – {money}{basis['value_high']:,.2f}")
    if basis["value_on_average_roe"] is not None:
        lines.append(
            f"มูลค่าถ้าใช้กำไรเฉลี่ย 3 ปี (ROE ตามงบ {basis['average_roe_pct']:.1f}%): {money}{basis['value_on_average_roe']:,.2f}"
        )
    if basis["values_disagree"]:
        lines.append(VALUES_DISAGREE)
    of_the_country = basis["country_risk_premium_pct"]
    lines.append(
        f"ต้นทุนเงินทุน {basis['cost_of_equity_pct']:.1f}% = พันธบัตรรัฐบาล 10 ปี {basis['risk_free_rate_pct']:.2f}% "
        f"+ beta {basis['beta']:.2f} × {basis['equity_risk_premium_pct']:.2f}%"
        + (f" + ความเสี่ยงประเทศ ({basis['country']}) {of_the_country:.2f}%" if of_the_country else "")
    )
    reported, used = basis["reported_roe_pct"], basis["used_roe_pct"]
    if reported is not None and used is not None:
        lines.append(
            f"ROE ของผู้ถือหุ้นสามัญตามงบ {reported:.1f}% ใช้คำนวณ {used:.1f}% หลังตัดเงินเฟ้อส่วนที่สูงกว่าสหรัฐฯ"
            if f"{used:.1f}" != f"{reported:.1f}" else f"ROE ที่ใช้คำนวณ {used:.1f}%"
        )
    if basis["book_value_per_share"] is not None:
        lines.append(f"ทุนต่อหุ้น {money}{basis['book_value_per_share']:,.2f}")
    return lines
