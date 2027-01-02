"""One wording about a stock whose profit comes and goes, for every AI that reads about it."""
from __future__ import annotations

from typing import Any, Mapping

ABOVE_USUAL = "above_usual"
_NOW = {
    ABOVE_USUAL: "กำไรตอนนี้สูงกว่าปกติ P/E ตอนนี้จึงอาจดูถูกเกินจริง",
    "near_usual": "กำไรตอนนี้ใกล้ระดับปกติ",
    "below_usual": "กำไรตอนนี้ต่ำกว่าปกติ P/E ตอนนี้จึงอาจดูแพงเกินจริง และไม่รู้ว่ากำไรจะฟื้นเมื่อไร",
    "loss": "ตอนนี้ขาดทุน จึงใช้ P/E ไม่ได้ และไม่รู้ว่ากำไรจะฟื้นเมื่อไร",
}


def cyclical_text(facts: Mapping[str, Any]) -> str:
    """`facts` are those of MarginCycleService.for_the_text. Never says that a high or a low has been reached."""
    parts = [f"หุ้นวัฏจักร อัตรากำไรเคยลดแรงมาแล้ว {facts['times_margin_fell_hard']} ครั้ง"]
    if facts.get("profit_now") in _NOW:
        parts.append(_NOW[facts["profit_now"]])
    usual = sorted({facts[name] for name in ("pe_if_profit_were_average", "pe_if_margin_were_usual") if facts.get(name) is not None})
    if usual:
        parts.append(f"ถ้ากำไรอยู่ในระดับปกติ P/E จะเป็น {'–'.join(map(str, usual))} เท่า")
    if facts.get("price_to_book_now") is not None and facts.get("price_to_book_usual") is not None:
        parts.append(f"P/B {facts['price_to_book_now']} เท่า เทียบกับค่ากลางของหุ้นเอง {facts['price_to_book_usual']} เท่า")
    return " | ".join(parts)
