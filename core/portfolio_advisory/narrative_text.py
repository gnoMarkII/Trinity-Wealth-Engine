"""Wording of the plan that code writes itself, so that amounts, units and names are always right.

Architecture Layer: core/portfolio_advisory/ (Pure Domain)
"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Iterable, List, Optional

from core.portfolio.security_identity import bare_symbol, classify_asset_type
from core.portfolio_advisory.models import AdvisoryActionCode, HoldingAdvisoryItem

NUMBER = r"\d[\d,]*(?:\.\d+)?"
_SALES = (AdvisoryActionCode.URGENT_REDUCE, AdvisoryActionCode.TRIM_OVERWEIGHT)
_TREND_TH = {
    "STAGE_1_BASE": "กำลังสร้างฐาน",
    "STAGE_2_MARKUP": "ขาขึ้น",
    "STAGE_3_DISTRIBUTION": "เริ่มอ่อนแรง",
    "STAGE_4_MARKDOWN": "ขาลง",
}
_INTERNAL_NAMES_TH = {"FOREIGN_UNHEDGED": "กองทุนที่ไม่ป้องกันค่าเงิน", "UNCLEAR": "ไม่แน่ชัด"}
_INTERNAL_NAME = r"(?<![A-Za-z0-9_])(?:FOREIGN_UNHEDGED|UNCLEAR)(?![A-Za-z0-9_])"


def order_size_text(h: HoldingAdvisoryItem) -> str:
    """The size of the order in the holding's own unit and money, or nothing when there is no order."""
    lot = h.lot_sizing
    if lot is None or lot.amount_native <= 0:
        return ""
    asset_class = classify_asset_type(h.symbol, asset_type_raw=h.asset_type, name=h.asset_name)
    if asset_class == "GOLD" and h.asset_type.strip().upper() == "GOLD":
        # Physical gold is recorded and priced by the troy ounce; gold ETFs are counted in units below
        units = f"{lot.fractional_shares:,} ออนซ์" if lot.fractional_shares else ""
        if units and h.current_units:
            units += f", {lot.fractional_shares / h.current_units * 100:.1f}% ของทองที่ถือ"
    elif asset_class not in ("EQUITY", "REIT") and lot.market == "GLOBAL":
        units = f"{lot.fractional_shares:,} หน่วย" if lot.fractional_shares else ""
    elif lot.market == "TH":
        parts = [f"{n:,} {name}" for n, name in ((lot.board_lot_shares, "หุ้น"), (lot.odd_lot_shares, "หุ้นเศษ")) if n]
        units = " + ".join(parts)
    else:
        units = f"{lot.fractional_shares if lot.fractional_shares is not None else lot.whole_shares:,} หุ้น"
    money = f"${lot.amount_native:,.2f}" if lot.native_currency == "USD" else f"{lot.amount_native:,.2f} บาท"
    return f"{'ขาย' if h.action_code in _SALES else 'ซื้อ'}ราว {money}" + (f" ({units})" if units else "")


def strength_text(h: HoldingAdvisoryItem) -> str:
    """What the data says in favour of a holding, together with its price trend."""
    trend = _TREND_TH.get(h.price_stage or "")
    trend_text = f"แนวโน้มราคา: {trend}" if trend else "ยังไม่มีข้อมูลแนวโน้มราคา"
    if h.core_conviction_score is None:
        return f"แผนให้ถือต่อเพื่อปล่อยให้กำไรเติบโต ({trend_text})"
    return f"คะแนน Conviction {h.core_conviction_score}/10 ({trend_text})"


def names_holding(text: str, symbol: str) -> bool:
    """True when the text names the holding, with or without its market suffix."""
    return any(
        re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", text)
        for name in {symbol.strip().upper(), bare_symbol(symbol)}
    )


def is_near(value: Decimal, targets: Iterable[Decimal]) -> bool:
    """True when the value is one of the targets, give or take the rounding of written text."""
    return any(abs(value - t) <= max(abs(t) * Decimal("0.01"), Decimal("0.01")) for t in targets)


def numbers_in(text: str) -> List[Decimal]:
    return [Decimal(n.replace(",", "")) for n in re.findall(NUMBER, text)]


def with_order_sizes(lines: Iterable[str], holdings: Iterable[HoldingAdvisoryItem], add_missing: bool) -> List[str]:
    """Add the plan's own size to lines that leave it out, and, if asked, the orders that no line names."""
    result = list(lines)
    for h in holdings:
        size = order_size_text(h)
        if not size:
            continue
        at: Optional[int] = next((i for i, line in enumerate(result) if names_holding(line, h.symbol)), None)
        if at is None:
            if add_missing:
                result.append(f"[{h.action_code.value}] {h.symbol} — {h.action_rationale} — ยอดตามแผน: {size}")
            continue
        amounts = (h.lot_sizing.amount_native, h.lot_sizing.amount_thb)
        if not any(is_near(n, amounts) for line in result if names_holding(line, h.symbol) for n in numbers_in(line)):
            result[at] = f"{result[at].rstrip(' .')} — ยอดตามแผน: {h.symbol} {size}"
    return result


def without_internal_names(text: str) -> str:
    """Replace names of data fields that readers do not know."""
    text = re.sub(rf"\s*\({_INTERNAL_NAME}\)", "", text)
    return re.sub(_INTERNAL_NAME, lambda m: _INTERNAL_NAMES_TH[m.group()], text)
