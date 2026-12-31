"""What the economy means for the stock."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

from core.portfolio_advisory.sector_mapping import normalize_to_canonical_sector
from schemas.micro_quant_schemas import QuantSignals


@dataclass(frozen=True)
class MacroLink:
    regime: Optional[str] = None
    status: Literal["tailwind", "neutral", "headwind", "unavailable"] = "unavailable"
    note: Optional[str] = None
    max_readiness: Optional[float] = None  # fragile accounts in a bad economy: not the time to hurry


def _sector_in_list(sec_name: str, sec_list: list[str]) -> bool:
    if not sec_name:
        return False
    can = (normalize_to_canonical_sector(sec_name) or "").lower()
    return any(
        item == sec_name or (can and item == can) or item in sec_name or (can and item in can)
        for item in sec_list
    )


def macro_link(signals: QuantSignals, macro_context: Optional[Dict[str, Any]]) -> MacroLink:
    if not macro_context:
        return MacroLink()
    max_readiness = None
    regime = macro_context.get("overall_regime") or macro_context.get("regime_name")
    leading = [str(s).lower() for s in macro_context.get("leading_sectors", [])]
    lagging = [str(s).lower() for s in macro_context.get("lagging_sectors", [])]
    stock_sector = (signals.peer_sector or "").strip().lower()

    is_fragile = (
        (signals.solvency_score is not None and signals.solvency_score <= 40.0)
        or (signals.fcf_yield_pct is not None and signals.fcf_yield_pct < 0.0)
    )

    is_leading = _sector_in_list(stock_sector, leading)
    is_lagging = _sector_in_list(stock_sector, lagging)

    regime_str = str(regime or "").lower()
    if is_leading or (
        any(k in regime_str for k in ("goldilocks", "reflation", "expansion")) and not is_fragile
    ):
        macro_status = "tailwind"
        macro_note = f"หุ้นหรืออุตสาหกรรม ({stock_sector or 'N/A'}) สอดคล้องกับสภาวะมหภาคเชิงบวก ({regime or 'Tailwind'})"
    elif is_lagging or (
        any(k in regime_str for k in ("stagflation", "deflation", "slowdown")) and is_fragile
    ):
        macro_status = "headwind"
        macro_note = f"สภาวะมหภาคเป็นอุปสรรค ({regime or 'Headwind'}) ร่วมกับงบการเงินเปราะบาง"
        if is_fragile:
            max_readiness = 6.0
    else:
        macro_status = "neutral"
        macro_note = f"สภาวะมหภาคเป็นกลางต่อกลุ่มอุตสาหกรรม ({regime or 'Neutral'})"
    return MacroLink(regime, macro_status, macro_note, max_readiness)
