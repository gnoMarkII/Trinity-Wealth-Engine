"""Formatting and value-reading helpers shared by the roundtable context modules."""
from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import re
from typing import Any, Dict, List, Optional


def _safe_str_dec(val: Any, places: str = "0.01") -> Optional[str]:
    if val is None or isinstance(val, bool):
        return None
    try:
        d = Decimal(str(val).strip())
        if d.is_nan() or d.is_infinite():
            return None
        return str(d.quantize(Decimal(places), rounding=ROUND_HALF_UP))
    except Exception:
        return None


def _first_non_none(*values: Any) -> Any:
    for v in values:
        if v is not None:
            if isinstance(v, str) and not v.strip():
                continue
            return v
    return None


def _pick_subdict(qs: Dict[str, Any], detail: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Return populated dict checking quant_signals first, then top-level detail."""
    v1 = qs.get(key) if isinstance(qs, dict) else None
    if isinstance(v1, dict) and v1:
        return v1
    v2 = detail.get(key) if isinstance(detail, dict) else None
    if isinstance(v2, dict) and v2:
        return v2
    return {}


def _pick_list(qs: Dict[str, Any], detail: Dict[str, Any], key: str) -> List[Any]:
    v1 = qs.get(key) if isinstance(qs, dict) else None
    if isinstance(v1, list) and v1:
        return v1
    v2 = detail.get(key) if isinstance(detail, dict) else None
    if isinstance(v2, list) and v2:
        return v2
    return []


def _fmt_num(val: Any, suffix: str = "", places: str = "0.01") -> str:
    s = _safe_str_dec(val, places=places)
    return f"{s}{suffix}" if s is not None else "N/A"


def _fmt_hhi(val: Any) -> str:
    """Format HHI on the canonical 0-10,000 scale, scaling 0.0-1.0 fractional ratios."""
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        d = Decimal(str(val).strip())
        if d.is_nan() or d.is_infinite():
            return "N/A"
        if Decimal("0") < d <= Decimal("1"):
            d = d * Decimal("10000")
        return str(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    except Exception:
        return "N/A"


def _fmt_compact_money(val: Any, prefix: str = "", suffix: str = "") -> str:
    """Format large monetary or share counts concisely using Python Decimal (T/B/M/K)."""
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        raw = str(val).replace(",", "").strip()
        if not raw:
            return "N/A"
        d = Decimal(raw)
        if d.is_nan() or d.is_infinite():
            return "N/A"
    except Exception:
        return "N/A"

    neg = d < Decimal("0")
    abs_d = abs(d)
    unit = ""
    scaled = abs_d
    if abs_d >= Decimal("1000000000000"):
        scaled = (abs_d / Decimal("1000000000000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        unit = "T"
    elif abs_d >= Decimal("1000000000"):
        scaled = (abs_d / Decimal("1000000000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        unit = "B"
    elif abs_d >= Decimal("1000000"):
        scaled = (abs_d / Decimal("1000000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        unit = "M"
    elif abs_d >= Decimal("1000"):
        scaled = (abs_d / Decimal("1000")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        unit = "K"
    else:
        scaled = abs_d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    sign = "-" if neg else ""
    return f"{sign}{prefix}{scaled}{unit}{suffix}"


def _parse_iso_date(raw: Any) -> Optional[date]:
    txt = str(raw or "").strip()[:10]
    if len(txt) < 10:
        return None
    try:
        return date.fromisoformat(txt)
    except ValueError:
        return None


def _format_watchlist_entry_line(wl: Dict[str, Any], *, notes_clip: int = 240) -> str:
    tp = wl.get("target_price")
    t_ccy = str(wl.get("target_currency") or "").strip()
    if tp is not None:
        tp_s = _fmt_num(tp)
        tp_part = f"เป้าซื้อ={tp_s}" + (f" {t_ccy}" if t_ccy else "")
    else:
        tp_part = "ยังไม่ตั้ง Target Price"
    parts = [tp_part]
    if wl.get("target_price_basis"):
        parts.append(f"Basis={wl['target_price_basis']}")
    bucket = wl.get("applied_bucket_name") or wl.get("suggested_bucket_id")
    if bucket:
        parts.append(f"Bucket={bucket}")
    notes = _clip(wl.get("notes"), notes_clip) if wl.get("notes") else ""
    if notes:
        parts.append(f"Notes={notes}")
    return " | ".join(parts)


def _clip(text: Any, max_len: int) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max(0, max_len - 1)].rstrip() + "…"
