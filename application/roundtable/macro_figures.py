"""Figures of the economy looked up by name: the saved snapshot first, then its indicators, and the live central bank rates."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any, Dict, Optional, Sequence, Set, Tuple

from core.financial_parsers import extract_valuation_decimal


def _parse_dec_value(raw: Any) -> Optional[Decimal]:
    """Parse finite Decimal from numeric or formatted string values without raising."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    if isinstance(raw, (int, float)):
        try:
            d = Decimal(str(raw))
            return d if d.is_finite() else None
        except (InvalidOperation, ValueError):
            return None
    txt = str(raw).strip()
    if not txt:
        return None
    parsed = extract_valuation_decimal(txt)
    if parsed is not None and parsed.is_finite():
        return parsed
    cleaned = txt.replace(",", "")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        d = Decimal(m.group(0))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


class MacroFigures:
    """The figures of one snapshot of the economy and of the live sources, looked up by name."""

    def __init__(self, dash_d: Dict[str, Any], live_cb: Dict[str, Any]) -> None:
        self.snap_date = str(dash_d.get("evaluated_at") or "").strip()[:10]

        # Collect valid dict entries from observable_registry (strictly ignore mock string noise)
        raw_reg = dash_d.get("observable_registry")
        self._valid: Dict[str, Dict[str, Any]] = {}
        self._all: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw_reg, dict):
            for k, v in raw_reg.items():
                if not isinstance(v, dict):
                    continue
                oid = str(v.get("observable_id") or k or "").strip().lower()
                if not oid:
                    continue
                self._all[oid] = v
                if v.get("is_valid") is not False:
                    self._valid[oid] = v

        # Index dashboard_indicators cleanly while recording indices consumed into country blocks
        self._indicators = dash_d.get("dashboard_indicators") if isinstance(dash_d.get("dashboard_indicators"), list) else []
        self.used_indicators: Set[int] = set()

        # Map live BIS central bank rates by ISO country code
        self.bis_rates: Dict[str, Dict[str, Any]] = {}
        for row in (live_cb.get("rates") or []):
            if isinstance(row, dict) and row.get("country"):
                cc = str(row["country"]).strip().upper()
                self.bis_rates[cc] = row
        self.bis_as_of = str(live_cb.get("as_of_date") or "").strip()

    def registry(
        self,
        *,
        exact_ids: Sequence[str] = (),
        substrings: Sequence[str] = (),
        exclude_substrings: Sequence[str] = (),
        exclude_units: Sequence[str] = (),
        allow_invalid: bool = False,
    ) -> Tuple[Optional[Decimal], Optional[Dict[str, Any]]]:
        pool = self._all if allow_invalid else self._valid
        for eid in exact_ids:
            e_low = eid.lower()
            if e_low in pool:
                item = pool[e_low]
                unit_l = str(item.get("unit") or "").strip().lower()
                if exclude_units and unit_l in exclude_units:
                    continue
                val = _parse_dec_value(item.get("value"))
                if val is not None:
                    return val, item
        for oid, item in pool.items():
            unit_l = str(item.get("unit") or "").strip().lower()
            if exclude_units and unit_l in exclude_units:
                continue
            if exclude_substrings and any(ex in oid for ex in exclude_substrings):
                continue
            if substrings and any(sub in oid for sub in substrings):
                val = _parse_dec_value(item.get("value"))
                if val is not None:
                    return val, item
        return None, None

    def indicator(
        self,
        *,
        exact_ids: Sequence[str] = (),
        substrings: Sequence[str] = (),
        exclude_substrings: Sequence[str] = (),
        mark_consumed: bool = True,
    ) -> Optional[Decimal]:
        for idx, item in enumerate(self._indicators):
            if not isinstance(item, dict):
                continue
            iid = str(item.get("indicator_id") or item.get("series_key") or item.get("observable_id") or "").strip().lower()
            lbl = str(item.get("label") or item.get("name") or "").strip().lower()
            hay = f"{iid} {lbl}"
            if exclude_substrings and any(ex in hay for ex in exclude_substrings):
                continue
            matched = (iid in {e.lower() for e in exact_ids}) or (
                bool(substrings) and any(sub in iid for sub in substrings)
            )
            if matched:
                if mark_consumed:
                    self.used_indicators.add(idx)
                if item.get("is_valid") is False:
                    continue  # same rule as the registry: a stale reading is not a current value
                val = _parse_dec_value(item.get("value") if item.get("value") is not None else item.get("display_value"))
                if val is not None:
                    return val
        return None

    def mark_used(self, substrings: Sequence[str]) -> None:
        for idx, item in enumerate(self._indicators):
            if not isinstance(item, dict):
                continue
            iid = str(item.get("indicator_id") or item.get("series_key") or item.get("observable_id") or "").strip().lower()
            if any(sub in iid for sub in substrings):
                self.used_indicators.add(idx)

    def pick(
        self,
        *,
        exact_ids: Sequence[str] = (),
        substrings: Sequence[str] = (),
        exclude_substrings: Sequence[str] = (),
        exclude_units: Sequence[str] = (),
    ) -> Optional[Decimal]:
        val, _ = self.registry(
            exact_ids=exact_ids,
            substrings=substrings,
            exclude_substrings=exclude_substrings,
            exclude_units=exclude_units,
        )
        indic_val = self.indicator(
            exact_ids=exact_ids,
            substrings=substrings,
            exclude_substrings=exclude_substrings,
            mark_consumed=True,
        )
        return val if val is not None else indic_val
