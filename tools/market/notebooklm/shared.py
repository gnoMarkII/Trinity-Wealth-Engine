"""Reading and writing helpers that several parts of the stock files use."""
from __future__ import annotations

import math
from typing import Any, Optional

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from schemas.analysis_fields import Fields


def _present(val: Any, default: Any = "N/A") -> Any:
    """Return val unless None or empty string (preserving numeric 0, 0.0, and False)."""
    if val is None or val == "":
        return default
    return val


def _pick(mapping: Any, *keys: str, default: Any = None) -> Any:
    """Return first key value that is neither None nor empty string."""
    if not isinstance(mapping, dict):
        return default
    for k in keys:
        v = mapping.get(k)
        if v is not None and v != "":
            return v
    return default


def _fmt_num(
    val: Any,
    fmt: str = ",.2f",
    prefix: str = "",
    suffix: str = "",
    default: str = "N/A",
) -> str:
    """Format numeric value safely without raising TypeError on None or unsupported types."""
    if val is None or val == "N/A" or val == "":
        return default
    try:
        fval = float(val)
        formatted = f"{fval:{fmt}}"
        return f"{prefix}{formatted}{suffix}"
    except (ValueError, TypeError):
        return f"{prefix}{val}{suffix}"


def _currency_prefix(snapshot: EquityCorpusSnapshot) -> str:
    """Return display currency symbol based on snapshot market."""
    return "฿" if (snapshot.market or "US").strip().upper() == "TH" else "$"


def _margin_line(label: str, item: Fields) -> Optional[str]:
    if item.get("value_pct") is None:
        return None
    period = " ".join(part for part in (item.get("period_type"), item.get("period_end")) if part)
    return f"- **{label}:** `{item['value_pct']}%`" + (f" ({period})" if period else "")


def _gaap_margin_line(quant: Fields) -> Optional[str]:
    """The filed margin covers four quarters or one financial year; the label says which."""
    item = quant.section("gaap_operating_margin")
    return _margin_line("Annual GAAP Operating Margin" if item.get("period_type") == "annual" else "TTM GAAP Operating Margin", item)


def _debt_and_tax(rev_dcf: Fields, dcf_res: Fields) -> str:
    """The cost of debt before tax and the tax rate that the valuation used; "" when neither is kept."""
    used = rev_dcf.get("fixed_parameters", {})
    cost = used.get("cost_of_debt_pct")
    parts = [
        f"{name}: `{value}%`"
        for name, value in (
            ("Pre-Tax Cost of Debt", dcf_res.get("cost_of_debt_pct") if cost is None else cost),
            ("Tax Rate", used.get("tax_rate_pct")),
        )
        if value is not None
    ]
    return " | ".join(parts)


def _is_finite_num(val: Any) -> bool:
    """Return True when val is convertible to a finite float (rejecting None and NaN)."""
    if val is None or isinstance(val, bool) or val == "" or val == "N/A":
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False
