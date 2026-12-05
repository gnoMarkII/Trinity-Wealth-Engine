"""Pure deterministic read-time sanitizers for legacy persisted Macro reports.

Architecture Layer: core/macro/ (standard library + pure core helpers only).
Ensures stale false disclaimers persisted in older MacroStrategyDirection JSON files
never contradict verified BIS/Terminal V2 observables shown in Macro Cockpit or Guru Roundtable.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.financial_parsers import extract_valuation_decimal
from core.macro.constants import (
    CREDIT_SPREAD_DANGER_THRESHOLD_DEC,
    CREDIT_SPREAD_WIDENING_3M_BPS_DEC,
)

CREDIT_SPREAD_WARNING_CODE = "CREDIT_SPREAD_WARNING"

_MISSING_SPREAD_PAREN_RE = re.compile(
    r"\s*\(\s*ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบาย(?:ที่ยืนยันได้|ที่ตรวจสอบได้)[^)]*\)"
)
_ORPHAN_SPREAD_GAP_RE = re.compile(
    r"(ส่วนต่างอัตราดอกเบี้ยนโยบาย[^\n]*?ที่กว้างถึง)\s+([ก-๛])"
)
_ORPHAN_SPREAD_END_RE = re.compile(
    r"(ส่วนต่างอัตราดอกเบี้ยนโยบาย[^\n]*?ที่กว้างถึง)(?=\s*(?:[.,;)\"\n]|$))"
)
_ORPHAN_SPREAD_EMPTY_PAREN_RE = re.compile(
    r"(ส่วนต่างอัตราดอกเบี้ยนโยบาย[^\n]*?)\s*\(\s*\)"
)
_FALSE_MISSING_FED_BOT_WHY_RE = re.compile(
    r"ไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบาย\s*(?:\(Fed[\-\u2013]BoT\)|\(Fed[\-\u2013]BOT\))?\s*ที่ตรวจสอบได้ในระบบ",
    re.IGNORECASE,
)
_MD_CREDIT_WARNING_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:[-*+]\s+)?(?:⚠️\s*)?(?:\*\*Validation:\*\*\s*)?`?\[?CREDIT_SPREAD_WARNING\]?`?[ \t]*\n?"
)
_MD_CREDIT_WARNING_INLINE_RE = re.compile(
    r"(?:,\s*)?`?\[CREDIT_SPREAD_WARNING\]`?(?:\s*,)?"
)


def _to_finite_decimal(raw: Any) -> Optional[Decimal]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    try:
        cleaned = str(raw).replace(",", "").strip()
        if not cleaned:
            return None
        m = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
        if not m:
            return None
        d = Decimal(m.group(0))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def format_signed_bps_decimal(val: Decimal) -> str:
    """Format a Decimal basis-point spread cleanly (e.g. +287.5 bps, +21 bps)."""
    q = val.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    num_s = str(q.to_integral_value()) if q == q.to_integral_value() else str(q)
    sign = "+" if q > Decimal("0") else ""
    return f"{sign}{num_s} bps"


def resolve_verified_us_th_policy_spread_bps(raw_report: Optional[Dict[str, Any]]) -> Optional[Decimal]:
    """Extract verified US-TH (Fed minus BOT) policy spread in bps from a Macro report dict."""
    if not isinstance(raw_report, dict):
        return None
    reg = raw_report.get("observable_registry")
    if isinstance(reg, dict):
        for oid in ("obs_diff_us_th_policy_rate_bis", "obs_diff_us_th_policy_rate"):
            entry = reg.get(oid)
            if isinstance(entry, dict) and entry.get("is_valid") is not False:
                d = _to_finite_decimal(entry.get("value"))
                if d is not None:
                    return d
        us_e = reg.get("obs_us_policy_rate_bis")
        th_e = reg.get("obs_thai_policy_rate_bis") or reg.get("obs_thai_policy_rate_bot")
        if (
            isinstance(us_e, dict)
            and us_e.get("is_valid") is not False
            and isinstance(th_e, dict)
            and th_e.get("is_valid") is not False
        ):
            us_d = _to_finite_decimal(us_e.get("value"))
            th_d = _to_finite_decimal(th_e.get("value"))
            if us_d is not None and th_d is not None:
                return ((us_d - th_d) * Decimal("100")).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)

    th_stance = raw_report.get("thailand_market_stance")
    if isinstance(th_stance, dict) and th_stance.get("policy_spread_bps") is not None:
        return _to_finite_decimal(th_stance.get("policy_spread_bps"))
    return None


def sanitize_policy_spread_copy(
    rationale: str,
    why_not_high: str,
    verified_us_th_spread_bps: Optional[Decimal],
    *,
    strip_legacy_missing_disclaimer: bool = False,
) -> Tuple[str, str]:
    """Repair legacy USD/THB false missing-spread boilerplate when verified Fed-BOT spread exists.

    Never fabricates new rationale text or spread numbers:
    - When `verified_us_th_spread_bps` is provided, strips demonstrably false 'missing Fed-BOT spread'
      disclaimers and fills orphaned scrubbed slots with the verified Decimal spread value.
    - When `verified_us_th_spread_bps` is None and `strip_legacy_missing_disclaimer=True` (used for
      archived historical notes that do not carry their own BIS spread registry), strips the false
      parenthetical and smooths orphaned scrubbed grammar (`ที่กว้างถึง ` -> `ที่กว้าง `, empty `()`)
      without inventing a number for that historical date.
    """
    clean_rat = str(rationale or "")
    clean_wnh = str(why_not_high or "")
    has_spread = verified_us_th_spread_bps is not None and verified_us_th_spread_bps.is_finite()
    if not has_spread and not strip_legacy_missing_disclaimer:
        return clean_rat, clean_wnh

    had_disclaimer = bool(_MISSING_SPREAD_PAREN_RE.search(clean_rat))
    if had_disclaimer:
        clean_rat = _MISSING_SPREAD_PAREN_RE.sub("", clean_rat)

    if has_spread:
        assert verified_us_th_spread_bps is not None
        spread_str = format_signed_bps_decimal(verified_us_th_spread_bps)
        clean_rat = _ORPHAN_SPREAD_GAP_RE.sub(rf"\1 {spread_str} \2", clean_rat)
        clean_rat = _ORPHAN_SPREAD_END_RE.sub(rf"\1 {spread_str}", clean_rat)
        clean_rat = _ORPHAN_SPREAD_EMPTY_PAREN_RE.sub(rf"\1 ({spread_str})", clean_rat)
    elif had_disclaimer or strip_legacy_missing_disclaimer:
        clean_rat = _ORPHAN_SPREAD_GAP_RE.sub(
            lambda m: f"{m.group(1).removesuffix('ถึง')} {m.group(2)}",
            clean_rat,
        )
        clean_rat = _ORPHAN_SPREAD_END_RE.sub(
            lambda m: m.group(1).removesuffix("ถึง"),
            clean_rat,
        )
        clean_rat = _ORPHAN_SPREAD_EMPTY_PAREN_RE.sub(r"\1", clean_rat)

    clean_rat = re.sub(r"[ \t]{2,}", " ", clean_rat).strip()
    if clean_wnh and _FALSE_MISSING_FED_BOT_WHY_RE.search(clean_wnh):
        clean_wnh = ""

    return clean_rat, clean_wnh


def _has_hy_credit_spread_observable(registry: Any) -> bool:
    """Return True if the registry contains at least one valid HY credit spread/OAS observable."""
    if not isinstance(registry, dict) or not registry:
        return False
    for key, item in registry.items():
        if not isinstance(item, dict) or item.get("is_valid") is False:
            continue
        oid = str(item.get("observable_id") or key or "").lower()
        indicator = str(item.get("indicator") or item.get("canonical_name") or "").lower()
        unit = str(item.get("unit") or "").strip().lower()
        if oid == "obs_hy_spread" or "bamlh0a0hym2" in oid or "hy_oas" in oid:
            return True
        if unit in ("usd", "$", "ratio", "shares"):
            continue
        if any(tok in oid or tok in indicator for tok in ("etf", "(hyg)", "_hyg_", "hyg/", "/hyg", "ratio")):
            continue
        if "high yield" in indicator and ("spread" in indicator or "oas" in indicator):
            return True
    return False


def is_false_credit_spread_warning(registry: Any) -> bool:
    """Return True when the report's own valid HY Credit Spread (BAMLH0A0HYM2/OAS)
    is strictly within safe limits (<= 5.0% and 3M widening <= 100 bps), proving a
    legacy persisted CREDIT_SPREAD_WARNING was falsely triggered by the HYG ETF price bug.
    """
    if not isinstance(registry, dict) or not registry:
        return False

    exact_match: Optional[Dict[str, Any]] = None
    fallback_match: Optional[Dict[str, Any]] = None
    for key, item in registry.items():
        if not isinstance(item, dict) or item.get("is_valid") is False:
            continue
        oid = str(item.get("observable_id") or key or "").lower()
        indicator = str(item.get("indicator") or item.get("canonical_name") or "").lower()
        unit = str(item.get("unit") or "").strip().lower()
        if oid == "obs_hy_spread" or "bamlh0a0hym2" in oid or "hy_oas" in oid:
            exact_match = item
            break
        if unit in ("usd", "$", "ratio", "shares"):
            continue
        if any(tok in oid or tok in indicator for tok in ("etf", "(hyg)", "_hyg_", "hyg/", "/hyg", "ratio")):
            continue
        if "high yield" in indicator and ("spread" in indicator or "oas" in indicator):
            fallback_match = item

    hy_item = exact_match or fallback_match
    if not hy_item:
        return False

    meta = hy_item.get("metadata") if isinstance(hy_item.get("metadata"), dict) else {}
    val_dec = _to_finite_decimal(meta.get("hy_spread_pct")) if meta.get("hy_spread_pct") is not None else None
    if val_dec is None:
        val_dec = extract_valuation_decimal(hy_item.get("value"))
    if val_dec is None:
        val_dec = _to_finite_decimal(hy_item.get("value"))
    if val_dec is None:
        return False

    widening_dec = _to_finite_decimal(meta.get("widening_3m_bps")) if meta.get("widening_3m_bps") is not None else Decimal("0")
    if widening_dec is None:
        widening_dec = Decimal("0")

    return (
        val_dec <= CREDIT_SPREAD_DANGER_THRESHOLD_DEC
        and widening_dec <= CREDIT_SPREAD_WIDENING_3M_BPS_DEC
    )


def filter_macro_validation_warnings(
    raw_warnings: Sequence[Any],
    registry: Any,
    *,
    suppress_unsubstantiated_legacy: bool = False,
) -> List[str]:
    """Filter legacy false-positive CREDIT_SPREAD_WARNING entries while preserving genuine warnings.

    When `suppress_unsubstantiated_legacy=True` and the report's registry contains NO HY credit
    spread observable (pre-registry legacy July/Sept reports where only the HYG ETF price bug
    emitted bare `[CREDIT_SPREAD_WARNING]`), bare `[CREDIT_SPREAD_WARNING]` entries are suppressed
    while genuine warnings (e.g., `[SOURCE_REF_PENALTY]`, stale data notices) are preserved.
    """
    if not raw_warnings:
        return []
    suppress_credit = is_false_credit_spread_warning(registry)
    has_hy_obs = _has_hy_credit_spread_observable(registry)
    out: List[str] = []
    seen: Set[str] = set()
    for entry in raw_warnings:
        txt = str(entry or "").strip()
        if not txt or txt in seen:
            continue
        is_bare_credit = txt in (CREDIT_SPREAD_WARNING_CODE, f"[{CREDIT_SPREAD_WARNING_CODE}]")
        is_credit = (
            is_bare_credit
            or txt.startswith(f"[{CREDIT_SPREAD_WARNING_CODE}]")
            or f"[{CREDIT_SPREAD_WARNING_CODE}]" in txt
        )
        if suppress_credit and is_credit:
            continue
        if suppress_unsubstantiated_legacy and not has_hy_obs and is_bare_credit:
            continue
        seen.add(txt)
        out.append(txt)
    return out


def sanitize_macro_report_copy(
    report: Dict[str, Any],
    *,
    suppress_unsubstantiated_legacy_credit_warning: bool = False,
    strip_legacy_missing_spread_disclaimer: bool = False,
) -> Dict[str, Any]:
    """Return a shallow-sanitized copy of a MacroStrategyDirection dict for clean export/display.

    Removes false CREDIT_SPREAD_WARNING entries and repairs legacy USD vs THB false
    missing-policy-spread boilerplate without mutating persisted disk files.
    """
    if not isinstance(report, dict):
        return report
    out = dict(report)
    reg = out.get("observable_registry")
    if isinstance(out.get("validation_warnings"), list):
        out["validation_warnings"] = filter_macro_validation_warnings(
            out["validation_warnings"],
            reg,
            suppress_unsubstantiated_legacy=suppress_unsubstantiated_legacy_credit_warning,
        )

    verified_spread = resolve_verified_us_th_policy_spread_bps(out)
    if verified_spread is not None or strip_legacy_missing_spread_disclaimer:
        for alloc_key in ("asset_allocation", "allocations"):
            raw_alloc = out.get(alloc_key)
            if isinstance(raw_alloc, list):
                cleaned_alloc = []
                for item in raw_alloc:
                    if isinstance(item, dict):
                        ic = dict(item)
                        rat, wnh = sanitize_policy_spread_copy(
                            str(ic.get("rationale") or ""),
                            str(ic.get("why_not_high") or ""),
                            verified_spread,
                            strip_legacy_missing_disclaimer=strip_legacy_missing_spread_disclaimer,
                        )
                        ic["rationale"] = rat
                        if "why_not_high" in ic:
                            ic["why_not_high"] = wnh
                        cleaned_alloc.append(ic)
                    else:
                        cleaned_alloc.append(item)
                out[alloc_key] = cleaned_alloc
        th_stance = out.get("thailand_market_stance")
        if isinstance(th_stance, dict) and isinstance(th_stance.get("rationale"), str):
            th_copy = dict(th_stance)
            th_rat, _ = sanitize_policy_spread_copy(
                th_copy["rationale"],
                "",
                verified_spread,
                strip_legacy_missing_disclaimer=strip_legacy_missing_spread_disclaimer,
            )
            th_copy["rationale"] = th_rat
            out["thailand_market_stance"] = th_copy
    return out


def sanitize_macro_markdown_note(
    markdown_text: str,
    *,
    verified_us_th_spread_bps: Optional[Decimal] = None,
    suppress_credit_spread_warning: bool = False,
    strip_legacy_missing_spread_disclaimer: bool = True,
) -> str:
    """Sanitize archived Obsidian Macro Markdown notes on read without altering vault files.

    Removes false `[CREDIT_SPREAD_WARNING]` lines/tokens and repairs legacy broken USD/THB
    missing-spread boilerplate in prose while preserving all historical data and structure.
    """
    text = str(markdown_text or "")
    if not text:
        return text

    if suppress_credit_spread_warning and CREDIT_SPREAD_WARNING_CODE in text:
        text = _MD_CREDIT_WARNING_LINE_RE.sub("", text)
        text = _MD_CREDIT_WARNING_INLINE_RE.sub(
            lambda m: ", " if m.group(0).startswith(",") and m.group(0).endswith(",") else "",
            text,
        )

    if strip_legacy_missing_spread_disclaimer or verified_us_th_spread_bps is not None:
        cleaned_lines: List[str] = []
        for raw_line in text.splitlines():
            if (
                "ส่วนต่างอัตราดอกเบี้ยนโยบาย" in raw_line
                or "ยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบาย" in raw_line
            ):
                fixed, _ = sanitize_policy_spread_copy(
                    raw_line,
                    "",
                    verified_us_th_spread_bps,
                    strip_legacy_missing_disclaimer=strip_legacy_missing_spread_disclaimer,
                )
                # Preserve leading markdown blockquote/list indentation from raw_line
                leading = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
                cleaned_lines.append(f"{leading}{fixed}" if fixed else raw_line)
            else:
                cleaned_lines.append(raw_line)
        text = "\n".join(cleaned_lines)

    return text

