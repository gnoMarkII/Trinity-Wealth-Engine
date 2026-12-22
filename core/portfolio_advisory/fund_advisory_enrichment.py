"""Deterministic held-fund risk & overlap enrichment for Portfolio Advisory.

Architecture Layer: core/portfolio_advisory/ (Pure Domain — zero framework/adapter/I/O imports).
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.portfolio_advisory.models import DataAnomalyWarning

FUND_HIGH_DRAWDOWN_THRESHOLD_PCT = Decimal("-25.0")
FUND_HIGH_CORRELATION_THRESHOLD = Decimal("0.85")
FUND_HIGH_OVERLAP_THRESHOLD_PCT = Decimal("15.0")


def _to_opt_dec(val: Any) -> Optional[Decimal]:
    if val is None:
        return None
    try:
        return val if isinstance(val, Decimal) else Decimal(str(val))
    except (InvalidOperation, ValueError, TypeError):
        return None


def evaluate_held_fund_advisory_flags(
    fund_items: Sequence[Dict[str, Any]],
    pair_correlations: Sequence[Dict[str, Any]],
    pair_overlap_totals: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[DataAnomalyWarning]]:
    """Build advisory held-fund summary rows and deterministic warning flags."""
    summary: List[Dict[str, Any]] = []
    warnings: List[DataAnomalyWarning] = []

    for item in fund_items:
        sym = str(item.get("symbol") or "").strip()
        if not sym:
            continue
        row: Dict[str, Any] = {
            "symbol": sym,
            "name_th": item.get("name_th"),
            "resolved_proxy_symbol": item.get("resolved_proxy_symbol"),
            "currency": str(item.get("currency") or "THB"),
            "weight_pct": float(item["weight_pct"]) if item.get("weight_pct") is not None else None,
            "return_1y_pct": float(item["return_1y_pct"]) if item.get("return_1y_pct") is not None else None,
            "cagr_3y_pct": float(item["cagr_3y_pct"]) if item.get("cagr_3y_pct") is not None else None,
            "annualized_vol_pct": (
                float(item["annualized_vol_pct"]) if item.get("annualized_vol_pct") is not None else None
            ),
            "max_drawdown_pct": (
                float(item["max_drawdown_pct"]) if item.get("max_drawdown_pct") is not None else None
            ),
            "sharpe_proxy": float(item["sharpe_proxy"]) if item.get("sharpe_proxy") is not None else None,
            "dividend_policy": str(item.get("dividend_policy") or "UNKNOWN"),
            "return_basis": str(item.get("return_basis") or "NAV_PRICE_ONLY"),
            "dividend_data_quality": str(item.get("dividend_data_quality") or "UNAVAILABLE"),
            "data_quality": str(item.get("data_quality") or "INSUFFICIENT"),
            "is_stale": bool(item.get("is_stale", False)),
        }
        summary.append(row)

        mdd = _to_opt_dec(item.get("max_drawdown_pct"))
        if mdd is not None and mdd <= FUND_HIGH_DRAWDOWN_THRESHOLD_PCT:
            warnings.append(
                DataAnomalyWarning(
                    guardrail_code="FUND_HIGH_DRAWDOWN",
                    ticker=sym,
                    message=(
                        f"กองทุน {sym} มี Max Drawdown ช่วง 3 ปีอยู่ที่ {mdd:.2f}% "
                        f"(ต่ำกว่าเกณฑ์ {FUND_HIGH_DRAWDOWN_THRESHOLD_PCT:.1f}%)"
                    ),
                    severity="warning",
                    remedy_hint="พิจารณาทบทวนสัดส่วนความเสี่ยงและระดับ Drawdown Tolerance ในหน้า Fund Analysis",
                )
            )

    for corr in pair_correlations:
        sym_a = str(corr.get("symbol_a") or "").strip()
        sym_b = str(corr.get("symbol_b") or "").strip()
        val = _to_opt_dec(corr.get("correlation"))
        if not sym_a or not sym_b or val is None:
            continue
        if val >= FUND_HIGH_CORRELATION_THRESHOLD:
            warnings.append(
                DataAnomalyWarning(
                    guardrail_code="FUND_HIGH_CORRELATION",
                    ticker=f"{sym_a} / {sym_b}",
                    message=(
                        f"กองทุน {sym_a} และ {sym_b} มีค่าสหสัมพันธ์รายสัปดาห์สูง ({val:.2f} "
                        f">= {FUND_HIGH_CORRELATION_THRESHOLD:.2f})"
                    ),
                    severity="warning",
                    remedy_hint="กองทุนคู่นี้เคลื่อนไหวคล้ายกันมาก อาจพิจารณารวมหรือกระจายไปยังสินทรัพย์อื่น",
                )
            )

    for ov in pair_overlap_totals:
        sym_a = str(ov.get("symbol_a") or "").strip()
        sym_b = str(ov.get("symbol_b") or "").strip()
        total_pct = _to_opt_dec(ov.get("overlap_total_pct"))
        if not sym_a or not sym_b or total_pct is None:
            continue
        if total_pct >= FUND_HIGH_OVERLAP_THRESHOLD_PCT:
            warnings.append(
                DataAnomalyWarning(
                    guardrail_code="FUND_HIGH_OVERLAP",
                    ticker=f"{sym_a} / {sym_b}",
                    message=(
                        f"กองทุน {sym_a} และ {sym_b} มีสัดส่วน Top Holdings ซ้ำซ้อนรวม "
                        f"{total_pct:.2f}% (>= {FUND_HIGH_OVERLAP_THRESHOLD_PCT:.1f}%)"
                    ),
                    severity="warning",
                    remedy_hint="ตรวจสอบไส้ในกองทุนเพื่อลดการถือหุ้นกลุ่มเดิมซ้ำซ้อนโดยไม่ตั้งใจ",
                )
            )

    return summary, warnings
