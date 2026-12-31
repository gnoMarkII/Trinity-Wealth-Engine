"""The state of the whole portfolio and of the market, before a single holding is judged."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Dict, List, Optional

from core.portfolio_advisory.advice.inputs import Buckets, extract
from core.portfolio_advisory.circuit_breaker import (
    DrawdownPostureTier,
    PortfolioDrawdownPosture,
    evaluate_drawdown_circuit_breaker,
)
from core.portfolio_advisory.guardrails import check_unassigned_holdings_drift, safe_decimal
from core.portfolio_advisory.models import DataAnomalyWarning
from core.portfolio_advisory.sector_mapping import is_sector_match, normalize_to_canonical_sector


@dataclass(frozen=True)
class OverallRisk:
    total_nav_thb: Decimal
    drawdown: PortfolioDrawdownPosture
    bucket_pct: Dict[str, Decimal]
    bucket_pct_unrounded: Dict[str, Decimal]
    bucket_drift_pct: Dict[str, Decimal]
    unassigned_nav_pct: Decimal
    too_much_unassigned: bool


@dataclass(frozen=True)
class SectorView:
    """Which sectors the view of the economy and the sector rotation favour."""

    has_macro: bool
    leading: List[str]
    lagging: List[str]
    quadrants: Dict[str, List[str]]

    def quadrant_of(self, sector: str) -> Optional[str]:
        return next((name for name, members in self.quadrants.items() if any(is_sector_match(sector, m) for m in members)), None)

    def alignment_of(self, sector: str, quadrant: Optional[str]) -> str:
        if not self.has_macro:
            return "unavailable"
        if quadrant == "Leading" or any(is_sector_match(sector, s) for s in self.leading):
            return "tailwind"
        if quadrant == "Lagging" or any(is_sector_match(sector, s) for s in self.lagging):
            return "headwind"
        return "neutral"


def _unrounded_above_zero(val: Any) -> Optional[Decimal]:
    if isinstance(val, bool) or not isinstance(val, (int, float, str, Decimal)):
        return None
    dec = safe_decimal(val, default=None, quantum=None)
    return dec if dec is not None and dec > Decimal("0") else None


def measure_drawdown(
    summary: Any,
    total_nav_thb: Decimal,
    *,
    peak_nav_thb: Optional[Decimal],
    current_nav_thb: Optional[Decimal],
    is_defended: bool,
    warnings: List[DataAnomalyWarning],
) -> PortfolioDrawdownPosture:
    """Drawdown Circuit Breaker Evaluation (R16 / W03)."""
    peak = _unrounded_above_zero(
        peak_nav_thb if peak_nav_thb is not None else extract(summary, "flow_adjusted_peak_nav_thb")
    )
    current = (
        _unrounded_above_zero(current_nav_thb)
        if current_nav_thb is not None
        else _unrounded_above_zero(extract(summary, "flow_adjusted_nav_thb")) or total_nav_thb
    )
    posture = evaluate_drawdown_circuit_breaker(current_nav_thb=current, peak_nav_thb=peak if is_defended else None)
    if posture.is_peak_available and posture.posture_tier != DrawdownPostureTier.NORMAL:
        warnings.append(DataAnomalyWarning(
            guardrail_code="DRAWDOWN_CIRCUIT_BREAKER_ACTIVE",
            ticker="PORTFOLIO",
            message=(
                f"Drawdown circuit breaker {posture.posture_tier.value} active "
                f"(DD={posture.drawdown_pct}%, hurdle +{posture.hurdle_adjustment})."
            ),
            severity="critical" if posture.posture_tier == DrawdownPostureTier.TIER_3_DEFENSIVE else "warning",
            remedy_hint="; ".join(posture.action_restrictions),
        ))
    return posture


def measure_risk(
    buckets: Buckets, total_nav_thb: Decimal, drawdown: PortfolioDrawdownPosture, warnings: List[DataAnomalyWarning],
) -> OverallRisk:
    unrounded: Dict[str, Decimal] = {}
    drift: Dict[str, Decimal] = {}
    if total_nav_thb > Decimal("0"):
        unrounded = {
            bucket: (value / total_nav_thb) * Decimal("100") for bucket, value in buckets.actual_thb.items()
            if bucket in buckets.target_pct or value > Decimal("0")
        }
    rounded = {bucket: safe_decimal(pct, quantum="0.1") for bucket, pct in unrounded.items()}
    if total_nav_thb > Decimal("0"):
        drift = {
            bucket: safe_decimal(rounded.get(bucket, Decimal("0.0")) - target, quantum="0.1")
            for bucket, target in buckets.target_pct.items()
        }

    too_much_unassigned, warn = check_unassigned_holdings_drift(buckets.unassigned_thb, total_nav_thb)
    if warn:
        warnings.append(warn)
    return OverallRisk(
        total_nav_thb=total_nav_thb,
        drawdown=drawdown,
        bucket_pct=rounded,
        bucket_pct_unrounded=unrounded,
        bucket_drift_pct=drift,
        unassigned_nav_pct=(
            buckets.unassigned_thb / total_nav_thb * Decimal("100") if total_nav_thb > Decimal("0") else Decimal("0")
        ),
        too_much_unassigned=too_much_unassigned,
    )


def quadrant_of_row(row: Any) -> Optional[str]:
    """The quadrant of one row of the sector rotation: its own, today's, or the last one of its history."""
    quadrant = extract(row, "quadrant") or extract(extract(row, "current"), "quadrant")
    if quadrant:
        return quadrant
    history = extract(row, "history")
    points = (history.get("weekly") or history.get("daily") or []) if isinstance(history, dict) else history
    return extract(points[-1], "quadrant") if isinstance(points, list) and points else quadrant


def read_sector_view(macro_direction: Optional[Any], sector_rotation_snapshot: Optional[Any]) -> SectorView:
    leading: List[str] = []
    lagging: List[str] = []
    if macro_direction:
        sector_analysis = getattr(macro_direction, "sector_analysis", None) or (
            macro_direction.get("sector_analysis") if isinstance(macro_direction, dict) else {}
        )
        if sector_analysis:
            leading = [str(s).strip() for s in sector_analysis.get("leading_sectors", [])]
            lagging = [str(s).strip() for s in sector_analysis.get("lagging_sectors", [])]

    quadrants: Dict[str, List[str]] = {"Leading": [], "Improving": [], "Weakening": [], "Lagging": []}
    rows = extract(sector_rotation_snapshot, "rows", []) or [] if sector_rotation_snapshot else []
    for row in rows:
        ticker = str(extract(row, "ticker", "") or "")
        members = quadrants.get(quadrant_of_row(row) or "")
        if members is None or not ticker:
            continue
        for name in (ticker, normalize_to_canonical_sector(ticker)):
            if name and name not in members:
                members.append(name)
    return SectorView(macro_direction is not None, leading, lagging, quadrants)
