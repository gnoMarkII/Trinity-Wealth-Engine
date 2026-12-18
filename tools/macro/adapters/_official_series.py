"""Shared deterministic math and fail-closed validation for Thai official series adapters.

All growth-rate arithmetic runs on ``decimal.Decimal``; floats appear only on the
returned snapshot, which is the storage/wire boundary.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List, Optional, Sequence, Tuple

_CENT = Decimal("0.01")
_HUNDRED = Decimal("100")

# (lower, upper) plausibility bounds in % YoY, mirroring the application-layer catalog.
SERIES_BOUNDS: Dict[str, Tuple[Decimal, Decimal]] = {
    "TH_REAL_GDP": (Decimal("-30"), Decimal("30")),
    "TH_CPI_YOY": (Decimal("-20"), Decimal("40")),
    "TH_CORE_CPI_YOY": (Decimal("-10"), Decimal("30")),
    "TH_MPI_YOY": (Decimal("-50"), Decimal("50")),
}


@dataclass(frozen=True)
class OfficialSeriesSnapshot:
    series_id: str
    indicator_name: str
    source_authority: str
    frequency: str
    unit: str
    value: float
    prev: Optional[float]
    ma: Optional[float]
    period: str
    observed_at: str
    observation_count: int


def round2(value: Decimal) -> Decimal:
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


def pct_change(current: Decimal, base: Decimal) -> Decimal:
    if base == 0:
        raise ValueError("Cannot compute growth against a zero base level")
    return (current / base - 1) * _HUNDRED


def month_end_iso(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"


def quarter_end_iso(year: int, quarter: int) -> str:
    return month_end_iso(year, quarter * 3)


def build_snapshot(
    *,
    series_id: str,
    indicator_name: str,
    source_authority: str,
    frequency: str,
    yoy_points: Sequence[Tuple[str, str, Decimal]],
    ma_window: int,
    min_points: int,
) -> OfficialSeriesSnapshot:
    """Build a validated snapshot from chronologically ordered (period, observed_at, yoy) points.

    ``value`` is the latest YoY, ``prev`` the one before, and ``ma`` the mean of the last
    ``ma_window`` YoY readings. Raises ValueError (fail closed) when history is too short
    or any reading in the window falls outside the plausibility bounds.
    """
    ordered: List[Tuple[str, str, Decimal]] = list(yoy_points)
    if len(ordered) < min_points:
        raise ValueError(
            f"{series_id}: only {len(ordered)} YoY readings, need at least {min_points}"
        )
    lower, upper = SERIES_BOUNDS[series_id]
    window = [yoy for _, _, yoy in ordered[-ma_window:]]
    for _, _, yoy in ordered[-max(ma_window, 2):]:
        if not lower <= yoy <= upper:
            raise ValueError(f"{series_id}: YoY {yoy} outside plausible range [{lower}, {upper}]")

    period, observed_at, latest = ordered[-1]
    prev = ordered[-2][2]
    ma = sum(window, Decimal("0")) / Decimal(len(window))
    return OfficialSeriesSnapshot(
        series_id=series_id,
        indicator_name=indicator_name,
        source_authority=source_authority,
        frequency=frequency,
        unit="% YoY",
        value=float(round2(latest)),
        prev=float(round2(prev)),
        ma=float(round2(ma)),
        period=period,
        observed_at=observed_at,
        observation_count=len(ordered),
    )
