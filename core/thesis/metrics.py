"""Shared reading rules for the metrics and alerts behind thesis falsifiers."""
from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence

from core.thesis.models import FalsifierRule

_FLOOR_SHARE = Decimal("0.70")
_CALENDAR_TYPES = ("STALE", "DATE_CHANGED", "NEW_SOURCE")


def operating_margin_pct(quant: Mapping[str, Any]) -> Optional[Any]:
    """Operating margin of an equity analysis; current analyses keep it in a structured GAAP item."""
    for key in ("operating_margin_pct", "operating_margin", "ebit_margin_pct"):
        if quant.get(key) is not None:
            return quant[key]
    # A gain that comes once would hide a business that earns less
    item = quant.get("operating_margin_without_one_off_gain") or quant.get("gaap_operating_margin")
    return item.get("value_pct") if isinstance(item, Mapping) else None


def company_floor(actual_pct: Any) -> Optional[Decimal]:
    """Alert level at 70% of the reported figure; a figure at or below zero has no meaningful floor."""
    if actual_pct is None or isinstance(actual_pct, bool):
        return None
    actual = Decimal(str(actual_pct))
    if not actual.is_finite() or actual <= 0:
        return None
    return (actual * _FLOOR_SHARE).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


class AlertGroups(NamedTuple):
    """Watchdog alerts by what they mean for the thesis."""

    breaches: List[Dict[str, Any]]   # a rule is broken, or the alert type is unknown
    calendar: List[Dict[str, Any]]   # an expected event is overdue or was moved
    unchecked: List[Dict[str, Any]]  # the rule lacked the data to be checked


def group_alerts(rows: Sequence[Dict[str, Any]]) -> AlertGroups:
    """Sorts alerts so only broken rules are presented as breaches."""
    groups = AlertGroups([], [], [])
    for row in rows:
        kind = str(row.get("exception_type") or "").strip().upper()
        if kind == "NOT_EVALUABLE":
            groups.unchecked.append(row)
        elif kind in _CALENDAR_TYPES:
            groups.calendar.append(row)
        else:
            groups.breaches.append(row)
    return groups


# Quarterly margins read from the company's statements, by their name in the statement ratios.
STATEMENT_METRICS: Mapping[str, str] = {
    "gross_margin": "gross_margin_pct",
    "gross_margin_pct": "gross_margin_pct",
    "net_margin": "net_margin_pct",
    "net_margin_pct": "net_margin_pct",
}
# Read from prices or saved analyses. Every other metric is a figure only the company publishes.
_ANALYSIS_METRICS = frozenset({
    "current_price", "price", "pe_ratio", "pe", "revenue_growth_yoy", "revenue_growth",
    "operating_margin", "operating_margin_pct", "fcf_margin", "fcf_margin_pct",
})
_FIGURE_MAX_AGE_DAYS = 150  # a quarter, the wait for its results, and some delay


def is_entered_by_hand(metric_name: str) -> bool:
    return metric_name not in STATEMENT_METRICS and metric_name not in _ANALYSIS_METRICS


class QuarterFigure(NamedTuple):
    """One reported figure and the quarter it belongs to."""

    value: Decimal
    period: str
    period_end: date
    source: str
    source_url: Optional[str] = None

    def is_known_on(self, day: date) -> bool:
        return self.period_end <= day

    def is_too_old_on(self, day: date) -> bool:
        return (day - self.period_end).days > _FIGURE_MAX_AGE_DAYS


class RuleReading(NamedTuple):
    """What one thesis rule was checked against; ``breached`` is None when it could not be checked."""

    falsifier: FalsifierRule
    breached: Optional[bool]
    value: Optional[Decimal]
    figure: Optional[QuarterFigure]
    note: str
    can_enter: bool
