"""Compare the yearly figures behind a rank with the company's own SEC filing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import List, Optional, Sequence

MAX_GAP_PCT = Decimal("5")
SAME_YEAR_DAYS = 10
YEAR_DAYS = 365


@dataclass(frozen=True)
class PeriodFigures:
    end: date
    revenue: Optional[Decimal]
    net_income: Optional[Decimal]


@dataclass(frozen=True)
class FigureCheck:
    name: str
    used: Optional[Decimal]
    filed: Optional[Decimal]
    gap_pct: Optional[Decimal]
    matches: Optional[bool]  # None when one side is missing


@dataclass(frozen=True)
class LatestQuarter:
    end: date
    revenue: Optional[Decimal]
    net_income: Optional[Decimal]
    revenue_change_pct: Optional[Decimal]
    net_income_change_pct: Optional[Decimal]


def _near(periods: Sequence[PeriodFigures], end: date, days_back: int = 0) -> Optional[PeriodFigures]:
    return next((p for p in periods if abs((end - p.end).days - days_back) <= SAME_YEAR_DAYS), None)


def _check(name: str, used: Optional[Decimal], filed: Optional[Decimal]) -> FigureCheck:
    if used is None or filed is None:
        return FigureCheck(name, used, filed, None, None)
    largest = max(abs(used), abs(filed))
    gap = abs(used - filed) / largest * 100 if largest else Decimal(0)
    return FigureCheck(name, used, filed, gap, gap <= MAX_GAP_PCT)


def compare_year(used: PeriodFigures, filed: Sequence[PeriodFigures]) -> List[FigureCheck]:
    """Checks for the fiscal year the rank used; empty when the filings do not hold that year."""
    same = _near(filed, used.end)
    if same is None:
        return []
    return [_check("revenue", used.revenue, same.revenue), _check("net_income", used.net_income, same.net_income)]


def newer_year(used_end: date, filed: Sequence[PeriodFigures]) -> Optional[date]:
    newest = max((p.end for p in filed), default=used_end)
    return newest if (newest - used_end).days > SAME_YEAR_DAYS else None


def _change(now: Optional[Decimal], before: Optional[Decimal]) -> Optional[Decimal]:
    """Growth in percent; undefined from a loss or from nothing."""
    return None if now is None or before is None or before <= 0 else (now - before) / before * 100


def latest_quarter(quarters: Sequence[PeriodFigures]) -> Optional[LatestQuarter]:
    newest = max(quarters, key=lambda p: p.end, default=None)
    if newest is None:
        return None
    before = _near(quarters, newest.end, YEAR_DAYS)
    return LatestQuarter(
        end=newest.end,
        revenue=newest.revenue,
        net_income=newest.net_income,
        revenue_change_pct=_change(newest.revenue, before.revenue if before else None),
        net_income_change_pct=_change(newest.net_income, before.net_income if before else None),
    )
