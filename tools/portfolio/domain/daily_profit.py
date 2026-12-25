"""Profit of each day, for the calendar and the profit line. Money paid in or taken out is no profit."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class DayProfit:
    """Profit since the first trade as the snapshot of ``date`` sees it: at the closes of the day before."""

    date: str
    unrealized: Decimal
    realized: Optional[Decimal]  # None in snapshots from before sold profit was recorded


def recorded_profit(rows: Sequence[Mapping[str, Any]]) -> list[DayProfit]:
    """Profit of the last snapshot of each day, oldest first; ``rows`` in the order they were taken."""
    latest = {str(row["Date"]): row for row in rows}
    return [
        DayProfit(
            day,
            Decimal(str(latest[day]["Unrealized_PnL"])),
            None if latest[day].get("Realized_PnL_Total") is None else Decimal(str(latest[day]["Realized_PnL_Total"])),
        )
        for day in sorted(latest)
    ]


def profit_by_day(days: Sequence[DayProfit]) -> dict[str, Decimal]:
    """Profit since the day before. Days that cannot be compared are left out, such as the first."""
    result = {}
    for before, day in zip(days, days[1:]):
        change = day.unrealized - before.unrealized
        if before.realized is not None and day.realized is not None:
            result[day.date] = change + day.realized - before.realized
        elif before.realized is None and day.realized is None:
            result[day.date] = change
    return result
