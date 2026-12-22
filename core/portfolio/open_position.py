"""Purchases that make up the position held today, replayed from the trade log.

Architecture Layer: core/portfolio (pure domain).
"""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, List, Mapping, Sequence

from core.portfolio.security_identity import same_security

_UNIT_TOLERANCE = Decimal("0.0001")  # brokers round fractional shares differently


@dataclass(frozen=True)
class OpenPurchase:
    """One purchase and how many of its units are still held."""

    day: date
    units: Decimal


def open_purchases(trades: Sequence[Mapping[str, Any]], symbol: str, units_held: Decimal) -> List[OpenPurchase]:
    """Purchases since the position was last at zero, oldest first.

    A sale reduces every earlier purchase in proportion, matching the average-cost method. Returns an
    empty list when the log does not add up to `units_held`: its dates cannot be trusted then.
    `trades` must already exclude voided rows.
    """
    rows = [row for row in trades if same_security(str(row.get("Symbol") or ""), symbol)]
    purchases: List[OpenPurchase] = []
    try:
        for row in sorted(rows, key=lambda item: str(item.get("Timestamp") or "")):
            action = str(row.get("Action") or "").strip().upper()
            if action not in ("BUY", "SELL"):
                continue
            units = Decimal(str(row.get("Units")))
            if not units.is_finite() or units <= 0:
                return []
            if action == "BUY":
                purchases.append(OpenPurchase(date.fromisoformat(str(row.get("Timestamp"))[:10]), units))
                continue
            held = sum((purchase.units for purchase in purchases), Decimal("0"))
            left = held - units
            if left <= _UNIT_TOLERANCE:
                purchases = []
            else:
                purchases = [OpenPurchase(p.day, p.units * left / held) for p in purchases]
    except (InvalidOperation, ValueError):
        return []
    total = sum((purchase.units for purchase in purchases), Decimal("0"))
    return purchases if abs(total - units_held) <= _UNIT_TOLERANCE else []
