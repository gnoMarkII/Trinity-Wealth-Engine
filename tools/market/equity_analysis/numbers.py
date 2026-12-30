"""Going between the floats of the providers and Decimal."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Optional


def to_float(value: Optional[Decimal]) -> Optional[float]:
    return float(value) if value is not None else None


def to_dec(value: Optional[float]) -> Optional[Decimal]:
    """Statement value as Decimal; None for missing or non-finite numbers."""
    if value is None:
        return None
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


def two_decimals(value: Optional[float]) -> Optional[float]:
    """Only for what is shown: scores are worked out from the figure as it came."""
    amount = to_dec(value)
    return None if amount is None else float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
