"""Whether a company has more cash than debt, in words: an AI has read a negative amount as cash."""
from __future__ import annotations

from typing import Literal, Optional


def net_position(net_cash_debt: Optional[float]) -> tuple[Literal["net_cash", "net_debt"], Optional[float]]:
    """The name and the size, never negative, of cash less debt. Without a figure the size is None."""
    if net_cash_debt is not None and net_cash_debt < 0:
        return "net_debt", -net_cash_debt
    return "net_cash", net_cash_debt
