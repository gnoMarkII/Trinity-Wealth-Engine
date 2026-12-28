"""What the net worth page needs from the portfolios."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Mapping, Optional, Protocol, Sequence

from core.portfolio.net_worth import NetWorthItem


class PortfoliosReaderPort(Protocol):
    def list_portfolios(self) -> Sequence[Any]:
        ...

    def get_structured_portfolio_state(self, refresh_prices: bool = False, *, portfolio_id: str) -> Any:
        ...

    def get_structured_performance_history(self, *, portfolio_id: str) -> Sequence[Mapping[str, Any]]:
        """The value recorded each day; a day may have several revisions."""
        ...

    def get_structured_trades_log(self, *, portfolio_id: str) -> Sequence[dict[str, Any]]:
        ...


class NetWorthItemsPort(Protocol):
    """Typed-in assets and debts with the amount of each day. Each call is saved whole or not at all."""

    def items(self) -> Sequence[NetWorthItem]:
        ...

    def add(self, item: NetWorthItem) -> None:
        ...

    def describe(self, item_id: str, name: str, category: str) -> None:
        ...

    def set_amount(self, item_id: str, day: date, amount_thb: Decimal) -> None:
        ...

    def remove_amount(self, item_id: str, day: date) -> None:
        ...

    def set_closed(self, item_id: str, day: Optional[date]) -> None:
        ...

    def delete(self, item_id: str) -> None:
        ...
