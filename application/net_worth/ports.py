"""What the net worth page needs from the portfolios."""
from __future__ import annotations

from typing import Any, Protocol, Sequence


class PortfoliosReaderPort(Protocol):
    def list_portfolios(self) -> Sequence[Any]:
        ...

    def get_structured_portfolio_state(self, refresh_prices: bool = False, *, portfolio_id: str) -> Any:
        ...
