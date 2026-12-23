from abc import ABC, abstractmethod
from decimal import Decimal

from tools.portfolio.domain.history_rebuild import PriceHistory


class PriceHistoryPort(ABC):
    """Port interface for daily closing prices, not adjusted for dividends."""

    @abstractmethod
    def fetch_closes(self, symbol: str, currency: str, start: str) -> PriceHistory:
        """Closing prices of one asset from ``start`` (YYYY-MM-DD). Raises ValueError when there are none."""
        ...

    @abstractmethod
    def fetch_usd_thb(self, start: str) -> tuple[tuple[str, Decimal], ...]:
        """Daily USD/THB closes from ``start``. Raises ValueError when there are none."""
        ...
