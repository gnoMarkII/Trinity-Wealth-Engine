from abc import ABC, abstractmethod
from typing import Any, Mapping, Optional

from tools.portfolio.domain.history_rebuild import PriceHistory


class YearlyReportStorePort(ABC):
    """Port interface for the last yearly report of each portfolio and the closes it was built from."""

    @abstractmethod
    def load_report(self, portfolio_id: str) -> Optional[dict[str, Any]]:
        """The saved report, or None when there is none that can be read."""
        ...

    @abstractmethod
    def save_report(self, portfolio_id: str, report: Mapping[str, Any]) -> None:
        """Replace the saved report; ``report`` holds JSON values only."""
        ...

    @abstractmethod
    def load_closes(self, portfolio_id: str) -> dict[str, PriceHistory]:
        """The saved closes by asset; empty when there are none that can be read."""
        ...

    @abstractmethod
    def save_closes(self, portfolio_id: str, closes: Mapping[str, PriceHistory]) -> None:
        ...
