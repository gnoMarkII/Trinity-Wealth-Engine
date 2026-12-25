from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Callable, Optional, List, Dict, Sequence


class PerformanceRepositoryPort(ABC):
    """Port interface for immutable, versioned portfolio performance snapshots."""

    @abstractmethod
    def upsert_snapshot(self, portfolio_id: str, row: Dict) -> None:
        """Append a snapshot revision; do not overwrite a prior revision."""
        ...

    @abstractmethod
    def read_history(
        self, portfolio_id: str = "default", days: Optional[int] = None,
        as_of_utc: Optional[str] = None,
    ) -> List[Dict]:
        """Read versioned snapshots available no later than the requested cutoff."""
        ...

    def replace_history(
        self,
        portfolio_id: str,
        rows: Sequence[Dict],
        keep_after: str,
        realized_total: Callable[[str], Decimal],
        realized_ytd: Callable[[str], Decimal],
    ) -> str:
        """Replace all snapshots dated up to ``keep_after`` with ``rows``; later ones are kept.

        The latest kept snapshot of each day gets its realized P/L from ``realized_total(date)`` and
        ``realized_ytd(date)``; superseded ones only gain a missing total.
        Returns where the replaced history was backed up.
        """
        raise NotImplementedError
