from abc import ABC, abstractmethod
from typing import Dict, List, Mapping, Optional


class DividendHistoryPort(ABC):
    """Port interface for fetching external dividend historical records."""

    requires_network: bool = False

    @abstractmethod
    def fetch_dividend_history(
        self, symbols: List[str], markets: Optional[Mapping[str, str]] = None
    ) -> Dict[str, List[Dict]]:
        """Fetch dividend payout history for a list of ticker symbols.

        Args:
            symbols: Portfolio symbols as stored on holdings (e.g. ['AAPL', 'PTT']).
            markets: Symbol -> listing exchange ('TH' | 'US'), resolved by the domain.
                Adapters map this to their own ticker convention and currency and must
                not infer the market from the symbol; symbols without a market are not
                looked up.

        Returns:
            Dict keyed by the given symbols -> list of dividend records, each containing
            {'date': 'YYYY-MM-DD', 'amount': float, 'currency': 'THB' | 'USD'}.
            A symbol whose lookup failed is left out.
        """
        ...
