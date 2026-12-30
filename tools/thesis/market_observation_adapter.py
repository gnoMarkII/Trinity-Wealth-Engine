"""Adapter implementing MarketObservationPort by querying Vault sidecars and market data."""
import logging
from decimal import Decimal
from typing import Callable, Dict, Optional

from application.thesis.ports import MarketObservationPort
from tools.portfolio.adapters.advisory_vault_adapter import EquitySidecarAdapter
from core.equity_analytics.analysis_view import AnalysisView
from core.portfolio.security_identity import symbol_lookup_variants

log = logging.getLogger(__name__)


# Names a thesis rule may use, and the name of the figure in the analysis
_OTHER_NAMES = {
    "revenue_growth_yoy": "revenue_growth_yoy_pct",
    "revenue_growth": "revenue_growth_yoy_pct",
    "fcf_margin": "fcf_margin_pct",
    "pe": "pe_ratio",
}


class _SidecarSnapshot:
    """Reads the sidecars on first use, then reuses that result."""

    def __init__(self, source: EquitySidecarAdapter) -> None:
        self._source = source
        self._sidecars: Optional[Dict[str, AnalysisView]] = None

    def get_all_equity_sidecars(self) -> Dict[str, AnalysisView]:
        if self._sidecars is None:
            self._sidecars = self._source.get_all_equity_sidecars()
        return self._sidecars


def _read_once(reader: Callable[[], Dict[str, Decimal]]) -> Callable[[], Dict[str, Decimal]]:
    cached: Dict[str, Dict[str, Decimal]] = {}

    def read() -> Dict[str, Decimal]:
        if "prices" not in cached:
            cached["prices"] = reader()
        return cached["prices"]

    return read


class VaultMarketObservationAdapter(MarketObservationPort):
    """Adapts Obsidian Vault equity analysis sidecars into the MarketObservationPort."""

    def __init__(
        self,
        sidecar_adapter: Optional[EquitySidecarAdapter] = None,
        holding_prices: Optional[Callable[[], Dict[str, Decimal]]] = None,
    ) -> None:
        self._sidecar_adapter = sidecar_adapter or EquitySidecarAdapter()
        self._holding_prices = holding_prices

    def snapshot(self) -> "VaultMarketObservationAdapter":
        return VaultMarketObservationAdapter(
            _SidecarSnapshot(self._sidecar_adapter),
            _read_once(self._holding_prices) if self._holding_prices else None,
        )

    def get_financial_metric(self, ticker: str, metric_name: str) -> Optional[Decimal]:
        if metric_name in ("current_price", "price"):
            # The portfolio price is refreshed daily; the analysis price is as old as the analysis.
            held = self._holding_price(ticker)
            if held is not None:
                return held
        return self._sidecar_metric(ticker, metric_name)

    def _holding_price(self, ticker: str) -> Optional[Decimal]:
        """Portfolio price of a held asset; the only price source for gold and funds."""
        if self._holding_prices is None:
            return None
        try:
            return self._holding_prices().get(ticker.strip().upper())
        except Exception as e:
            log.warning("Could not read portfolio prices for %s: %s", ticker, e)
            return None

    def _sidecar_metric(self, ticker: str, metric_name: str) -> Optional[Decimal]:
        clean = ticker.strip().upper()
        try:
            sidecars = self._sidecar_adapter.get_all_equity_sidecars()
        except Exception as e:
            log.warning("Could not read equity sidecars for %s: %s", clean, e)
            return None

        view = next((sidecars[k] for k in symbol_lookup_variants(clean, "TH") if sidecars.get(k)), None)
        if view is None:
            return None
        if metric_name in ("operating_margin", "operating_margin_pct"):
            return view.operating_margin_pct
        if metric_name in ("current_price", "price"):
            return view.price
        return view.figures.get(_OTHER_NAMES.get(metric_name, metric_name))
