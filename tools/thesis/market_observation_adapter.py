"""Adapter implementing MarketObservationPort by querying Vault sidecars and market data."""
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from application.thesis.ports import MarketObservationPort
from tools.portfolio.adapters.advisory_vault_adapter import EquitySidecarAdapter
from core.portfolio.security_identity import symbol_lookup_variants
from core.thesis.metrics import operating_margin_pct

log = logging.getLogger(__name__)


class _SidecarSnapshot:
    """Reads the sidecars on first use, then reuses that result."""

    def __init__(self, source: EquitySidecarAdapter) -> None:
        self._source = source
        self._sidecars: Optional[Dict[str, Any]] = None

    def get_all_equity_sidecars(self) -> Dict[str, Any]:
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
    @staticmethod
    def _first_not_none(*values: Any) -> Any:
        """Return the first present value; zero is a valid financial observation."""
        return next((value for value in values if value is not None), None)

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

        item = next((sidecars[k] for k in symbol_lookup_variants(clean, "TH") if sidecars.get(k)), None)
        if not item or not isinstance(item, dict):
            return None

        raw_quant = item.get("quant_signals")
        if raw_quant is None:
            raw_quant = item.get("quantitative_signals")  # legacy sidecar alias
        if hasattr(raw_quant, "model_dump"):
            quant = raw_quant.model_dump()
        elif isinstance(raw_quant, dict):
            quant = raw_quant
        else:
            quant = {}

        val = None
        if metric_name in ("revenue_growth_yoy", "revenue_growth"):
            val = self._first_not_none(
                quant.get("revenue_growth_yoy_pct"), quant.get("revenue_growth_yoy"),
                quant.get("revenue_growth"), item.get("revenue_growth_yoy_pct"),
                item.get("revenue_growth_yoy"),
            )
        elif metric_name in ("operating_margin", "operating_margin_pct"):
            val = self._first_not_none(operating_margin_pct(quant), item.get("operating_margin_pct"))
        elif metric_name in ("fcf_margin", "fcf_margin_pct"):
            val = self._first_not_none(quant.get("fcf_margin_pct"),
                                       quant.get("fcf_margin"), item.get("fcf_margin_pct"))
        elif metric_name in ("gross_margin", "gross_margin_pct"):
            val = self._first_not_none(quant.get("gross_margin_pct"),
                                       quant.get("gross_margin"), item.get("gross_margin_pct"))
        elif metric_name in ("current_price", "price"):
            val = self._first_not_none(item.get("current_price"),
                                       quant.get("raw_analysis_price_str"),
                                       quant.get("raw_analysis_price"))
        elif metric_name in ("pe_ratio", "pe"):
            val = self._first_not_none(quant.get("pe_ratio"), item.get("pe_ratio"))
        elif metric_name in quant:
            val = quant.get(metric_name)
        elif metric_name in item:
            val = item.get(metric_name)

        if val is not None:
            try:
                parsed = Decimal(str(val))
                return parsed if parsed.is_finite() else None
            except Exception:
                return None
        return None

    def get_upcoming_catalyst_date(self, ticker: str, catalyst_name: str) -> Optional[str]:
        clean = ticker.strip().upper()
        try:
            sidecars = self._sidecar_adapter.get_all_equity_sidecars()
        except Exception:
            return None

        item = next((sidecars[k] for k in symbol_lookup_variants(clean, "TH") if sidecars.get(k)), None)
        if not item or not isinstance(item, dict):
            return None

        for cat in item.get("catalysts", []):
            if isinstance(cat, dict) and cat.get("name") == catalyst_name:
                return str(cat.get("date") or "")
        return None

