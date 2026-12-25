"""Reported quarterly figures behind thesis rules: margins from statements, the rest entered by hand."""
from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
import logging
from typing import Any, Callable, Mapping, Optional, Protocol

from application.thesis.ports import QuarterFigurePort
from core.portfolio.security_identity import is_thai_listing_symbol
from core.thesis.metrics import STATEMENT_METRICS, QuarterFigure

log = logging.getLogger(__name__)


class EnteredFigureStore(Protocol):
    def latest_figure(self, ticker: str, metric_name: str) -> Optional[QuarterFigure]: ...

    def add_figure(self, ticker: str, metric_name: str, figure: QuarterFigure) -> None: ...


def _market(ticker: str) -> str:
    return "TH" if is_thai_listing_symbol(ticker) else "US"


class QuarterFigureAdapter(QuarterFigurePort):
    """Reads saved statements only; ``refresh`` is the one call that may go to the network."""

    def __init__(
        self,
        saved_statements: Callable[[str, str], Optional[Mapping[str, Any]]],
        fetch_statements: Callable[[str, str], Any],
        entered: EnteredFigureStore,
    ) -> None:
        self._saved_statements = saved_statements
        self._fetch_statements = fetch_statements
        self._entered = entered

    def latest(self, ticker: str, metric_name: str) -> Optional[QuarterFigure]:
        ratio = STATEMENT_METRICS.get(metric_name)
        if ratio is None:
            return self._entered.latest_figure(ticker, metric_name)
        try:
            statements = self._saved_statements(ticker, _market(ticker)) or {}
        except Exception as exc:
            log.warning("Could not read saved statements of %s: %s", ticker, exc)
            return None
        figures = [f for f in (self._figure(row, ratio) for row in statements.get("ratios_quarterly") or []) if f]
        return max(figures, key=lambda f: f.period_end, default=None)

    @staticmethod
    def _figure(row: Mapping[str, Any], ratio: str) -> Optional[QuarterFigure]:
        try:
            value = Decimal(str(row[ratio]))
            end = date.fromisoformat(str(row["period_end_date"])[:10])
        except (KeyError, InvalidOperation, ValueError):
            return None
        return QuarterFigure(value, str(row.get("period_key") or end), end, "งบการเงิน") if value.is_finite() else None

    def record(self, ticker: str, metric_name: str, figure: QuarterFigure) -> None:
        self._entered.add_figure(ticker, metric_name, figure)

    def refresh(self, ticker: str) -> None:
        self._fetch_statements(ticker, _market(ticker))
