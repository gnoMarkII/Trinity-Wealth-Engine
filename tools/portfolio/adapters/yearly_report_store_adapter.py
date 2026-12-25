"""Yearly reports as JSON files, two for each portfolio: the report, and the closes it was built from."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Optional

from core.logger import get_logger
from tools.portfolio.domain.history_rebuild import PriceHistory
from tools.portfolio.domain.validator import validate_portfolio_id
from tools.portfolio.ports.yearly_report_port import YearlyReportStorePort
from tools.storage.json_state_store_adapter import JsonFileStateStoreAdapter

log = get_logger(__name__)


class YearlyReportStoreAdapter(YearlyReportStorePort):
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def _file(self, portfolio_id: str, content: str) -> JsonFileStateStoreAdapter:
        return JsonFileStateStoreAdapter(self._directory / f"{validate_portfolio_id(portfolio_id)}.{content}.json")

    def _load(self, portfolio_id: str, content: str) -> Optional[dict[str, Any]]:
        file = self._file(portfolio_id, content)
        try:
            return file.load()
        except ValueError as exc:
            log.warning("[YEARLY REPORT %s] | unreadable %s | %s", portfolio_id, file.path.name, exc)
            return None

    def load_report(self, portfolio_id: str) -> Optional[dict[str, Any]]:
        return self._load(portfolio_id, "report")

    def save_report(self, portfolio_id: str, report: Mapping[str, Any]) -> None:
        self._file(portfolio_id, "report").save(dict(report))

    def load_closes(self, portfolio_id: str) -> dict[str, PriceHistory]:
        return {
            symbol: PriceHistory(
                saved["asset_class"],
                tuple((day, Decimal(price)) for day, price in saved["closes"].items()),
                tuple((day, Decimal(ratio)) for day, ratio in saved["splits"].items()),
            )
            for symbol, saved in (self._load(portfolio_id, "closes") or {}).items()
        }

    def save_closes(self, portfolio_id: str, closes: Mapping[str, PriceHistory]) -> None:
        self._file(portfolio_id, "closes").save({
            symbol: {
                "asset_class": history.asset_class,
                "closes": {day: str(price) for day, price in history.closes},
                "splits": {day: str(ratio) for day, ratio in history.splits},
            }
            for symbol, history in closes.items()
        })
