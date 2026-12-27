"""The stock screener as the league's list of stocks."""
from __future__ import annotations

from datetime import date, datetime
import time
from typing import Any, Callable, Dict, Optional, Protocol

from application.arena.ports import StockList, StockListUnavailableError
from application.equity.screener_service import ScreenerUnavailableError
from core.arena.models import Stock

WAIT_SECONDS = 15 * 60


class ScreenerPort(Protocol):
    @property
    def refreshing(self) -> bool: ...

    def current(self) -> Optional[Dict[str, Any]]: ...

    def start_refresh(self) -> bool: ...


class ScreenerStockList:
    def __init__(self, screener: ScreenerPort, sleep: Callable[[float], None] = time.sleep) -> None:
        self._screener = screener
        self._sleep = sleep

    def latest(self) -> Optional[StockList]:
        try:
            snapshot = self._screener.current()
        except ScreenerUnavailableError:
            return None
        return None if snapshot is None else _to_list(snapshot)

    def refresh(self) -> StockList:
        before = self.latest()
        self._screener.start_refresh()
        for _ in range(WAIT_SECONDS):
            if not self._screener.refreshing:
                break
            self._sleep(1)
        # A failed build keeps the old result and raises nothing, so only a newer one counts.
        after = self.latest()
        if after is None or (before is not None and after.built_at <= before.built_at):
            raise StockListUnavailableError("อัปเดตรายชื่อหุ้นจาก Screener ไม่สำเร็จ")
        return after


def _to_list(snapshot: Dict[str, Any]) -> StockList:
    return StockList(
        as_of=date.fromisoformat(snapshot["as_of"]),
        built_at=datetime.fromisoformat(snapshot["built_at"]),
        recipe_version=snapshot["recipe_version"],
        stocks=[
            Stock(
                symbol=s["symbol"],
                name=s["name"],
                sector=s["sector"],
                ranks={name: r["rank"] for name, r in s["recipes"].items() if r.get("rank") is not None},
                member_of=tuple(sorted(name for name, r in s["recipes"].items() if r.get("is_member"))),
            )
            for s in snapshot["stocks"]
        ],
    )
