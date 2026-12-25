"""What people talk about now: read at most once an hour and kept in memory."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import threading
from typing import Any, Callable, Dict, List, Optional

from application.equity.screener_ports import ScreenedStocksPort, ScreenerDataError, StockBuzzPort
from core.equity_screener.buzz import TalkedAbout, rank_buzz

log = logging.getLogger(__name__)

MAX_AGE = timedelta(hours=1)
RETRY_AFTER = timedelta(minutes=5)


class BuzzUnavailableError(RuntimeError):
    """The source failed and there is no earlier answer to show."""


class StockBuzzService:
    def __init__(
        self,
        source: StockBuzzPort,
        screener: ScreenedStocksPort,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._source = source
        self._screener = screener
        self._clock = clock
        self._lock = threading.Lock()  # visitors that arrive together share one read
        self._latest: Optional[Dict[str, Any]] = None
        self._read_at: Optional[datetime] = None
        self._failed_at: Optional[datetime] = None

    def current(self) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            old = self._read_at is None or now - self._read_at >= MAX_AGE
            waiting = self._failed_at is not None and now - self._failed_at < RETRY_AFTER
            if old and not waiting:
                self._read(now)
            if self._latest is None:
                raise BuzzUnavailableError("the list of talked-about stocks is unavailable")
            return {**self._latest, "is_old": self._failed_at is not None}

    def _read(self, now: datetime) -> None:
        try:
            mentions = self._source.fetch_mentions()
            listed = self._source.fetch_listed([m.symbol for m in mentions])
            trending = self._source.fetch_trending()
        except ScreenerDataError as exc:
            log.warning("[STOCK_BUZZ] | not updated | %s", exc)
            self._failed_at = now
            return
        ranked, doubtful = rank_buzz(mentions, listed, trending or ())
        if not ranked:
            log.warning("[STOCK_BUZZ] | not updated | no stock in the answer")
            self._failed_at = now
            return
        self._latest = {
            "updated_at": now.isoformat(),
            "trending_known": trending is not None,
            "stocks": self._rows(ranked),
            "doubtful": self._rows(doubtful),
        }
        self._read_at, self._failed_at = now, None

    def _rows(self, stocks: List[TalkedAbout]) -> List[Dict[str, Any]]:
        screened = self._screener.find([s.symbol for s in stocks])
        return [
            {
                "rank": i,
                "symbol": s.symbol,
                "name": s.name,
                "mentions": s.mentions,
                "mentions_day_before": s.day_before,
                "is_rising": s.is_rising,
                "is_trending": s.is_trending,
                "price": None if s.price is None else float(s.price),
                "change_pct": None if s.change_pct is None else round(float(s.change_pct), 2),
                "in_screener": s.symbol in screened,
                "on_lists": [
                    name for name, result in screened.get(s.symbol, {}).get("recipes", {}).items() if result["is_member"]
                ],
            }
            for i, s in enumerate(stocks, 1)
        ]
