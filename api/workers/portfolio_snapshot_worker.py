"""Background Daily Snapshot Worker for Portfolios."""
from __future__ import annotations

import asyncio
from datetime import datetime, time, timezone
import logging
import re
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

from core.market_calendar import BANGKOK_TZ

if TYPE_CHECKING:
    from tools.portfolio.service import PortfolioService

log = logging.getLogger(__name__)

# The US market closes at 03:00 or 04:00 in Bangkok; from 06:00 its closing prices are out.
_SNAPSHOT_FROM = time(6, 0)
_MAX_PRICE_ATTEMPTS = 3
_MAX_DIVIDEND_ATTEMPTS = 3
_FAILED_STATUS = re.compile(r"fail|error|timeout|unavailable", re.IGNORECASE)


def _failed_prices(refresh_info: Optional[Mapping[str, str]]) -> list[str]:
    """Names whose price could not be fetched. Statement-valued funds are left out: a retry cannot help them."""
    return sorted(
        name
        for name, status in (refresh_info or {}).items()
        if not status.startswith("Statement NAV") and _FAILED_STATUS.search(status)
    )


class PortfolioDailySnapshotWorker:
    """Asynchronous background worker that ensures all portfolios have a daily performance snapshot."""

    def __init__(
        self,
        service: PortfolioService,
        check_interval_seconds: float = 1800.0,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        refresh_statements: Optional[Callable[[], None]] = None,
        rebuild_yearly_reports: Optional[Callable[[], None]] = None,
        record_gold_price: Optional[Callable[[], None]] = None,
        compare_second_source: Optional[Callable[[], None]] = None,
    ) -> None:
        self._compare_second_source = compare_second_source
        self._record_gold_price = record_gold_price
        self._rebuild_yearly_reports = rebuild_yearly_reports
        self._refresh_statements = refresh_statements
        self._statements_day = ""
        self._service = service
        self._clock = clock
        self._price_attempts: dict[tuple[str, str], int] = {}
        self._dividend_attempts: dict[tuple[str, str], int] = {}
        self._interval = check_interval_seconds
        self._running = False
        self._task: Optional[asyncio.Task] = None

    def snapshot_all_portfolios(self, refresh_prices: bool = False, force: bool = False) -> dict[str, str]:
        """Record a performance snapshot for all portfolios that don't have one since this morning.

        With ``refresh_prices`` a portfolio whose prices are incomplete is left for the next check,
        up to ``_MAX_PRICE_ATTEMPTS`` times a day; then it is recorded with the prices it has.
        """
        now = self._clock().astimezone(BANGKOK_TZ)
        today_str = now.date().isoformat()
        results: dict[str, str] = {}
        if not force and now.time() < _SNAPSHOT_FROM:
            return results
        self._price_attempts = {key: n for key, n in self._price_attempts.items() if key[1] == today_str}
        try:
            portfolios = self._service.list_portfolios()
        except Exception as exc:
            log.warning("PortfolioDailySnapshotWorker: Failed to list portfolios: %s", exc)
            return {"error": f"Failed to list portfolios: {exc}"}

        for p in portfolios:
            pid = p.id
            try:
                if not force:
                    recent = self._service.get_structured_performance_history(days=2, portfolio_id=pid)
                    if any(self._covers_today(r, today_str) for r in recent):
                        results[pid] = f"Already snapshotted for {today_str}"
                        continue

                if refresh_prices and not self._prices_ready(pid, today_str):
                    results[pid] = "Waiting for prices"
                    continue

                # Prices are already in the saved state; fetching here would hold the portfolio lock.
                msg = self._service.record_performance_snapshot(refresh_prices=False, portfolio_id=pid)
                results[pid] = msg
                if msg.startswith("Error"):
                    log.warning("PortfolioDailySnapshotWorker: Snapshot not recorded for %s: %s", pid, msg)
                    continue
                log.info("PortfolioDailySnapshotWorker: Snapshot recorded for %s: %s", pid, msg)
            except Exception as exc:
                results[pid] = f"Error: {exc}"
                log.warning("PortfolioDailySnapshotWorker: Error snapshotting %s: %s", pid, exc)

        return results

    def sync_dividends_once_a_day(self) -> None:
        """Bring in new dividend rounds each morning; cash waits for the user to confirm them.

        A portfolio with a failed lookup is tried again at the next check, up to
        ``_MAX_DIVIDEND_ATTEMPTS`` times a day. What was saved before stays either way.
        """
        now = self._clock().astimezone(BANGKOK_TZ)
        if now.time() < _SNAPSHOT_FROM:
            return
        today_str = now.date().isoformat()
        self._dividend_attempts = {key: n for key, n in self._dividend_attempts.items() if key[1] == today_str}
        try:
            portfolio_ids = [p.id for p in self._service.list_portfolios()]
        except Exception as exc:
            log.warning("[DIVIDEND SYNC] | failed to list portfolios: %s | will retry", exc)
            return
        for pid in portfolio_ids:
            key = (pid, today_str)
            attempt = self._dividend_attempts.get(key, 0) + 1
            if attempt > _MAX_DIVIDEND_ATTEMPTS:
                continue
            try:
                problem = ", ".join(self._service.sync_dividends_from_history(portfolio_id=pid)["fetch_failed"])
            except Exception as exc:
                problem = str(exc) or type(exc).__name__
            self._dividend_attempts[key] = attempt if problem else _MAX_DIVIDEND_ATTEMPTS
            if problem:
                log.warning(
                    "[DIVIDEND SYNC] | %s | attempt %d/%d | failed: %s | earlier rounds kept",
                    pid, attempt, _MAX_DIVIDEND_ATTEMPTS, problem,
                )

    def refresh_statements_once_a_day(self) -> None:
        """Company statements behind thesis rules; pages only ever read the saved copy."""
        today_str = self._clock().astimezone(BANGKOK_TZ).date().isoformat()
        if self._refresh_statements is None or self._statements_day == today_str:
            return
        self._statements_day = today_str
        self._refresh_statements()

    def record_gold_price(self) -> None:
        """The price that gold on the net worth page follows; the last one of a day is kept for that day."""
        if self._record_gold_price is None:
            return
        try:
            self._record_gold_price()
        except Exception as exc:
            log.warning("[GOLD PRICE] | not recorded: %s | will retry at the next check", exc)

    @staticmethod
    def _covers_today(row: Mapping[str, Any], today_str: str) -> bool:
        """Whether a snapshot is today's and was not taken in the night, before the closing prices."""
        if row.get("Date") != today_str:
            return False
        cutoff = str(row.get("Cutoff_UTC") or "")
        if not cutoff:
            return True
        taken = datetime.fromisoformat(cutoff.replace("Z", "+00:00")).astimezone(BANGKOK_TZ)
        return taken.time() >= _SNAPSHOT_FROM

    def _prices_ready(self, portfolio_id: str, today_str: str) -> bool:
        """Fetch prices; true when all arrived, or when today's attempts are used up."""
        key = (portfolio_id, today_str)
        attempt = self._price_attempts.get(key, 0) + 1
        self._price_attempts[key] = attempt
        try:
            state = self._service.get_structured_portfolio_state(
                refresh_prices=True, fetch_fundamentals=True, portfolio_id=portfolio_id
            )
            failed = _failed_prices(state.price_refresh_info)
            problem = ", ".join(failed)
        except Exception as exc:
            problem = str(exc) or type(exc).__name__
        if not problem:
            return True
        last = attempt >= _MAX_PRICE_ATTEMPTS
        log.warning(
            "[SNAPSHOT PRICES] | %s | attempt %d/%d | missing: %s | %s",
            portfolio_id, attempt, _MAX_PRICE_ATTEMPTS, problem,
            "recording with previous prices" if last else "will retry",
        )
        return last

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="portfolio_daily_snapshot_worker")
        log.info("PortfolioDailySnapshotWorker started (check_interval=%.1fs)", self._interval)

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        log.info("PortfolioDailySnapshotWorker stopped")

    async def _loop(self) -> None:
        # Initial small delay to let server boot and settle
        await asyncio.sleep(3.0)
        while self._running:
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self.record_gold_price)
                # Run synchronous filesystem/portfolio work in threadpool executor
                await loop.run_in_executor(None, self.snapshot_all_portfolios, True, False)
                await loop.run_in_executor(None, self.sync_dividends_once_a_day)
                if self._rebuild_yearly_reports is not None:
                    await loop.run_in_executor(None, self._rebuild_yearly_reports)
                await loop.run_in_executor(None, self.refresh_statements_once_a_day)
                if self._compare_second_source is not None:
                    await loop.run_in_executor(None, self._compare_second_source)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("Error in PortfolioDailySnapshotWorker loop: %s", exc)

            try:
                await asyncio.sleep(self._interval)
            except asyncio.CancelledError:
                break
