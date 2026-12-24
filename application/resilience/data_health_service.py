"""Use case: which outside sources are answering, what is missing, and how the last weeks went."""
from __future__ import annotations

import threading
from collections import deque
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Deque, Dict, List, Mapping, Protocol, Sequence

from core.data_health.datasets import DATASETS, PAGES
from core.data_health.state import Outcome, Report, SourceState
from core.logger import get_logger
from core.market_calendar import BANGKOK_TZ

log = get_logger(__name__)

KEEP_DAYS = 180
SHOW_DAYS = 30
SAVE_AFTER_SECONDS = 5.0
MAX_WAITING = 5000
# Problems first, then what has no answer yet, then what works.
_ORDER = ("failed", "saved", "partial", "idle", "unknown", "ok", "unchecked")


class DataHealthStorePort(Protocol):
    def add(self, reports: Sequence[Report], day_of: Callable[[Report], date], keep_from: date) -> None:
        """Apply the reports to the stored states and daily totals in one transaction, dropping older totals."""

    def load_states(self) -> Dict[str, SourceState]: ...

    def load_daily(self, since: date) -> Dict[str, Dict[str, Dict[str, int]]]:
        """dataset -> day -> outcome -> how many times."""


def _start_timer(seconds: float, work: Callable[[], None]) -> None:
    timer = threading.Timer(seconds, work)
    timer.daemon = True
    timer.start()


class DataHealthService:
    def __init__(
        self,
        store: DataHealthStorePort,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        later: Callable[[float, Callable[[], None]], None] = _start_timer,
    ) -> None:
        self._store = store
        self._now = now
        self._later = later
        self._lock = threading.Lock()
        self._saving = threading.Lock()
        self._waiting: Deque[Report] = deque(maxlen=MAX_WAITING)
        self._scheduled = False

    def note(self, report: Report) -> None:
        """Remember an answer; it is stored a few seconds later, outside whatever the caller has locked."""
        with self._lock:
            self._waiting.append(report)
            if self._scheduled:
                return
            self._scheduled = True
        self._later(SAVE_AFTER_SECONDS, self.save)

    def save(self) -> None:
        with self._saving:
            with self._lock:
                reports = list(self._waiting)
                self._waiting.clear()
                self._scheduled = False
            if not reports:
                return
            keep_from = self._today() - timedelta(days=KEEP_DAYS)
            try:
                self._store.add(reports, lambda r: r.at.astimezone(BANGKOK_TZ).date(), keep_from)
            except Exception as exc:
                log.warning("[DATA_HEALTH] | %d reports not stored | %s", len(reports), type(exc).__name__)
                with self._lock:
                    self._waiting.extendleft(reversed(reports[-(MAX_WAITING - len(self._waiting)):]))

    def _today(self) -> date:
        return self._now().astimezone(BANGKOK_TZ).date()

    def count_problems(self) -> int:
        now = self._now()
        return sum(
            DATASETS[name].checked and state.needs_attention(now, DATASETS[name].max_age, DATASETS[name].owned)
            for name, state in self._store.load_states().items()
            if name in DATASETS
        )

    def get_component_status(self, dataset: str) -> str:
        """For the plain health check: ok, degraded, unavailable or unknown."""
        state = self._store.load_states().get(dataset, SourceState())
        status = state.status(self._now(), DATASETS[dataset].max_age)
        return {"ok": "ok", "failed": "unavailable", "saved": "degraded", "partial": "degraded"}.get(status, "unknown")

    def get_overview(self) -> Dict[str, Any]:
        self.save()
        now, today = self._now(), self._today()
        first = today - timedelta(days=SHOW_DAYS - 1)
        states, daily = self._store.load_states(), self._store.load_daily(first)
        days = [(first + timedelta(days=n)).isoformat() for n in range(SHOW_DAYS)]
        sources = [self._source(name, states.get(name, SourceState()), daily.get(name, {}), days, now) for name in DATASETS]
        sources.sort(key=lambda s: (not s["needs_attention"], _ORDER.index(s["status"])))
        return {
            "generated_at": now.isoformat(),
            "problem_count": sum(s["needs_attention"] for s in sources),
            "pages": [{"id": key, "name": name} for key, name in PAGES.items()],
            "sources": sources,
        }

    @staticmethod
    def _source(
        name: str, state: SourceState, daily: Mapping[str, Mapping[str, int]], days: List[str], now: datetime
    ) -> Dict[str, Any]:
        about = DATASETS[name]
        problems = state.current_problems(now) if about.checked else {}
        return {
            "id": name,
            "name": about.name,
            "provider": about.provider,
            "pages": list(about.pages),
            "impact": about.impact,
            "called": about.called,
            "status": state.status(now, about.max_age) if about.checked else "unchecked",
            "needs_attention": about.checked and state.needs_attention(now, about.max_age, about.owned),
            "last_ok_at": state.last_ok_at.isoformat() if state.last_ok_at else None,
            "last_report_at": state.last_report_at.isoformat() if state.last_report_at else None,
            "problems": [
                {"item": item, "outcome": p.outcome.value, "reason": p.reason, "since": p.since.isoformat(), "times": p.times}
                for item, p in sorted(problems.items(), key=lambda pair: pair[1].at, reverse=True)
            ],
            "history": [
                {"day": day, **{o.value: daily.get(day, {}).get(o.value, 0) for o in Outcome}} for day in days
            ],
        }
