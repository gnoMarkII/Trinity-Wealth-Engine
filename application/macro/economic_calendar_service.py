"""Use case: when the next important economic figures are announced."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from application.macro.ports import EconomicReleaseSourcePort, EconomicReleaseStorePort
from core.data_health import Outcome, reason_of, report
from core.logger import get_logger
from core.macro.economic_calendar import BANGKOK, RELEASE_KINDS, EconomicRelease

log = get_logger(__name__)

REFRESH_AFTER = timedelta(hours=24)
RETRY_AFTER = timedelta(hours=1)
DAYS_BACK = 62
DAYS_AHEAD = 400
YEARLY_WARNING = timedelta(days=45)


class EconomicCalendarService:
    """Reads each official schedule once a day and falls back to the last one that was read."""

    def __init__(
        self,
        sources: Sequence[EconomicReleaseSourcePort],
        store: EconomicReleaseStorePort,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._sources = list(sources)
        self._store = store
        self._now = now
        self._lock = threading.Lock()
        self._failed_at: Dict[str, datetime] = {}

    def get_calendar(self) -> Dict[str, Any]:
        now = self._now()
        today = now.astimezone(BANGKOK).date()
        with self._lock:
            with ThreadPoolExecutor(max_workers=max(1, len(self._sources))) as pool:
                read = list(pool.map(lambda source: self._read(source, now), self._sources))

        events: List[Dict[str, Any]] = []
        states: List[Dict[str, Any]] = []
        for source, (releases, fetched_at, status) in zip(self._sources, read):
            last_day = max((r.day for r in releases), default=None)
            if status == "current" and last_day is not None:
                if last_day < today:
                    status = "ended"
                elif source.is_yearly and last_day - today < YEARLY_WARNING:
                    status = "ending"
            states.append({
                "source_id": source.source_id,
                "name": source.name,
                "status": status,
                "fetched_at": fetched_at.isoformat() if fetched_at else None,
                "last_date": last_day.isoformat() if last_day else None,
            })
            for release in sorted(set(releases), key=lambda r: (r.day, r.kind)):
                thai_day, thai_time = release.in_bangkok()
                days_until = (thai_day - today).days
                if not -DAYS_BACK <= days_until <= DAYS_AHEAD:
                    continue
                kind = RELEASE_KINDS[release.kind]
                events.append({
                    "kind": release.kind,
                    "title": kind.title,
                    "why": kind.why,
                    "country": kind.country,
                    "importance": kind.importance,
                    "event_date": thai_day.isoformat(),
                    "event_time": thai_time.strftime("%H:%M") if thai_time else None,
                    "local_date": release.day.isoformat(),
                    "days_until": days_until,
                    "may_move": source.is_yearly,
                    "source_name": kind.source_name,
                    "source_url": kind.source_url,
                })
        events.sort(key=lambda e: (e["event_date"], e["event_time"] or "", e["kind"]))
        return {"generated_at": now.isoformat(), "events": events, "sources": states}

    def _read(
        self, source: EconomicReleaseSourcePort, now: datetime
    ) -> Tuple[List[EconomicRelease], Optional[datetime], str]:
        saved = None if source.is_yearly else self._store.load(source.source_id)
        if saved is not None and now - saved[0] < REFRESH_AFTER:
            return saved[1], saved[0], "current"
        failed_at = self._failed_at.get(source.source_id)
        if failed_at is None or now - failed_at >= RETRY_AFTER:
            try:
                releases = source.fetch()
                if not releases:
                    raise ValueError("the schedule has no dates")
                self._failed_at.pop(source.source_id, None)
                report("calendar.economic", Outcome.OK, source.name)
                if not source.is_yearly:
                    self._save(source.source_id, now, releases)
                return releases, now, "current"
            except Exception as exc:
                self._failed_at[source.source_id] = now
                report("calendar.economic", Outcome.SAVED if saved else Outcome.FAILED, source.name, reason_of(exc))
                log.warning("[ECON_CALENDAR] | %s unreadable (%s) | using the saved schedule", source.source_id, exc)
        if saved is not None:
            return saved[1], saved[0], "saved"
        return [], None, "missing"

    def _save(self, source_id: str, now: datetime, releases: List[EconomicRelease]) -> None:
        try:
            self._store.save(source_id, now, releases)
        except Exception as exc:
            log.warning("[ECON_CALENDAR] | %s not saved (%s) | still shown", source_id, exc)
