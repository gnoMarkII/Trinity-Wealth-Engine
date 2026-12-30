"""The one way to a company's data: every reader gets the same answer until it is too old."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import threading
from typing import Callable, DefaultDict, Dict, Optional, Tuple

from application.company_data.ports import CompanyDataUnavailableError, CompanySourcePort, CompanyStorePort
from core.company_data.models import CompanyAnswer, Part
from core.data_health import Outcome, reason_of, report

AFTER_FAILURE = timedelta(seconds=60)
UNKNOWN_NAME = "HTTP 404"

Key = Tuple[str, Part]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class CompanyDataService:
    def __init__(self, source: CompanySourcePort, store: CompanyStorePort, clock: Callable[[], datetime] = _now) -> None:
        self._source = source
        self._store = store
        self._clock = clock
        self._since: Optional[datetime] = None
        self._recent: Dict[Key, CompanyAnswer] = {}
        self._failed: Dict[Key, datetime] = {}
        self._locks: DefaultDict[Key, threading.Lock] = defaultdict(threading.Lock)
        self._guard = threading.Lock()

    def accept_only_from_now_on(self) -> None:
        """What was fetched before this moment is not used again, however recent it is."""
        self._since = self._clock()

    def get(self, symbol: str, part: Part) -> CompanyAnswer:
        """When the source gives nothing better, the last whole answer with `is_old` set; raises when there is none.

        Several readers at once ask the source only once.
        """
        key = (symbol, part)
        with self._guard:
            lock = self._locks[key]
        with lock:
            now = self._clock()
            known = self._recent.get(key)
            if known is None or not known.may_be_used(now, self._since):
                known = self._store.latest(symbol, part) or known  # another process may have asked since
            if known is None or not known.may_be_used(now, self._since):
                known = self._ask(key, now, known if self._since is None else None)
            if known.is_whole and not known.is_old:
                self._recent[key] = known
            return known

    def _ask(self, key: Key, now: datetime, kept: Optional[CompanyAnswer]) -> CompanyAnswer:
        failed_at = self._failed.get(key)
        if failed_at is not None and now - failed_at < AFTER_FAILURE:
            if kept is None:
                raise CompanyDataUnavailableError(f"cached failure for {key[0]}")
            return replace(kept, is_old=True)
        try:
            found = self._source.fetch(*key)
        except Exception as exc:
            self._failed[key] = now
            reason = reason_of(exc)
            if kept is not None:
                _note(key, Outcome.SAVED, reason)
                return replace(kept, is_old=True)
            if reason != UNKNOWN_NAME:
                _note(key, Outcome.FAILED, reason)
            raise
        self._failed.pop(key, None)
        answer = CompanyAnswer(*key, self._source.name, now, found.is_whole, found.content)
        self._store.save(answer)
        if found.is_whole:
            _note(key, Outcome.OK)
            return answer
        if found.is_known:
            _note(key, Outcome.HALF)
        elif kept is not None:
            _note(key, Outcome.SAVED, "no data")
        elif key[1] is not Part.PROFILE:  # else a name that someone typed, which says nothing about the source
            _note(key, Outcome.EMPTY)
        # Half an answer is newer but lacks figures, so a whole one is better while it is still good for a judgement
        return replace(kept, is_old=True) if kept is not None and kept.may_judge_price(now) else answer


def _note(key: Key, outcome: Outcome, reason: str = "") -> None:
    report("equity.quotes" if key[1] is Part.PROFILE else "equity.accounts_yahoo", outcome, key[0], reason)
