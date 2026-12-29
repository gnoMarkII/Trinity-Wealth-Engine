"""What the league tells the user outside its page: the words, and that the same trouble is told once a day."""
from __future__ import annotations

from datetime import date, datetime, time
import hashlib
import logging
from typing import Callable, Mapping, Optional, Protocol, Sequence

from application.arena.ports import ArenaStorePort, Contestant, Decision, Season
from core.arena.rules import month_of
from core.market_calendar import BANGKOK_TZ

log = logging.getLogger(__name__)

Notify = Callable[[str, str], None]
TITLE = "สนามแข่งพอร์ต: "
START_ON = date(2027, 1, 9)  # the day the user chose for the first season that counts
REMIND_DAYS = 3  # that weekend and the Monday after it
REMIND_FROM = time(9, 0)  # Thai time


class _Seasons(Protocol):
    def seasons(self) -> Sequence[Season]: ...


def day_in_words(day: date) -> str:
    return f"{day.day}/{day.month}/{day.year}"


def tell_troubles(store: ArenaStorePort, season: Season, now: datetime, troubles: Mapping[str, str], notify: Notify) -> None:
    """`troubles` is what to say by what it is about. A run every half hour meets the same trouble again."""
    today = now.astimezone(BANGKOK_TZ).date()
    for about, text in troubles.items():
        part = f"told-{hashlib.sha256(about.encode()).hexdigest()[:16]}"
        if store.add_request(season.id, today, part, {"at": now.isoformat(), "text": text}):
            notify(f"{TITLE}มีเรื่องติดขัด", f"{text} | ดูรายละเอียดในหน้าสนาม")


def opened_in_words(fill_on: date, players: Sequence[Contestant], decisions: Sequence[Decision]) -> str:
    kept = {d.contestant_id for d in decisions if d.status == "kept"}
    without = ", ".join(c.name for c in players if c.id in kept)
    return f"ผู้แข่งเลือกหุ้นแล้ว จะซื้อที่ราคาเปิดวันที่ {day_in_words(fill_on)}" + (f" | {without} ใช้พอร์ตเดิม" if without else "")


class StartReminder:
    """Tells the user once a day to start the season that counts, from the day that was chosen for it."""

    def __init__(self, store: _Seasons, notify: Notify, clock: Callable[[], datetime]) -> None:
        self._store = store
        self._notify = notify
        self._clock = clock
        self._told_on: Optional[date] = None

    def __call__(self) -> None:
        now = self._clock().astimezone(BANGKOK_TZ)
        today = now.date()
        if not 0 <= (today - START_ON).days < REMIND_DAYS or now.time() < REMIND_FROM or self._told_on == today:
            return
        if any(not s.practice and s.first_month >= month_of(START_ON) for s in self._store.seasons()):
            return
        self._told_on = today
        self._notify(f"{TITLE}ถึงวันเริ่มฤดูกาลจริงแล้ว", "เปิดหน้าสนามแล้วกด เริ่มฤดูกาลจริง")
