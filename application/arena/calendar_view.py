"""The league's month as a calendar: when rounds begin and end, and when the server has to be on for them."""
from __future__ import annotations

from calendar import monthrange
from datetime import date, timedelta
from typing import Any, Dict, Mapping, Optional, Sequence

from application.arena.ports import EventBatch, Round, Season
from core.arena.rules import first_session, last_session, month_after, month_of
from core.market_calendar import is_us_trading_day


def calendar_view(
    month: str,
    today: date,
    season: Optional[Season],
    rounds: Sequence[Round],
    champions: Mapping[int, Optional[str]],
    events: Sequence[EventBatch],
    next_round_on: Optional[date],
) -> Dict[str, Any]:
    """`champions` has an entry for every finished round. `next_round_on` is the next start of the season that is on, or
    of one that would be started now; None when the last round has begun."""
    is_active = season is not None and season.status == "active"
    left = season.rules.rounds - len(rounds) if is_active else None  # None: without a season there is no last round

    def planned(of: str) -> Optional[date]:
        """The first day of a round that has not begun."""
        if next_round_on is None:
            return None
        ahead = _months_between(month_of(next_round_on), of)
        if ahead < 0 or (left is not None and ahead >= left):
            return None
        return first_session(of) if ahead else next_round_on

    begun = {r.month: r for r in rounds}.get(month)
    starts_on, number = planned(month), None
    is_plan = starts_on is not None or begun is None
    if begun is not None and starts_on is None:
        starts_on, number = begun.fill_on, begun.number
    elif is_active and starts_on is not None and next_round_on is not None:
        number = len(rounds) + 1 + _months_between(month_of(next_round_on), month)
    broken_off = not is_plan and not is_active and number not in champions
    ends_on = None if starts_on is None or broken_off else last_session(month)

    # A round is prepared from the morning after the last session of the month before, Thai time.
    until = starts_on if is_plan else None
    since_next = last_session(month) + timedelta(days=1) if planned(month_after(month)) else None

    def keep_on(day: date) -> bool:
        return day >= today and ((until is not None and day <= until) or (since_next is not None and day >= since_next))

    headlines: Dict[date, int] = {}
    for day in (h.day for batch in events for h in batch.happenings):
        headlines[day] = headlines.get(day, 0) + 1
    days = []
    for n in range(1, monthrange(int(month[:4]), int(month[5:]))[1] + 1):
        day = date.fromisoformat(f"{month}-{n:02}")
        days.append({
            "day": day,
            "market_open": is_us_trading_day(day),
            "starts_round": day == starts_on,
            "ends_round": day == ends_on,
            "keep_on": keep_on(day),
            "events": headlines.get(day, 0),
        })
    return {
        "month": month,
        "today": today,
        "round_number": number,
        "is_plan": is_plan,
        "champion": champions.get(number) if number is not None else None,
        "days": days,
    }


def _months_between(earlier: str, later: str) -> int:
    return (int(later[:4]) - int(earlier[:4])) * 12 + int(later[5:]) - int(earlier[5:])
