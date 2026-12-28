"""What is complete, old or missing before the contestants decide, so that the user can see to it first.

A round is looked at twice, because what is frozen can never be changed: before anybody is asked, and when the full data
of the stocks on the lists has been fetched. What is lacking holds the round until the user lets it go on or it gets late.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from application.arena.packet_builder import MACRO_SERIES, SECTOR_OF_FUND
from application.arena.ports import AiNotReadyError

START, STOCKS = "start", "stocks"  # the two looks
SEE_TO_IT_BEFORE = timedelta(hours=2)  # orders close; then a round goes on with what there is
SECTORS_MAX_AGE = 10  # days; the week before is the latest until a week is over
ECONOMY = frozenset({"economy", "numbers", "sectors"})  # made anew together

CHECK, GO_ON, AGAIN = "ready-check-", "ready-go-", "ready-again-"  # how the parts are named that are kept

WITHOUT = "without-"  # parts of what an event was answered without: without-<number>-late, then -final

Item = Dict[str, Any]
_NAMES = {"economy": "รายงานเศรษฐกิจ", "numbers": "ตัวเลขเศรษฐกิจ", "sectors": "กลุ่มหุ้น", "calendar": "ปฏิทินเศรษฐกิจ"}


class DataNotReadyError(AiNotReadyError):
    """The round waits for the user."""

    def __init__(self, message: str, is_new: bool) -> None:
        super().__init__(message)
        self.is_new = is_new


def item(
    what: str, state: str = "ready", on: Optional[date] = None, have: Optional[int] = None, of: Optional[int] = None,
    names: Sequence[str] = (), thin: Sequence[str] = (),
) -> Item:
    """`state` is ready, old, partial or missing; `names` are lacking altogether, `thin` ones came with many gaps."""
    return {
        "what": what, "state": state, "on": on.isoformat() if on else None, "have": have, "of": of,
        "names": list(names), "thin": list(thin),
    }


def economy_items(macro: Mapping[str, Any], written: Optional[date], today: date) -> List[Item]:
    report, sectors = macro["report"], macro["sectors"]
    wanted = [name for name, _ in MACRO_SERIES.values()]
    absent = [name for name in wanted if name not in macro["numbers"]]
    found = [
        item("economy", "missing" if report is None else "ready" if written == today else "old", written),
        item("numbers", _state(len(wanted) - len(absent), len(wanted)), have=len(wanted) - len(absent), of=len(wanted), names=absent),
    ]
    if sectors is None:
        found.append(item("sectors", "missing"))
    else:
        day, have, of = date.fromisoformat(sectors["date"]), len(sectors["against_sp500"]), len(SECTOR_OF_FUND)
        is_old = (today - day).days > SECTORS_MAX_AGE
        found.append(item("sectors", "old" if is_old else _state(have, of), day, have, of))
    found.append(item("calendar", "ready" if macro["events"] else "missing", have=len(macro["events"])))
    return found


def stocks_item(wanted: Sequence[str], missing: Sequence[str], thin: Sequence[str]) -> Item:
    """Gaps alone hold nothing up: they were asked for again, and some companies just do not publish more."""
    have = len(wanted) - len(missing)
    return item("stocks", _state(have, len(wanted)), have=have, of=len(wanted), names=sorted(missing), thin=sorted(thin))


def _state(have: int, of: int) -> str:
    return "ready" if have == of else "partial" if have else "missing"


def is_lacking(items: Sequence[Mapping[str, Any]]) -> bool:
    return any(i["state"] != "ready" for i in items)


def only_lacking(items: Sequence[Item]) -> List[Item]:
    return [i for i in items if i["state"] != "ready"]


def in_words(items: Sequence[Mapping[str, Any]]) -> str:
    """For a notice, such as "ข้อมูลหุ้น ABC, XYZ · รายงานเศรษฐกิจ"."""
    return " · ".join(
        f"ข้อมูลหุ้น {', '.join(i['names'][:5])}{' และอื่น ๆ' if len(i['names']) > 5 else ''}" if i["what"] == "stocks" else _NAMES[i["what"]]
        for i in items
    )


def event_lacking(kept: Mapping[str, Any], number: int) -> Dict[str, Any]:
    """For the page. While its data is still being tried for, `data_pending` is true."""
    late, final = (kept.get(f"{WITHOUT}{number}-{name}") for name in ("late", "final"))
    return {"lacking": (final or late or {"items": []})["items"], "data_pending": final is None and late is not None}


def stamp(now: datetime) -> str:
    return now.astimezone(timezone.utc).isoformat()


def may_go_on(items: Sequence[Mapping[str, Any]]) -> bool:
    """Without a stock list there is nothing to choose from."""
    return not any(i["what"] == "list" and i["state"] == "missing" for i in items)


def latest_checks(kept: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    """The last of each look, the first look first. `kept` is in the order it was saved."""
    found = {payload["step"]: payload for name, payload in kept.items() if name.startswith(CHECK)}
    return [found[step] for step in (START, STOCKS) if step in found]


def last_request(kept: Mapping[str, Any]) -> str:
    return max((p["at"] for name, p in kept.items() if name.startswith((GO_ON, AGAIN))), default="")


def lacking(kept: Mapping[str, Any]) -> List[Item]:
    """What the contestants had to do without."""
    return only_lacking([i for check in latest_checks(kept) for i in check["items"]])


def readiness_view(kept: Mapping[str, Any], closes: datetime, now: datetime) -> Optional[Dict[str, Any]]:
    checks = latest_checks(kept)
    if not checks:
        return None
    last, until = checks[-1], closes - SEE_TO_IT_BEFORE
    return {
        "step": last["step"],
        "checked_at": last["at"],
        "items": [i for check in checks for i in check["items"]],
        "waiting": last["holds"] and now < until and GO_ON + last["step"] not in kept,
        "waits_until": until,
        "can_go_on": may_go_on(last["items"]),
        "asked": last_request(kept) > last["at"],
    }
