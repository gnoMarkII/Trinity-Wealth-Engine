"""How single answers of a source add up to the status people see."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, Mapping, Optional


class Outcome(str, Enum):
    OK = "ok"
    EMPTY = "empty"  # the source answered but has nothing for this item, such as accounts of an ETF
    SAVED = "saved"  # the source failed and older data is shown instead
    HALF = "half"  # arrived without a part of it, which readers show as missing
    SUSPECT = "suspect"  # arrived, but looks wrong
    FAILED = "failed"


# One symbol may be at fault by itself; several different ones, or one again and again, point at the source.
ITEMS_FOR_OUTAGE = 3
EMPTY_FOR_OUTAGE = 5
STUCK_AFTER = timedelta(days=1)
# Something did arrive, so these do not show that the source is down.
ARRIVED = (Outcome.HALF, Outcome.SUSPECT)
# An accepted price becomes the new normal at the next refresh, so its warning has to stay on its own.
KEEP_SUSPECT = timedelta(days=3)
FORGET_AFTER = timedelta(days=7)
# A failure that recovers soon is only counted in the history; it warns when it repeats or lasts.
WARN_AFTER = timedelta(hours=1)
MAX_ITEMS = 50


@dataclass(frozen=True)
class Report:
    dataset: str
    outcome: Outcome
    at: datetime
    item: str = ""  # a symbol or series; empty when the answer covers the whole dataset
    reason: str = ""


@dataclass(frozen=True)
class Problem:
    outcome: Outcome
    reason: str
    since: datetime
    at: datetime
    times: int = 1

    def is_lasting(self, now: datetime) -> bool:
        return self.outcome is Outcome.SUSPECT or self.times > 1 or now - self.since >= WARN_AFTER


@dataclass
class SourceState:
    last_report_at: Optional[datetime] = None
    last_ok_at: Optional[datetime] = None
    empty_in_row: int = 0
    problems: Dict[str, Problem] = field(default_factory=dict)

    def apply(self, r: Report) -> None:
        self.last_report_at = r.at
        if r.outcome is Outcome.EMPTY:
            self.empty_in_row += 1
            return
        if r.outcome in (Outcome.OK, *ARRIVED):
            self.last_ok_at = r.at
            self.empty_in_row = 0
        known = self.problems.get(r.item)
        if r.outcome is Outcome.OK:
            if known and not (known.outcome is Outcome.SUSPECT and r.at - known.at < KEEP_SUSPECT):
                del self.problems[r.item]
            return
        self.problems[r.item] = Problem(
            r.outcome, r.reason, known.since if known else r.at, r.at, known.times + 1 if known else 1
        )
        while len(self.problems) > MAX_ITEMS:
            del self.problems[min(self.problems, key=lambda item: self.problems[item].at)]

    def current_problems(self, now: datetime) -> Dict[str, Problem]:
        return {item: p for item, p in self.problems.items() if now - p.at < FORGET_AFTER}

    def status(self, now: datetime, max_age: timedelta) -> str:
        """unknown, ok, idle (not asked lately), partial, saved or failed."""
        if self.last_report_at is None:
            return "unknown"
        problems = self.current_problems(now)
        whole = problems.get("")
        if whole and whole.outcome not in ARRIVED:
            return whole.outcome.value
        failing = [p for p in problems.values() if p.outcome not in ARRIVED]
        since_ok = [p for p in failing if self.last_ok_at is None or p.at > self.last_ok_at]
        stuck = self.last_ok_at is None or now - self.last_ok_at > STUCK_AFTER
        repeated = sum(p.times for p in since_ok) >= ITEMS_FOR_OUTAGE
        if self.empty_in_row >= EMPTY_FOR_OUTAGE or len(since_ok) >= ITEMS_FOR_OUTAGE or (repeated and stuck):
            return "failed"
        if problems:
            return "partial"
        if self.last_ok_at is None or now - self.last_ok_at > max_age:
            return "idle"
        return "ok"

    def needs_attention(self, now: datetime, max_age: timedelta, owned: bool) -> bool:
        """Whether to warn in the menu. `owned`: a single missing item matters."""
        status = self.status(now, max_age)
        if status not in ("failed", "saved") and not (status == "partial" and owned):
            return False
        problems = self.current_problems(now)
        return not problems or any(p.is_lasting(now) for p in problems.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "last_report_at": self.last_report_at.isoformat() if self.last_report_at else None,
            "last_ok_at": self.last_ok_at.isoformat() if self.last_ok_at else None,
            "empty_in_row": self.empty_in_row,
            "problems": {
                item: {"outcome": p.outcome.value, "reason": p.reason, "since": p.since.isoformat(),
                       "at": p.at.isoformat(), "times": p.times}
                for item, p in self.problems.items()
            },
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SourceState":
        def when(value: Optional[str]) -> Optional[datetime]:
            return datetime.fromisoformat(value) if value else None

        return cls(
            last_report_at=when(raw.get("last_report_at")),
            last_ok_at=when(raw.get("last_ok_at")),
            empty_in_row=int(raw.get("empty_in_row", 0)),
            problems={
                item: Problem(
                    Outcome(p["outcome"]), p["reason"], datetime.fromisoformat(p["since"]),
                    datetime.fromisoformat(p["at"]), p["times"],
                )
                for item, p in raw.get("problems", {}).items()
            },
        )
