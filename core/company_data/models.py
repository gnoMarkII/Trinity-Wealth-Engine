"""What an outside source said about one company, when it said so, and how long that may be used.

Architecture Layer: core/company_data/ (Pure Domain)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from functools import cached_property
import hashlib
import json
from typing import Any, Callable, Mapping, Optional
from zoneinfo import ZoneInfo

from core.market_calendar import BANGKOK_TZ, count_business_days_between

NEW_YORK = ZoneInfo("America/New_York")


class Part(str, Enum):
    """Each part is asked for and kept on its own."""

    PROFILE = "profile"  # name, business, share count, debt, and figures that move with the price
    STATEMENTS = "statements"  # years and quarters, with the currency of the accounts
    TRAILING = "trailing"  # the last four quarters as the source adds them up itself
    FILED = "filed"  # what the company filed at the SEC, asked for only where the usual source is late
    YEARS = "years"  # the margins of up to ten years, from the SEC too


MAX_AGE: Mapping[Part, timedelta] = {
    Part.PROFILE: timedelta(hours=6),
    Part.STATEMENTS: timedelta(hours=12),
    Part.TRAILING: timedelta(hours=12),
    Part.FILED: timedelta(hours=12),
    Part.YEARS: timedelta(days=30),
}
# When the source does not answer, older figures are shown with their day, but only for so long may they still say
# whether a stock is cheap or expensive.
TRADING_DAYS_TO_JUDGE_BY_PRICE = 1
TIME_TO_JUDGE_BY_ACCOUNTS = timedelta(days=7)
# Accounts change when the company files new ones, so those that have the newest quarter are kept. They are still asked
# for again after this time, because the source can correct a figure later.
MAX_AGE_WITH_THE_NEWEST_QUARTER: Mapping[Part, timedelta] = {
    Part.STATEMENTS: TIME_TO_JUDGE_BY_ACCOUNTS, Part.TRAILING: TIME_TO_JUDGE_BY_ACCOUNTS,
}


@dataclass(frozen=True)
class Fetched:
    content: Mapping[str, Any]  # only what JSON can hold
    is_whole: bool  # False when the source left out a part of its answer
    is_known: bool = True  # False when the source has nothing under this name


def to_text(content: Mapping[str, Any]) -> str:
    """One spelling for equal contents."""
    return json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class CompanyAnswer:
    symbol: str  # as the source writes it
    part: Part
    source: str
    fetched_at: datetime
    is_whole: bool
    content: Mapping[str, Any]
    is_old: bool = False  # the source was asked again and gave nothing better

    @cached_property
    def id(self) -> str:
        """The same for equal answers, so an analysis can name what it was made from."""
        said = "\n".join((self.source, self.symbol, self.part.value, to_text(self.content)))
        return hashlib.sha256(said.encode("utf-8")).hexdigest()[:16]

    @property
    def day(self) -> str:
        """The day it is from, as people here count days."""
        return self.fetched_at.astimezone(BANGKOK_TZ).date().isoformat()

    def may_judge_price(self, now: datetime) -> bool:
        if self.part is Part.PROFILE:  # holds figures that move with the price; the days are those of New York for every market
            days = (moment.astimezone(NEW_YORK).date() for moment in (self.fetched_at, now))
            return count_business_days_between(*days) <= TRADING_DAYS_TO_JUDGE_BY_PRICE
        return now - self.fetched_at <= TIME_TO_JUDGE_BY_ACCOUNTS

    def may_be_used(
        self, now: datetime, since: Optional[datetime] = None, has_the_newest_quarter: Callable[[], bool] = lambda: False,
    ) -> bool:
        """`has_the_newest_quarter` is asked only when the answer depends on it."""
        if not self.is_whole or since is not None and self.fetched_at < since:
            return False
        age = now - self.fetched_at
        return age < MAX_AGE[self.part] or (
            age < MAX_AGE_WITH_THE_NEWEST_QUARTER.get(self.part, timedelta(0)) and has_the_newest_quarter()
        )
