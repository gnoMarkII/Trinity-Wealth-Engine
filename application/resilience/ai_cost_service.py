"""Use case: what the AI cost in a month, and how much of the user's monthly budget is gone."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable, List, Optional, Protocol

from core.ai_usage.prices import CHECKED_ON
from core.ai_usage.recorder import BANGKOK
from core.ai_usage.summary import MonthCosts
from core.logger import get_logger

log = get_logger(__name__)

NEAR_PCT, OVER_PCT = 80, 100
CHECK_PRICES_AFTER = timedelta(days=90)


class AiCostLogPort(Protocol):
    def months(self) -> List[str]:
        """Months that have notes, newest first."""

    def read(self, month: str) -> MonthCosts: ...


class AiBudgetPort(Protocol):
    def load(self) -> Optional[Decimal]: ...

    def save(self, usd: Optional[Decimal]) -> None: ...


@dataclass(frozen=True)
class BudgetUse:
    """Trials count too, because Google bills them as well."""

    usd: Optional[Decimal]
    spent_usd: Decimal
    used_pct: Optional[int]  # rounded down, so 100 means all of it is gone
    level: str  # none, ok, near or over


@dataclass(frozen=True)
class AiCostReport:
    costs: MonthCosts
    months: List[str]
    this_month: str
    counted_since: Optional[str]  # the first day with notes, when it is in this month
    budget: Optional[BudgetUse]  # only for the current month: older budgets are not kept
    thb_per_usd: Optional[Decimal]
    prices_checked_on: date
    prices_are_old: bool


def budget_use(usd: Optional[Decimal], spent: Decimal) -> BudgetUse:
    if usd is None:
        return BudgetUse(None, spent, None, "none")
    pct = int(spent * 100 / usd)
    return BudgetUse(usd, spent, pct, "over" if pct >= OVER_PCT else "near" if pct >= NEAR_PCT else "ok")


class AiCostService:
    def __init__(
        self,
        notes: AiCostLogPort,
        budget: AiBudgetPort,
        thb_per_usd: Callable[[], Optional[Decimal]],
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._notes, self._budget, self._thb_per_usd, self._now = notes, budget, thb_per_usd, now

    def _today(self) -> date:
        return self._now().astimezone(BANGKOK).date()

    def get(self, month: Optional[str] = None) -> AiCostReport:
        this_month = f"{self._today():%Y-%m}"
        costs = self._notes.read(month or this_month)
        noted = self._notes.months()
        first = noted[-1] if noted else None
        return AiCostReport(
            costs=costs,
            months=sorted({this_month, *noted}, reverse=True),
            this_month=this_month,
            counted_since=costs.by_day[0].name if first == costs.month and costs.by_day else None,
            budget=budget_use(self._budget.load(), costs.total.cost) if costs.month == this_month else None,
            thb_per_usd=self._rate(),
            prices_checked_on=CHECKED_ON,
            prices_are_old=self._today() - CHECKED_ON > CHECK_PRICES_AFTER,
        )

    def get_budget(self) -> BudgetUse:
        return budget_use(self._budget.load(), self._notes.read(f"{self._today():%Y-%m}").total.cost)

    def set_budget(self, usd: Optional[Decimal]) -> BudgetUse:
        if usd is not None and not (usd.is_finite() and usd > 0):
            raise ValueError("งบต้องมากกว่า 0")
        self._budget.save(usd)
        return self.get_budget()

    def _rate(self) -> Optional[Decimal]:
        """Baht are only a help for reading; without a rate the dollars are still right."""
        try:
            rate = self._thb_per_usd()
        except Exception as exc:
            log.warning("[AI_COST] | no exchange rate | %s", type(exc).__name__)
            return None
        return rate if rate is not None and rate.is_finite() and rate > 0 else None
