"""Adds up a month of AI use."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Iterable, Sequence

from core.ai_usage.prices import cost_of
from core.ai_usage.recorder import TRIAL, Use
from core.ai_usage.tasks import LABELS, OTHER


@dataclass
class Total:
    name: str
    calls: int = 0
    unpriced_calls: int = 0  # their cost is not in `real` or `trial`
    tokens_in: int = 0
    tokens_out: int = 0
    real: Decimal = Decimal(0)
    trial: Decimal = Decimal(0)

    @property
    def cost(self) -> Decimal:
        return self.real + self.trial

    def add(self, use: Use) -> None:
        cost = cost_of(use)
        self.calls += 1
        self.tokens_in += use.tokens_in or 0
        self.tokens_out += use.tokens_out or 0
        if cost is None:
            self.unpriced_calls += 1
        elif use.kind == TRIAL:
            self.trial += cost
        else:
            self.real += cost


@dataclass(frozen=True)
class MonthCosts:
    month: str
    total: Total
    by_task: Sequence[Total]
    by_model: Sequence[Total]
    by_day: Sequence[Total]
    unreadable_lines: int = 0


def _group(uses: Iterable[Use], name_of: Callable[[Use], str]) -> list[Total]:
    groups: dict[str, Total] = {}
    for use in uses:
        name = name_of(use)
        groups.setdefault(name, Total(name)).add(use)
    return list(groups.values())


def add_up(month: str, uses: Sequence[Use], unreadable_lines: int = 0) -> MonthCosts:
    total = Total(month)
    for use in uses:
        total.add(use)
    dearest = lambda t: (-t.cost, -t.calls, t.name)  # noqa: E731
    return MonthCosts(
        month, total,
        sorted(_group(uses, lambda use: LABELS.get(use.task, LABELS[OTHER])), key=dearest),
        sorted(_group(uses, lambda use: use.model), key=dearest),
        sorted(_group(uses, lambda use: use.day), key=lambda t: t.name),
        unreadable_lines,
    )
