"""How the revenue of a company becomes its profit, from the add-up tree it files with its income statement.

Figures are never picked by name alone: "cost of products sold" can leave out the largest cost of a company. Only the
company's own tree says what is taken from what, and every stage has to follow from the one before it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import AbstractSet, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

REVENUE = frozenset({
    "Revenues", "Revenue", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenueFromContractsWithCustomers", "RevenuesNetOfInterestExpense",
    "RegulatedAndUnregulatedOperatingRevenue",
})
TOTAL_REVENUE = frozenset({"Revenues", "Revenue"})
ALMOST_ALL = Decimal("0.95")  # contracts with customers can be a little more than the revenue after hedges and rebates
# Names of sales for a company without a tag for its whole revenue, and what begins the same way but is no sale
SALES = "RevenueFrom"
NO_SALES = frozenset({"RevenueFromInterest", "RevenueFromDividends", "RevenueFromRoyalties", "RevenueFromGovernmentGrants"})
# Together they are the revenue of a bank
BANK_REVENUE = ("InterestIncomeExpenseNet", "NoninterestIncome")
# What a reader calls the net profit, the best name first
NET = ("NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss")
STAGE_OF = {
    "GrossProfit": "gross",
    "OperatingIncomeLoss": "operating", "ProfitLossFromOperatingActivities": "operating",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": "pretax",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments": "pretax",
    "ProfitLossBeforeTax": "pretax",
}
KIND_OF = {
    "CostOfRevenue": "cost", "CostOfGoodsAndServicesSold": "cost", "CostOfSales": "cost",
    "ResearchAndDevelopmentExpense": "research", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost": "research",
    "SellingGeneralAndAdministrativeExpense": "selling_admin",
    "SellingAndMarketingExpense": "selling", "SalesAndMarketingExpense": "selling", "SellingExpense": "selling", "MarketingExpense": "selling",
    "GeneralAndAdministrativeExpense": "admin",
    "DepreciationAndAmortization": "depreciation", "DepreciationDepletionAndAmortization": "depreciation",
    "IncomeTaxExpenseBenefit": "tax", "IncomeTaxExpenseContinuingOperations": "tax",
    "InterestExpense": "interest", "InterestAndDebtExpense": "interest", "InterestExpenseNonoperating": "interest", "InterestExpenseDebt": "interest", "FinanceCosts": "interest",
    "NetIncomeLossAttributableToNoncontrollingInterest": "minority",
    "NonoperatingIncomeExpense": "other", "OtherNonoperatingIncomeExpense": "other", "NonOperatingIncomeExpenseNet": "other",
    "InvestmentIncomeInterest": "interest_income",
}
MOST_ITEMS = 8  # named in one stage
SMALLEST_ITEM = Decimal("0.01")  # of revenue; what is less is too thin to draw
MATTERS = Decimal("0.1")  # of the profit it leads to; such a line is named however thin it is
STAGE_GAP = Decimal("0.01")  # of revenue, what a stage may lack before the statement is not used
LARGEST_CHANGE = Decimal(1000)  # percent; beyond it the year before was next to nothing
SPLIT_GAP = Decimal("0.03")  # of a total, what its parts may lack before it stays whole


@dataclass(frozen=True)
class Line:
    """A line of the statement with the lines it is made of. `sign` says how it counts in the line above it."""

    tag: str
    label: str
    amount: Optional[Decimal]
    before: Optional[Decimal] = None  # a year earlier
    sign: int = 1
    parts: Tuple["Line", ...] = ()


@dataclass(frozen=True)
class FlowItem:
    kind: Optional[str]  # of KIND_OF, "rest" for what is not named, or nothing for a line known only by its label
    label: str
    amount: Decimal  # negative when it is taken away
    change_pct: Optional[Decimal] = None


@dataclass(frozen=True)
class FlowStage:
    """`amount` is the stage before it plus all `items`."""

    kind: str  # "gross", "operating" or "net"; "pretax" for a company without an operating profit
    amount: Decimal
    change_pct: Optional[Decimal]
    items: Tuple[FlowItem, ...]


@dataclass(frozen=True)
class IncomeFlow:
    currency: str
    year_end: str
    revenue: Decimal
    revenue_change_pct: Optional[Decimal]
    stages: Tuple[FlowStage, ...]


class YearlyReport(NamedTuple):
    parts: Mapping[str, Decimal]  # percent of revenue by "<kind>_pct.<name>"
    year_end: str
    flow: Optional[IncomeFlow] = None
    parts_of: Optional[Decimal] = None  # the revenue that was split, which some companies report without a part of it


def income_flow(
    trees: Sequence[Line], revenue: Decimal, currency: str, year_end: str, own_profit: Optional[Line] = None,
) -> Optional[IncomeFlow]:
    """`revenue` is that of the whole company, or 0 when no line has that name. `own_profit` is that of its shareholders, for a
    statement whose tree ends at the profit they share with the other owners of its subsidiaries. Nothing when no tree leads from the revenue to the net profit."""
    # Some file the way down to the profit before tax and the way from there as two trees
    tops: Dict[str, Line] = {}
    # A note may split the same profit by country, so one with the revenue goes first
    for tree in sorted(trees, key=lambda t: not any(way[-1].tag in REVENUE for way in _wide(t))):
        if tree.parts and (tree.tag in STAGE_OF or tree.tag in NET):
            tops.setdefault(tree.tag, tree)
    joined = [_joined(tree, tops) for tree in trees]

    def best(lines: Sequence[Line], amount: Decimal) -> Optional[IncomeFlow]:
        if amount <= 0:
            return None
        flows = (
            next((flow for path in _paths(tree, amount) if (flow := _flow(_with_owners(path, own_profit), currency, year_end))), None)
            for tree in lines
        )
        # The same statement may be filed in several cuts
        return max((flow for flow in flows if flow), key=lambda flow: len(flow.stages), default=None)

    banks = [bank for tree in joined if (bank := _as_bank(tree))]
    of_bank = max((_revenue_of(bank) for bank in banks), default=Decimal(0))
    # What a bank calls its revenue from customers can be its fees only
    found = best(joined, revenue) if revenue * 2 > of_bank else None
    if found or revenue > 0 and not banks:
        return found
    lines = banks or [sales for tree in joined if (sales := _as_sales(tree))]
    return best(lines, max((_revenue_of(tree) for tree in lines), default=Decimal(0)))


def _revenue_of(tree: Line) -> Decimal:
    return max((way[-1].amount or Decimal(0) for way in _wide(tree) if way[-1].tag == "Revenues"), default=Decimal(0))


def _with_revenue(line: Line, sales: Sequence[Line], others: Sequence[Line]) -> Line:
    """`line` made of one revenue, which is all of `sales`, and of `others`."""
    amount, before = sum((s.amount for s in sales if s.amount is not None), Decimal(0)), None
    if all(s.before is not None for s in sales):
        before = sum((s.before for s in sales if s.before is not None), Decimal(0))
    return replace(line, parts=(Line("Revenues", "", amount, before, 1, tuple(sales)), *others))


def _as_bank(line: Line) -> Optional[Line]:
    """The same tree with a line for the revenue of a bank, which often has no name for it. Nothing for a tree that is
    not of a bank, or that has such a line already."""
    lines = [way[-1] for way in _wide(line)]
    if any(one.tag in REVENUE and (one.amount or 0) >= sum((_amount(lines, tag) for tag in BANK_REVENUE), Decimal(0)) * ALMOST_ALL for one in lines):
        return None
    if any(_amount(lines, tag) == 0 for tag in BANK_REVENUE):
        return None
    for i, part in enumerate(line.parts):
        if (inside := _as_bank(part)) is not None:
            return replace(line, parts=(*line.parts[:i], inside, *line.parts[i + 1:]))

    def apart(parts: Sequence[Line]) -> List[Line]:
        """The interest often comes after losses on loans were taken off it."""
        return [one for part in parts for one in (
            apart(part.parts) if part.tag not in BANK_REVENUE and part.sign > 0 and any(way[-1].tag in BANK_REVENUE for way in _wide(part)) else [part]
        )]

    parts = apart(line.parts)
    sales = [part for part in parts if part.tag in BANK_REVENUE and part.sign > 0]
    if len(sales) != len(BANK_REVENUE):
        return None
    return _with_revenue(line, sales, [part for part in parts if part not in sales])


def _amount(lines: Sequence[Line], tag: str) -> Decimal:
    return next((line.amount for line in lines if line.tag == tag and line.amount is not None), Decimal(0))


def _as_sales(line: Line) -> Optional[Line]:
    """The same tree with a line for all kinds of sales, for a company that has a line for each of them only."""
    if STAGE_OF.get(line.tag) in ("gross", "operating"):
        sales = [p for p in line.parts if p.tag.startswith(SALES) and p.tag not in NO_SALES and p.sign > 0 and p.amount is not None]
        if sales:
            return _with_revenue(line, sales, [part for part in line.parts if part not in sales])
    for i, part in enumerate(line.parts):
        if (inside := _as_sales(part)) is not None:
            return replace(line, parts=(*line.parts[:i], inside, *line.parts[i + 1:]))
    return None


def _wide(root: Line) -> Iterator[Tuple[Line, ...]]:
    """Every line below `root` with the way to it, the nearest first."""
    todo = deque([(root,)])
    while todo:
        way = todo.popleft()
        yield way
        todo.extend((*way, part) for part in way[-1].parts)


def _joined(line: Line, tops: Mapping[str, Line], above: AbstractSet[str] = frozenset()) -> Line:
    if not line.parts and line.tag in tops and line.tag not in above:
        line = replace(line, parts=tops[line.tag].parts)
    return replace(line, parts=tuple(_joined(part, tops, above | {line.tag}) for part in line.parts))


def _with_owners(path: Tuple[Line, ...], own: Optional[Line]) -> Tuple[Line, ...]:
    """What the shareholders do not get belongs to others. It is worked out, because companies split it over many lines."""
    whole = path[0]
    if whole.tag != "ProfitLoss" or whole.amount is None or own is None or own.amount is None or own.amount == whole.amount:
        return path
    before = None if whole.before is None or own.before is None else whole.before - own.before
    others = Line("NetIncomeLossAttributableToNoncontrollingInterest", "", whole.amount - own.amount, before, -1)
    profit = replace(whole, sign=1)
    return (replace(own, parts=(profit, others)), profit, *path[1:])


def _paths(tree: Line, revenue: Decimal) -> Iterator[Tuple[Line, ...]]:
    """From each net profit down to the revenue, the best name first."""
    lines = [way[-1] for way in _wide(tree)]
    for net in sorted((line for line in lines if line.tag in NET and line.amount is not None), key=lambda line: NET.index(line.tag)):
        ways = list(_wide(net))
        path = next((way for way in ways if way[-1].amount == revenue and (way[-1].tag in REVENUE or way[-1].tag.startswith(SALES))), None)
        path = path or next((way for way in ways if way[-1].tag in TOTAL_REVENUE and ALMOST_ALL * revenue <= (way[-1].amount or 0) <= revenue), None)
        if path:
            yield path


def _flow(path: Tuple[Line, ...], currency: str, year_end: str) -> Optional[IncomeFlow]:
    revenue = path[-1]
    if revenue.amount is None or any(line.sign < 0 for line in path[1:]):
        return None
    stages: List[FlowStage] = []
    amount = revenue.amount
    waiting: List[Line] = []
    for i in range(len(path) - 2, -1, -1):
        here, below = path[i], path[i + 1]
        waiting += [line for part in here.parts if part is not below for line in _opened(part)]
        kind = "net" if i == 0 else STAGE_OF.get(here.tag)
        if kind is None or here.amount is None or _is_told(kind, stages):
            continue  # what it is made of goes to the next stage
        items = _items(waiting, here.amount - amount, revenue.amount, abs(here.amount))
        if items is None:
            return None
        stages.append(FlowStage(kind, here.amount, _change(here.amount, here.before), items))
        amount, waiting = here.amount, []
    return IncomeFlow(currency, year_end, revenue.amount, _change(revenue.amount, revenue.before), tuple(stages))


def margin_pct(profit: Decimal, revenue: Decimal) -> Decimal:
    return (profit / revenue * 100).quantize(Decimal("0.1"))


def _is_told(kind: str, stages: Sequence[FlowStage]) -> bool:
    known = {stage.kind for stage in stages}
    return kind in known or kind == "pretax" and "operating" in known


def _opened(line: Line, sign: int = 1) -> List[Line]:
    """A total of several expenses as those expenses, when they add up to it."""
    sign *= line.sign
    whole = [Line(line.tag, line.label, line.amount, line.before, sign)]
    known = [part for part in line.parts if part.amount is not None]
    if line.tag in KIND_OF or len(known) < 2:
        return whole
    if line.amount is None:
        return [one for part in known for one in _opened(part, sign)]
    if sign > 0:
        return whole
    gap = line.amount - sum((part.sign * part.amount for part in known if part.amount is not None), Decimal(0))
    if abs(gap) > abs(line.amount) * SPLIT_GAP:
        return whole
    lacking = [Line("", "", gap, None, sign)] if gap else []
    return [one for part in known for one in _opened(part, sign)] + lacking


def _items(lines: Sequence[Line], step: Decimal, revenue: Decimal, profit: Decimal) -> Optional[Tuple[FlowItem, ...]]:
    """The largest lines, and one for all the others, so that together they are exactly `step`."""
    counted = [(line, line.sign * line.amount) for line in lines if line.amount]
    if abs(step - sum((amount for _, amount in counted), Decimal(0))) > revenue * STAGE_GAP:
        return None
    named = [
        (line, amount) for line, amount in sorted(counted, key=lambda c: -abs(c[1]))
        if line.tag and abs(amount) >= min(revenue * SMALLEST_ITEM, profit * MATTERS) or KIND_OF.get(line.tag) == "tax"
    ][:MOST_ITEMS]
    items = []
    for line, amount in named:
        # Compared as sizes; one that turned from a cost into an income has no percentage
        way = 1 if amount > 0 else -1
        before = None if line.before is None else line.before * line.sign * way
        items.append(FlowItem(KIND_OF.get(line.tag), line.label, amount, _change(abs(amount), before)))
    rest = step - sum((amount for _, amount in named), Decimal(0))
    if rest:
        items.append(FlowItem("rest", "", rest))
    return tuple(items)


def _change(amount: Decimal, before: Optional[Decimal]) -> Optional[Decimal]:
    """Says nothing when either year is a loss, because a percentage of it would mislead."""
    if before is None or before <= 0 or amount < 0:
        return None
    change = (amount - before) / before * 100
    return change.quantize(Decimal("0.1")) if change <= LARGEST_CHANGE else None
