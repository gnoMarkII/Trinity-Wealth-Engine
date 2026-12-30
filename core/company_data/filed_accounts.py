"""The last four quarters as the company filed them, for the days when the usual source does not have the newest quarter yet.

Architecture Layer: core/company_data/ (Pure Domain)

Companies file one line under different names, and a source can define a line in its own way. So for each line the name
counts under which the filed amounts were the same as the usual source's in the periods that both have. One line without
such a name, and none of the filed figures are used: a period never holds figures of two sources.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from core.company_data.four_quarters import AccountsPeriod
from core.equity_analytics.filed_facts import (
    CAPITAL_EXPENDITURE, NET_INCOME, OPERATING_CASH_FLOW, OPERATING_PROFIT, SAME_DAY, TOTAL_REVENUE,
    FiledAmount, FourQuarters, last_four_quarters, latest_filed,
)

TOLERANCE = Decimal("0.01")

Recipe = Tuple[Tuple[str, ...], ...]  # what is added up: each part under its preferred name or another one


def _names(*tags: str) -> Tuple[Recipe, ...]:
    return tuple(((tag,),) for tag in tags)


# In the order in which they are tried. Without a value for one of the first five there is no valuation.
MUST_HAVE = ("total_revenue", "operating_income", "net_income", "operating_cash_flow", "capital_expenditure")
MAY_BE_MISSING = ("dividends_paid", "interest_expense")  # the payout ratio and the interest cover are then those of the year
_BESIDE_EQUIPMENT = ("PaymentsToAcquireIntangibleAssets", "PaymentsToDevelopSoftware")
LINES: Mapping[str, Tuple[Recipe, ...]] = {
    "total_revenue": _names(*TOTAL_REVENUE),
    "operating_income": _names(*OPERATING_PROFIT),
    "net_income": _names(*NET_INCOME, "NetIncomeLossAvailableToCommonStockholdersBasic"),
    "operating_cash_flow": _names(*OPERATING_CASH_FLOW),
    "capital_expenditure": (
        *_names(*CAPITAL_EXPENDITURE, "PaymentsForCapitalImprovements", "PaymentsToAcquireOtherPropertyPlantAndEquipment"),
        *(((tag,), (more,)) for tag in CAPITAL_EXPENDITURE for more in _BESIDE_EQUIPMENT),
    ),
    "depreciation": (
        *_names(
            "DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization",
            "DepreciationAmortizationAndOther", "OtherDepreciationAndAmortization", "Depreciation",
        ),
        (("Depreciation",), ("AmortizationOfIntangibleAssets",)),
        (("DepreciationAndAmortization",), ("AmortizationOfIntangibleAssets",)),
    ),
    "stock_based_compensation": _names("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
    "amortization_of_intangibles": _names("AmortizationOfIntangibleAssets", "AmortizationOfAcquiredIntangibleAssets"),
    "dividends_paid": _names("PaymentsOfDividendsCommonStock", "PaymentsOfDividends", "PaymentsOfOrdinaryDividends"),
    "interest_expense": _names("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"),
}
# The usual source counts these in where a company has them
COUNTED_IN: Mapping[str, Tuple[str, ...]] = {
    "capital_expenditure": _BESIDE_EQUIPMENT,
    "depreciation": ("AmortizationOfIntangibleAssets",),
}
# Only shown, and only where the company files it: its costs can be named in too many ways
GROSS_PROFIT = _names("GrossProfit")
COST_OF_REVENUE = _names("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold")
TAGS = tuple(sorted({
    tag for recipes in (*LINES.values(), GROSS_PROFIT, COST_OF_REVENUE) for recipe in recipes for names in recipe for tag in names
}))

Filed = Mapping[str, Sequence[FiledAmount]]  # by tag, every version of each amount


@dataclass(frozen=True)
class FiledPeriod(AccountsPeriod):
    reports: Tuple[str, ...]  # the numbers of the reports that it is from
    filed_on: str  # the day of the newest of them


def newest_filed_end(filed: Filed) -> Optional[date]:
    return max((item.end for tag in NET_INCOME for item in filed.get(tag, ()) if item.start), default=None)


def newer_four_quarters(filed: Filed, known: Sequence[AccountsPeriod]) -> Tuple[Optional[FiledPeriod], str]:
    """The filed four quarters that end after those `known`, whose first is the newest; or None and the reason."""
    end = newest_filed_end(filed)
    if end is None or not known or (end - known[0].end).days <= SAME_DAY:
        return None, "nothing newer"
    figures: Dict[str, Optional[Decimal]] = {}
    parts: List[FiledAmount] = []
    for line, recipes in LINES.items():
        if not known[0].figures.get(line):
            if line in MUST_HAVE:
                return None, line
            figures[line] = known[0].figures.get(line)
            continue
        found = _under_the_same_name(filed, recipes, line, known, end)
        if found is not None and any(
            _is_new(filed, tag, known[0].end, end, found.amount) for tag in COUNTED_IN.get(line, ())
        ):
            return None, line
        if found is None and line in MAY_BE_MISSING:
            figures[line] = None
            continue
        if found is None:
            return None, line
        # Some file it with a minus
        figures[line] = abs(found.amount) if line == "interest_expense" else found.amount
        parts += found.parts
    if not _agrees(known[0].figures.get("free_cash_flow"), _free_cash_flow(filed, known, known[0].end)):
        return None, "free_cash_flow"
    figures["free_cash_flow"] = figures["operating_cash_flow"] - figures["capital_expenditure"]
    figures["gross_profit"] = _gross_profit(filed, known, end, figures["total_revenue"])
    reports = tuple(sorted({part.report for part in parts if part.report}))
    return FiledPeriod(end, figures, reports, max(part.filed for part in parts)), ""


def _under_the_same_name(
    filed: Filed, recipes: Sequence[Recipe], line: str, known: Sequence[AccountsPeriod], end: date,
) -> Optional[FourQuarters]:
    for recipe in recipes:
        before = [(period.figures.get(line), _total(filed, recipe, period.end)) for period in known]
        # The first one has to agree. An earlier one may be missing, but may not say something else
        if before[0][1] is None or any(value and total and not _agrees(value, total.amount) for value, total in before):
            continue
        total = _total(filed, recipe, end)
        if total is not None:
            return total
    return None


def _total(filed: Filed, recipe: Recipe, end: date) -> Optional[FourQuarters]:
    amount, parts = Decimal(0), []
    for names in recipe:
        # Other names of the line can hold the year before, see last_four_quarters
        line = {tag: latest_filed(filed.get(tag, ())) for tag in names}
        found = last_four_quarters(line, end)
        if not found or any(_was_restated(filed, part, found[0].amount) for part in found[0].parts):
            return None
        amount += abs(found[0].amount) if len(recipe) > 1 else found[0].amount
        parts += found[0].parts
    return FourQuarters(amount, tuple(parts))


def _was_restated(filed: Filed, part: FiledAmount, total: Decimal) -> bool:
    """After a business is sold, the new report gives last year's quarters without it, but the last full year is still
    with it. What they add up to is then neither."""
    versions = [item.amount for item in filed.get(part.tag, ()) if (item.start, item.end) == (part.start, part.end)]
    return max(versions) - min(versions) > abs(total) * TOLERANCE


def _is_new(filed: Filed, tag: str, before: date, end: date, total: Decimal) -> bool:
    """A line that the company had nothing in until now, so the periods before cannot tell that it is counted in (SHOP,
    third quarter of 2026: its first 99 million of intangible assets, beside 21 million of equipment in a year)."""
    now = [abs(item.amount) for item in filed.get(tag, ()) if item.start and abs((item.end - end).days) <= SAME_DAY]
    # Some companies give the line only once a year
    in_the_year_before = any(item.amount and 0 <= (before - item.end).days + SAME_DAY <= 380 for item in filed.get(tag, ()))
    return max(now, default=Decimal(0)) > abs(total) * TOLERANCE and not in_the_year_before


def _agrees(known: Optional[Decimal], found: Optional[Decimal]) -> bool:
    # One source gives payments with a minus and the other without
    return known is not None and found is not None and min(abs(known - found), abs(known + found)) <= abs(known) * TOLERANCE


def _free_cash_flow(filed: Filed, known: Sequence[AccountsPeriod], end: date) -> Optional[Decimal]:
    cash, spent = (
        _under_the_same_name(filed, LINES[line], line, known, end) for line in ("operating_cash_flow", "capital_expenditure")
    )
    return cash.amount - spent.amount if cash and spent else None


def _gross_profit(filed: Filed, known: Sequence[AccountsPeriod], end: date, revenue: Optional[Decimal]) -> Optional[Decimal]:
    before = known[0].figures.get("gross_profit")
    if not before:
        return None
    same = _under_the_same_name(filed, GROSS_PROFIT, "gross_profit", known, end)
    if same is not None:
        return same.amount
    sold = _under_the_same_name(filed, LINES["total_revenue"], "total_revenue", known, known[0].end)
    for recipe in COST_OF_REVENUE:
        then, now = _total(filed, recipe, known[0].end), _total(filed, recipe, end)
        if sold and then and now and revenue is not None and _agrees(before, sold.amount - then.amount):
            return revenue - now.amount
    return None
