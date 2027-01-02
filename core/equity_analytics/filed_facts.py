"""The names of the lines in the figures that companies file at the SEC, and how to add up the last four quarters.

Architecture Layer: core/equity_analytics/ (Pure Domain)

Every reader of the SEC's company facts takes the names and the periods from here. The newest amount of a line alone
says little: it can cover three, six, nine or twelve months, and be years old where the company changed the line's name.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

OPERATING_PROFIT = ("OperatingIncomeLoss", "ProfitLossFromOperatingActivities")
REVENUE = (
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet", "SalesRevenueGoodsNet", "Revenue", "RevenueFromContractsWithCustomers",
)
# Banks and power companies; what they earn from contracts with customers is only a part
TOTAL_REVENUE = (*REVENUE, "RevenuesNetOfInterestExpense", "RegulatedAndUnregulatedOperatingRevenue")
GROSS_PROFIT = ("GrossProfit",)
COST_OF_SALES = ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold")
NET_INCOME = ("NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent", "ProfitLoss")
OPERATING_CASH_FLOW = (
    "NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    "CashFlowsFromUsedInOperatingActivities",
)
CAPITAL_EXPENDITURE = ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets")
BEFORE_TAX = (
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
)
INTEREST = ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt")
DEPRECIATION = (
    "DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization",
    "DepreciationAmortizationAndOther", "OtherDepreciationAndAmortization", "Depreciation",
)
LONG_TERM_DEBT = (
    "LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations",
    "LongTermNotesAndLoans", "LongTermNotesPayable", "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
)

YEAR_DAYS = (350, 380)  # 52 or 53 weeks, or a calendar year
QUARTER_DAYS = (75, 125)  # some companies split the year into 12, 12, 12 and 16 weeks
NINE_MONTHS_DAYS = (245, 290)
SAME_DAY = 10  # reports round the end of a period to the month or to the week


@dataclass(frozen=True)
class FiledAmount:
    """One amount as filed. No start: it is what there was at the end, such as a debt."""

    tag: str
    start: Optional[date]
    end: date
    amount: Decimal
    filed: str = ""
    report: str = ""  # the number that the SEC gave it

    @property
    def days(self) -> int:
        return (self.end - self.start).days if self.start else 0

    @property
    def is_year(self) -> bool:
        return YEAR_DAYS[0] <= self.days <= YEAR_DAYS[1]


@dataclass(frozen=True)
class FourQuarters:
    amount: Decimal
    parts: Tuple[FiledAmount, ...]  # the filed amounts it is made of


Line = Mapping[str, Sequence[FiledAmount]]  # by tag, the preferred one first


def read_amounts(facts: Mapping[str, Any], tag: str, unit: str) -> List[Tuple[FiledAmount, Mapping[str, Any]]]:
    """Each amount of a line, with the entry of the SEC that it is from."""
    return [
        (FiledAmount(
            tag, date.fromisoformat(entry["start"]) if entry.get("start") else None, date.fromisoformat(entry["end"]),
            Decimal(str(entry["val"])), str(entry.get("filed", "")), str(entry.get("accn", "")),
        ), entry)
        for entry in facts.get(tag, {}).get("units", {}).get(unit, ()) if entry.get("val") is not None and entry.get("end")
    ]


def latest_filed(amounts: Iterable[FiledAmount]) -> List[FiledAmount]:
    """One amount for each period: a later report has the last word."""
    found: dict = {}
    for item in amounts:
        key = (item.start, item.end)
        if key not in found or item.filed >= found[key].filed:
            found[key] = item
    return list(found.values())


def quarters(amounts: Iterable[FiledAmount]) -> Dict[date, FiledAmount]:
    """Each quarter of one tag by its last day, with the amount that was filed first and the day of that report. No
    report gives the last quarter alone: it is the year less the first nine months, or less the three quarters."""
    first: Dict[Tuple[date, date], FiledAmount] = {}
    for item in sorted((item for item in amounts if item.start), key=lambda item: item.filed):
        if not any(_near(item.start, start) and _near(item.end, end) for start, end in first):
            first[item.start, item.end] = item
    found = {item.end: item for item in first.values() if QUARTER_DAYS[0] <= item.days <= QUARTER_DAYS[1]}
    for year in [item for item in first.values() if item.is_year]:
        if any(_near(year.end, end) for end in found):
            continue
        nine = next((
            item for item in first.values()
            if _near(item.start, year.start) and NINE_MONTHS_DAYS[0] <= item.days <= NINE_MONTHS_DAYS[1]
        ), None)
        parts = [nine] if nine else [item for end, item in found.items() if year.start < item.start + timedelta(SAME_DAY) and end < year.end]
        if nine or len(parts) == 3:
            start = max(item.end for item in parts) + timedelta(days=1)
            found[year.end] = FiledAmount(year.tag, start, year.end, year.amount - sum(item.amount for item in parts), year.filed, year.report)
    return dict(sorted(found.items()))


def last_four_quarters(line: Line, end: date) -> List[FourQuarters]:
    """What each tag of a line adds up to in the four quarters to `end`: the year if one ends there, otherwise the last
    full year plus the part of the new year less the same part of the year before."""
    found = []
    for tag, amounts in line.items():
        here = [item for item in amounts if item.start and _near(item.end, end)]
        year = next((item for item in here if item.is_year), None)
        if year is not None:
            found.append(FourQuarters(year.amount, (year,)))
            continue
        so_far = max((item for item in here if item.days < YEAR_DAYS[0]), key=lambda item: item.days, default=None)
        if so_far is None:
            continue
        before = next((
            item for item in amounts
            if item.start and _near(item.end, end - timedelta(days=365)) and abs(item.days - so_far.days) <= SAME_DAY
        ), None)
        if before is None:
            continue
        full = _year_before(line, tag, so_far, before)
        if full is not None:
            found.append(FourQuarters(full.amount + so_far.amount - before.amount, (full, so_far, before)))
    return found


def _year_before(line: Line, tag: str, so_far: FiledAmount, before: FiledAmount) -> Optional[FiledAmount]:
    """The year before `so_far`. A company can file the year under another tag than its quarters (FTNT: its capital
    expenditure); that one counts only where both tags have the same amount for the part that is taken off."""
    for other in (tag, *(name for name in line if name != tag)):
        amounts = line[other]
        year = next((item for item in amounts if item.is_year and _near(item.end, so_far.start - timedelta(days=1))), None)
        if year is not None and (other == tag or any(
            item.start and _near(item.start, before.start) and _near(item.end, before.end) and item.amount == before.amount
            for item in amounts
        )):
            return year
    return None


def balance_at(line: Line, end: date) -> Optional[FiledAmount]:
    """What there was at `end`, under the first tag that has it."""
    return next((item for amounts in line.values() for item in amounts if not item.start and _near(item.end, end)), None)


def _near(a: date, b: date) -> bool:
    return abs((a - b).days) <= SAME_DAY
