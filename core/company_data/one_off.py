"""A large gain that comes once, such as from the sale of a business, inside the operating profit of the last four quarters.

Architecture Layer: core/company_data/ (Pure Domain)

A valuation carries the operating profit on for years, so such a gain is worth many times its size in it. Only gains are
taken out, never charges: many companies have a "one-off" charge every year.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Mapping, Optional, Sequence

from core.equity_analytics.filed_facts import (
    BEFORE_TAX, INTEREST, OPERATING_PROFIT, SAME_DAY, TOTAL_REVENUE, FiledAmount, latest_filed,
)

LARGE = Decimal("0.05")  # of the operating profit of the four quarters

# Two names can hold one gain, so the first that has a large one is taken and nothing is added up
GAINS = (
    "GainLossOnSaleOfStockInSubsidiaryOrEquityMethodInvestee", "GainLossOnSaleOfBusiness",
    "DisposalGroupNotDiscontinuedOperationGainLossOnDisposal", "DeconsolidationGainOrLossAmount",
    "GainLossRelatedToLitigationSettlement", "GainLossOnDispositionOfAssets", "GainLossOnDispositionOfAssets1",
    "GainLossOnSaleOfPropertyPlantEquipment", "GainLossOnSaleOfProperties", "GainLossOnSaleOfOtherAssets",
    "GainLossOnDispositionOfIntangibleAssets", "BusinessCombinationBargainPurchaseGainRecognizedAmount",
)
COST_OF_SALES = ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold")
SELLING_AND_ADMINISTRATION = ("SellingGeneralAndAdministrativeExpense",)
RESEARCH = (
    "ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
    "ResearchAndDevelopmentExpenseSoftwareExcludingAcquiredInProcessCost",
)
AMORTIZATION = ("AmortizationOfIntangibleAssets",)
TAGS = tuple(sorted({
    *GAINS, *BEFORE_TAX, *INTEREST, *OPERATING_PROFIT, *TOTAL_REVENUE, *COST_OF_SALES, *SELLING_AND_ADMINISTRATION, *RESEARCH,
    *AMORTIZATION,
}))

Filed = Mapping[str, Sequence[FiledAmount]]


@dataclass(frozen=True)
class OneOffGain:
    filed: FiledAmount  # as the company reported it
    taken_out: Optional[Decimal]  # None: how much of it is in the operating profit cannot be told


def find_one_off_gain(
    filed: Filed, end: date, operating_profit: Decimal, before_special_items: Optional[Decimal] = None,
) -> Optional[OneOffGain]:
    """The gain in the four quarters to `end`, or None when there is no large one or it is not in the operating profit.

    What is taken out is never more than what the operating profit has above that of the ordinary business. A large
    charge beside the gain (INTC and MKC in 2026) leaves nothing above it, and taking the gain out alone would show a
    business much worse than it is. `before_special_items` is the ordinary profit where the usual source gives it.
    """
    gain = _large_gain(filed, end, operating_profit)
    if gain is None:
        # A year that began before the four quarters does not say in which of its quarters the gain was
        year = _large_gain(filed, end, operating_profit, longest=2 * 365) if before_special_items is not None else None
        return OneOffGain(year, None) if year is not None and _is_inside(filed, year) is not False else None
    is_inside = _is_inside(filed, gain)
    if is_inside is False:
        return None
    above = operating_profit - before_special_items if before_special_items is not None else _above_the_ordinary(filed, gain)
    if is_inside is None or above is None:
        return OneOffGain(gain, None)
    taken_out = min(gain.amount, above)
    return OneOffGain(gain, taken_out) if taken_out >= operating_profit * LARGE else None


def _large_gain(filed: Filed, end: date, operating_profit: Decimal, longest: int = 365) -> Optional[FiledAmount]:
    if operating_profit <= 0:
        return None
    first, last = end - timedelta(days=longest + SAME_DAY), end + timedelta(days=SAME_DAY)
    still_in_it = end - timedelta(days=365 - SAME_DAY)
    for tag in GAINS:
        large = [
            item for item in latest_filed(filed.get(tag, ()))
            if item.start and item.start >= first and still_in_it < item.end <= last and item.amount >= operating_profit * LARGE
        ]
        if large:  # the quarter of it, which later reports repeat in the half and the full year
            return min(large, key=lambda item: (item.days, -item.amount))
    return None


def _is_inside(filed: Filed, gain: FiledAmount) -> Optional[bool]:
    """Whether it is above the line of the operating profit: what comes between that and the profit before tax would
    otherwise hold it."""
    profit, before_tax = _same_period(filed, OPERATING_PROFIT, gain), _same_period(filed, BEFORE_TAX, gain)
    if profit is None or before_tax is None:
        return None
    interest = abs(_same_period(filed, INTEREST, gain) or Decimal(0))
    return before_tax - profit + interest < gain.amount / 2


def _above_the_ordinary(filed: Filed, gain: FiledAmount) -> Optional[Decimal]:
    profit, revenue, cost, selling = (
        _same_period(filed, tags, gain) for tags in (OPERATING_PROFIT, TOTAL_REVENUE, COST_OF_SALES, SELLING_AND_ADMINISTRATION)
    )
    if profit is None or revenue is None or cost is None or selling is None:
        return None
    others = sum((_same_period(filed, tags, gain) or Decimal(0) for tags in (RESEARCH, AMORTIZATION)), Decimal(0))
    return profit - (revenue - cost - selling - others)


def _same_period(filed: Filed, tags: Sequence[str], gain: FiledAmount) -> Optional[Decimal]:
    return next((
        item.amount for tag in tags for item in latest_filed(filed.get(tag, ()))
        if item.start and gain.start and abs((item.start - gain.start).days) <= SAME_DAY and abs((item.end - gain.end).days) <= SAME_DAY
    ), None)
