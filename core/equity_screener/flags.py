"""Warnings that a good rank may not mean what it seems to."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Dict, List, Optional, Sequence

from core.equity_screener.models import AnnualRow, UniverseMember

PEAK_RATIO = Decimal("1.8")
_PEAK_FLOOR = Decimal("0.01")
FALLING_RATIO = Decimal("0.5")
NON_OPERATING_RATIO = Decimal("1.2")
EARNINGS_SOON = timedelta(days=14)
# The quoted P/E covers the last four quarters, so it may differ from the last fiscal year, but rarely this much.
PE_GAP = Decimal("3")
# Total assets now against the last yearly accounts: a merger, a business split off, or a lot of new capital.
GREW_RATIO, SHRANK_RATIO = Decimal("2"), Decimal("0.65")
# Bottom fifth of the sector over twelve months.
WEAK_PRICE_PERCENTILE = Decimal("20")

# These question the rank itself; the other flags only describe the data.
WARNING_FLAGS = frozenset(
    {
        "peak_earnings",
        "falling_earnings",
        "losing_money",
        "weak_price",
        "pe_differs_from_accounts",
        "non_operating_gain",
        "size_changed",
    }
)


def compute_flags(
    m: UniverseMember,
    rows: Sequence[AnnualRow],
    metrics: Dict[str, Decimal],
    source: Optional[str],
    currency: Optional[str],
    as_of: date,
    latest_assets: Optional[Decimal] = None,
    profit_rows: Sequence[AnnualRow] = (),
) -> List[str]:
    flags: List[str] = []
    average, latest = metrics.get("operating_profitability_5y"), metrics.get("latest_profitability")
    if average is not None and latest is not None and latest > PEAK_RATIO * max(average, _PEAK_FLOOR):
        flags.append("peak_earnings")
    # A past boom lifts the five-year average, so the stock can look cheap while profit is falling away.
    if average is not None and latest is not None and average > 0 and latest < FALLING_RATIO * average:
        flags.append("falling_earnings")
    if rows and not m.is_financial:
        last = (profit_rows or rows)[-1]
        operating = last.operating_income
        if operating is not None and operating > 0 and last.net_income > NON_OPERATING_RATIO * operating:
            flags.append("non_operating_gain")
    # Companies that do not report an operating profit are judged on net income.
    if rows and (latest if latest is not None else rows[-1].net_income) < 0:
        flags.append("losing_money")
    accounts_pe = metrics.get("latest_year_pe")
    if accounts_pe is not None and m.trailing_pe is not None and m.trailing_pe > 0:
        if not accounts_pe / PE_GAP <= m.trailing_pe <= accounts_pe * PE_GAP:
            flags.append("pe_differs_from_accounts")
    if rows and latest_assets is not None and currency == "USD":
        if not SHRANK_RATIO < latest_assets / rows[-1].assets < GREW_RATIO:
            flags.append("size_changed")
    if currency not in (None, "USD"):
        flags.append("foreign_currency_accounts")
    if source == "yahoo":
        flags.append("accounts_from_yahoo")
    if m.next_earnings is not None and as_of <= m.next_earnings <= as_of + EARNINGS_SOON:
        flags.append("earnings_soon")
    return flags
