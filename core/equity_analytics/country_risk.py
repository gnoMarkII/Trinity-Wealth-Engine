"""What investors ask on top for a country's risk, and its inflation, for companies with accounts in its currency.

Refresh both every January, when the new country table comes out.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Dict, Optional

# Damodaran, "Country Default Spreads and Risk Premiums": on top of the premium of a mature market.
RISK_PREMIUM_AS_OF = date(2026, 1, 5)
# World Bank, consumer prices (FP.CPI.TOTL.ZG): the average of these ten years, the same ones for every country.
INFLATION_YEARS = (2015, 2024)


@dataclass(frozen=True)
class CountryRisk:
    country: str  # as the reader sees it
    risk_premium_pct: Decimal
    inflation_pct: Decimal


THAILAND = CountryRisk("ไทย", Decimal("2.07"), Decimal("0.98"))
_BY_CURRENCY: Dict[str, CountryRisk] = {
    "BRL": CountryRisk("บราซิล", Decimal("3.24"), Decimal("5.84")),
    "GBP": CountryRisk("สหราชอาณาจักร", Decimal("0.78"), Decimal("2.95")),
    "KRW": CountryRisk("เกาหลีใต้", Decimal("0.64"), Decimal("1.95")),
    "KZT": CountryRisk("คาซัคสถาน", Decimal("2.07"), Decimal("9.29")),
    "THB": THAILAND,
}
US_INFLATION_PCT = Decimal("2.88")
# Not in the table: the premium of a mature market is that of the US, and its inflation is what others are compared with.
UNITED_STATES = CountryRisk("สหรัฐฯ", Decimal(0), US_INFLATION_PCT)


def is_table_old(today: Optional[date] = None) -> bool:
    """True when the table of the next January has been out for a month."""
    return ((today or date.today()) - RISK_PREMIUM_AS_OF).days > 395


def country_risk_of(accounts_currency: Optional[str]) -> Optional[CountryRisk]:
    """None for a currency that is not in the table: its risk is unknown, not zero."""
    return _BY_CURRENCY.get((accounts_currency or "").upper())
