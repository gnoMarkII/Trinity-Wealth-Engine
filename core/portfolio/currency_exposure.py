"""Which currency moves the baht value of a holding.

Architecture Layer: core/portfolio/ (Pure Domain)
"""
from __future__ import annotations

from typing import Literal, Optional

from core.portfolio.fund_performance_models import FundFacts

# FOREIGN_UNHEDGED: foreign assets held through a baht fund that does not hedge; the currencies can be several.
# GOLD: priced in baht, but follows the world price and the dollar. UNCLEAR: hedging unknown or up to the manager.
CurrencyGroup = Literal["THB", "USD", "FOREIGN_UNHEDGED", "GOLD", "UNCLEAR"]


def currency_group_of_fund(facts: FundFacts) -> Optional[CurrencyGroup]:
    """The group of a baht fund, or None when the provider's facts do not tell."""
    if facts.fx_hedging == "HEDGED" or facts.has_currency_risk is False:
        return "THB"
    if facts.fx_hedging == "UNHEDGED":
        return "FOREIGN_UNHEDGED"
    return "UNCLEAR" if facts.fx_hedging == "VARIABLE" else None


def currency_group(asset_class: str, native_currency: str, fund_group: Optional[CurrencyGroup]) -> CurrencyGroup:
    """The group of a holding; `fund_group` is what is known about it when it is a fund."""
    if native_currency == "USD":
        return "USD"
    if asset_class == "GOLD":
        return "GOLD"
    if asset_class in ("FUND", "ETF"):
        return fund_group or "UNCLEAR"
    return "THB"
