"""Recipe definitions. Any change to a weight or gate needs a new RECIPE_VERSION."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Mapping

RECIPE_VERSION = "us-1.2"

# A recipe is scored only when the factors a stock has carry at least this share of the weight.
MIN_WEIGHT_PCT = Decimal("70")
# A stock joins a list in the top 20% of its sector and leaves it below the top 35%.
ENTER_PERCENTILE = Decimal("80")
EXIT_PERCENTILE = Decimal("65")

# Factors the market data provider ranks for us (best first).
PROVIDER_FACTORS = ("ev_ebitda", "pe", "pb", "revenue_growth_ttm")
# Factors computed here from several years of accounts, payments or from quotes; higher is better.
COMPUTED_FACTORS = (
    "operating_profitability_5y",
    "gross_profitability_5y",
    "profit_stability",
    "low_liabilities",
    "cash_backed_profit",
    "roe_5y",
    "earnings_yield_5y",
    "revenue_cagr_5y",
    "momentum_12_1",
    "dividend_yield",
    "dividend_growth_years",
    "dividend_cover_5y",
)


@dataclass(frozen=True)
class Recipe:
    general: Mapping[str, int]
    financial: Mapping[str, int]

    def weights(self, is_financial: bool) -> Mapping[str, int]:
        return self.financial if is_financial else self.general


# "quality" inside another recipe is the sector percentile of the Quality score itself.
RECIPES: Dict[str, Recipe] = {
    "quality": Recipe(
        general={
            "operating_profitability_5y": 25,
            "gross_profitability_5y": 20,
            "profit_stability": 20,
            "low_liabilities": 20,
            "cash_backed_profit": 15,
        },
        financial={"roe_5y": 45, "profit_stability": 30, "low_liabilities": 25},
    ),
    "value": Recipe(
        general={"earnings_yield_5y": 40, "ev_ebitda": 30, "pe": 20, "pb": 10},
        financial={"pb": 40, "earnings_yield_5y": 35, "pe": 25},
    ),
    "growth": Recipe(
        general={"revenue_cagr_5y": 35, "quality": 25, "revenue_growth_ttm": 20, "momentum_12_1": 20},
        financial={"revenue_cagr_5y": 35, "quality": 25, "revenue_growth_ttm": 20, "momentum_12_1": 20},
    ),
    "dividend": Recipe(
        general={
            "dividend_yield": 30,
            "dividend_growth_years": 25,
            "dividend_cover_5y": 25,
            "low_liabilities": 20,
        },
        financial={"dividend_yield": 35, "dividend_growth_years": 30, "dividend_cover_5y": 35},
    ),
}
