"""What is known about the company before it is valued."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from schemas.macro_schemas import MarketObservable


@dataclass(frozen=True)
class ForwardInputs:
    """The arguments of ``compute_dcf_valuation``."""

    ticker: str
    market: str
    current_price: float
    beta: Optional[float]
    fcf_per_share: float
    market_cap: float
    total_debt: float
    interest_expense: Optional[float]
    tax_rate: float
    fcf_cagr_3y: Optional[float]
    macro_registry: Dict[str, MarketObservable]
    forward_eps: Optional[float]
    trailing_eps: Optional[float]
    is_us_domestic: bool
    cash_and_equivalents: float
    ebit: Optional[float]
    consensus_revenue_growth_pct: Optional[float]
    cost_of_equity_beta_override: Optional[float]
    minority_interest: float
    sector: Optional[str]
    depreciation: Optional[float]
    interest_period_ebit: Optional[float]
