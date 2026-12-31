"""What is known about the company before it is valued."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from core.equity_analytics.bank_value import Lender
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import HistoricalFinancialItem


@dataclass(frozen=True)
class ValueInputs:
    """The arguments of ``compute_institutional_reverse_dcf``."""

    ticker: str
    market: str
    current_price: float
    shares_outstanding: float
    base_revenue: float
    base_ebit_margin_pct: Optional[float]
    tax_rate: float
    reinvestment_rate_pct: float
    beta: Optional[float]
    total_debt: float
    cash_and_equivalents: float
    interest_expense: Optional[float]
    interest_period_ebit: Optional[float]
    macro_registry: Optional[Dict[str, MarketObservable]]
    sector: Optional[str]
    forecast_revenue_growth_pct: Optional[float]
    expected_dividend_per_share: float
    ebit_margin_fiscal_period: Optional[str]
    ebit_margin_period_type: Optional[str]
    ebit_margin_source_tier: Optional[str]
    consensus_target_price: Optional[float]
    consensus_target_high: Optional[float]
    consensus_target_low: Optional[float]
    analyst_count: Optional[int]
    base_revenue_period_type: Optional[str]
    roe_pct: Optional[float]
    book_value_per_share: Optional[float]
    lender: Optional[Lender]
    dividend_yield_pct: Optional[float]
    historical_financials: Optional[List[HistoricalFinancialItem]]
    base_roic_pct: Optional[float]
    cost_of_equity_beta_override: Optional[float]
    minority_interest: float
    acquired_amortization_pct: Optional[float]
    ttm_fcf_after_sbc: Optional[float]
    cycle_margin_pct: Optional[float]

    def margin_and_its_source(self) -> Dict[str, Any]:
        return {
            "reported_ebit_margin_pct": self.base_ebit_margin_pct,
            "ebit_margin_fiscal_period": self.ebit_margin_fiscal_period,
            "ebit_margin_period_type": self.ebit_margin_period_type,
            "ebit_margin_source_tier": self.ebit_margin_source_tier,
        }

    def rounded_margin_and_its_source(self) -> Dict[str, Any]:
        return {**self.margin_and_its_source(), "reported_ebit_margin_pct": round(self.base_ebit_margin_pct, 2)}

    def targets_of_analysts(self) -> Dict[str, Any]:
        return {
            "consensus_target_price": self.consensus_target_price,
            "consensus_target_high": self.consensus_target_high,
            "consensus_target_low": self.consensus_target_low,
            "analyst_count": self.analyst_count,
        }
