"""Pure domain threshold constants for macroeconomic valuation & credit guardrails."""
from __future__ import annotations

from decimal import Decimal

VALUATION_RICH_ERP_THRESHOLD: float = 0.015  # 1.5% ERP threshold for equity richness
CREDIT_SPREAD_DANGER_THRESHOLD: float = 5.00  # 5.0% HY Spread danger threshold
CREDIT_SPREAD_WIDENING_3M_BPS: float = 100.0  # 100 bps widening over 3 months
STOCK_BOND_CORRELATION_WARNING_THRESHOLD: float = 0.30  # Correlation > 0.30 triggers warning
MIN_CORRELATION_OBSERVATIONS: int = 45  # Must have >= 45 overlapping trading days

VALUATION_RICH_ERP_THRESHOLD_DEC: Decimal = Decimal("0.015")
CREDIT_SPREAD_DANGER_THRESHOLD_DEC: Decimal = Decimal("5.00")
CREDIT_SPREAD_WIDENING_3M_BPS_DEC: Decimal = Decimal("100.0")
STOCK_BOND_CORRELATION_WARNING_THRESHOLD_DEC: Decimal = Decimal("0.30")
