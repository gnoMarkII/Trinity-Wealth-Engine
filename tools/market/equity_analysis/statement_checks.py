"""Return on equity taken apart (DuPont) and how much of the profit is not cash (Sloan)."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

from core.equity_analytics.dupont_accrual import compute_dupont_3factor, compute_sloan_accrual_ratio
from core.equity_analytics.sector_policy import is_balance_sheet_business
from core.logger import get_logger
from tools.market.equity_analysis.inputs import Company
from tools.market.financial_autopsy import FinancialAutopsyPeriod

log = get_logger(__name__)


@dataclass(frozen=True)
class StatementCheck:
    basis: str  # the period it was made from, or why there is none
    figures: Optional[Dict[str, Any]] = None
    flags: Tuple[str, ...] = ()


MISSING = StatementCheck("unavailable_missing_inputs")


def _has(period: FinancialAutopsyPeriod, *names: str) -> bool:
    return all(getattr(period, name) is not None for name in names)


def check_dupont(periods: List[FinancialAutopsyPeriod], symbol: str) -> StatementCheck:
    needed = ("net_income", "total_revenue", "total_assets", "stockholders_equity")
    year = next((p for p in periods if _has(p, *needed)), None)
    if year is None:
        return MISSING
    try:
        dupont = compute_dupont_3factor(
            net_income=Decimal(str(year.net_income)),
            revenue=Decimal(str(year.total_revenue)),
            total_assets=Decimal(str(year.total_assets)),
            stockholders_equity=Decimal(str(year.stockholders_equity)),
        )
        if dupont is None:
            return StatementCheck("unavailable_non_positive_denominator", flags=("dupont_unavailable:non_positive_denominator",))
        figures = {
            "net_profit_margin_pct": float(dupont.net_profit_margin_pct),
            "asset_turnover": float(dupont.asset_turnover),
            "equity_multiplier": float(dupont.equity_multiplier),
            "roe_pct": float(dupont.roe_pct),
            "closure_error": float(dupont.closure_error),
            "internal_closure_error": float(dupont.internal_closure_error),
            "published_roe_reconstructed_pct": float(dupont.published_roe_reconstructed_pct),
            "is_published_reconciled": dupont.is_published_reconciled,
            "fiscal_period_end": year.fiscal_period_end or None,
            "period_type": year.period_type or None,
        }
    except (InvalidOperation, ValueError, TypeError) as exc:
        log.warning("DuPont calculation failed for %s: %s", symbol, exc)
        return StatementCheck("calculation_failed", flags=("dupont_calculation_failed:quality",))
    return StatementCheck(
        f"{year.period_type or 'unknown'}:{year.fiscal_period_end or 'unknown'}", figures,
        () if dupont.is_published_reconciled else ("dupont_display_reconciliation_gap:quality",),
    )


def check_sloan(periods: List[FinancialAutopsyPeriod], sector: Optional[str], company: Company) -> StatementCheck:
    if not periods:
        return MISSING
    if is_balance_sheet_business(sector, company.raw_symbol):
        # Lenders' operating cash flow swings with loan and deposit flows: accruals mean nothing.
        return StatementCheck("not_applicable_balance_sheet_sector", flags=("sloan_not_applicable:financials",))
    at = next((i for i, p in enumerate(periods) if _has(p, "net_income", "operating_cash_flow", "total_assets")), None)
    if at is None:
        return MISSING
    year, before = periods[at], _year_before(periods, at)
    try:
        sloan = compute_sloan_accrual_ratio(
            net_income=Decimal(str(year.net_income)),
            operating_cash_flow=Decimal(str(year.operating_cash_flow)),
            total_assets_current=Decimal(str(year.total_assets)),
            total_assets_prior=Decimal(str(before.total_assets)) if before else None,
        )
        if sloan is None:
            return StatementCheck("unavailable_non_positive_assets", flags=("sloan_unavailable:non_positive_assets",))
        raw = sloan.raw_sloan_accrual_ratio
        figures = {
            "sloan_accrual_ratio": float(sloan.sloan_accrual_ratio),
            "raw_sloan_accrual_ratio": float(raw if raw is not None else sloan.sloan_accrual_ratio),
            "earnings_quality_rating": sloan.earnings_quality_rating,
            "assets_basis": sloan.assets_basis,
            "interpretation": sloan.interpretation,
            "fiscal_period_end": year.fiscal_period_end or None,
            "period_type": year.period_type or None,
            "prior_fiscal_period_end": (before.fiscal_period_end or None) if before else None,
        }
    except (InvalidOperation, ValueError, TypeError) as exc:
        log.warning("Sloan accrual calculation failed for %s: %s", company.provider_symbol, exc)
        return StatementCheck("calculation_failed", flags=("sloan_calculation_failed:quality",))
    return StatementCheck(f"{sloan.assets_basis}:{year.period_type or 'unknown'}:{year.fiscal_period_end or 'unknown'}", figures)


def _year_before(periods: List[FinancialAutopsyPeriod], at: int) -> Optional[FinancialAutopsyPeriod]:
    """The next older one of the same kind that has total assets."""
    year = periods[at]
    for other in periods[at + 1:]:
        if other.period_type != year.period_type or other.total_assets is None:
            continue
        if year.fiscal_period_end and other.fiscal_period_end and other.fiscal_period_end >= year.fiscal_period_end:
            continue
        return other
    return None
