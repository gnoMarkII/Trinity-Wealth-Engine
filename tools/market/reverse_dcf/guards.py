"""The companies that this way of valuing does not fit, and what is said instead of a value."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from schemas.micro_quant_schemas import ReverseDCFResult
from tools.market.reverse_dcf.base_year import BaseYear
from tools.market.reverse_dcf.inputs import ValueInputs
from tools.market.reverse_dcf.other_values import _value_of_a_lender, compute_sector_alternative_valuation, is_dcf_excluded_sector
from tools.market.reverse_dcf.rates import Rates

NoValue = Tuple[ReverseDCFResult, List[str]]


def not_valued_on_cash(given: ValueInputs) -> Optional[NoValue]:
    """No profit, valued in another way, or something needed is missing. None: go on."""
    margin = given.base_ebit_margin_pct
    if margin is None or margin <= 0 or not math.isfinite(margin):
        return ReverseDCFResult(
            status="unavailable",
            valuation_verdict="unavailable",
            is_eligible=False,
            exclusion_reason="missing_or_non_positive_ebit_margin",
            **given.margin_and_its_source(),
        ), ["missing_operating_margin:dcf"]

    if is_dcf_excluded_sector(given.sector, given.ticker):
        other_value, flags = _other_value(given)
        return ReverseDCFResult(
            status="not_applicable",
            valuation_verdict="unavailable",
            is_eligible=False,
            exclusion_reason=f"Sector '{given.sector}' is excluded from generic FCF DCF (financial/REIT structure)",
            solver_status="not_applicable",
            **given.margin_and_its_source(),
            **other_value,
        ), ["sector_excluded_from_dcf:dcf", *flags]

    beta_missing = given.beta is None and given.cost_of_equity_beta_override is None
    if given.current_price <= 0 or given.shares_outstanding <= 0 or given.base_revenue <= 0 or beta_missing:
        return ReverseDCFResult(
            status="unavailable",
            valuation_verdict="unavailable",
            is_eligible=True,
            exclusion_reason="Missing critical valuation inputs (price, shares, revenue, or beta)",
            solver_status="no_solution",
            **given.margin_and_its_source(),
        ), ["beta_unavailable_dcf_unavailable:dcf"] if beta_missing else []
    return None


def _other_value(given: ValueInputs) -> Tuple[dict, List[str]]:
    if given.lender is not None:
        return _value_of_a_lender(
            given.lender, given.current_price, given.book_value_per_share, given.expected_dividend_per_share, given.beta,
            given.macro_registry or {},
        )
    model, today, target, upside, flags = compute_sector_alternative_valuation(
        sector=given.sector,
        current_price=given.current_price,
        market=given.market,
        expected_dividend_per_share=given.expected_dividend_per_share,
        dividend_yield_pct=given.dividend_yield_pct,
        beta=given.beta,
        macro_registry=given.macro_registry,
    )
    return {
        "alternative_valuation_model": model,
        "alternative_intrinsic_value": today,
        "alternative_target_price_12m": target,
        "alternative_upside_12m_pct": upside,
    }, flags


def rates_make_no_sense(given: ValueInputs, rates: Rates, base: BaseYear) -> Optional[NoValue]:
    """No target price, upside, value or projection may leave when the rates cannot be right. None: go on."""
    risk_free, premium, equity = rates.risk_free, rates.risk_premium, rates.cost_of_equity
    capital, growth = rates.cost_of_capital, rates.terminal_growth
    if premium <= 0.0 or equity < risk_free:
        reason = f"Macro parameter anomaly: ERP ({round(premium, 2)}%) <= 0 or Ke ({round(equity, 2)}%) < Rf ({round(risk_free, 2)}%)"
        flag = "non_actionable_macro_anomaly:reverse_dcf"
    elif rates.cost_of_capital_used <= growth:
        reason = f"WACC ({round(capital, 2)}%) <= Terminal Growth ({round(growth * 100.0, 2)}%)"
        flag = "wacc_below_terminal_growth:reverse_dcf"
    else:
        return None
    return ReverseDCFResult(
        explicit_forecast_5y=[],
        net_cash_debt=round(base.net_cash, 2),
        solver_status="no_solution",
        fixed_parameters={
            "wacc_pct": round(capital, 2),
            "cost_of_equity_pct": round(equity, 2),
            "terminal_growth_pct": round(growth * 100.0, 2),
        },
        valuation_horizon_months=12,
        status="unavailable",
        is_eligible=True,
        valuation_verdict="unavailable",
        is_actionable=False,
        actionability_reason=reason,
        raw_wacc_pct=round(capital, 2),
        effective_wacc_pct=round(rates.cost_of_capital_used * 100.0, 2),
        **given.rounded_margin_and_its_source(),
        **given.targets_of_analysts(),
    ), [*rates.flags, *base.flags, flag]
