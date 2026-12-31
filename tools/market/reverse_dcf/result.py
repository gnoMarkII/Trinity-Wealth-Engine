"""The value and everything that says where it came from."""
from __future__ import annotations

from typing import Any, Dict

from core.equity_analytics.valuation_bands import upside_verdict
from schemas.micro_quant_schemas import ReverseDCFResult, SensitivityMatrixSet, SensitivitySummary
from tools.market.reverse_dcf.base_year import BaseYear, CyclePlace
from tools.market.reverse_dcf.checks import FarFuture
from tools.market.reverse_dcf.implied import Implied
from tools.market.reverse_dcf.inputs import ValueInputs
from tools.market.reverse_dcf.rates import Rates
from tools.market.reverse_dcf.scenarios import MARGIN_OF_SAFETY_PCT, Scenarios, Target


def value_result(
    given: ValueInputs, rates: Rates, base: BaseYear, place: CyclePlace, exit_multiple: float, scenarios: Scenarios,
    target: Target, implied: Implied, far: FarFuture, grids: SensitivityMatrixSet, summary: SensitivitySummary,
) -> ReverseDCFResult:
    company_worth = scenarios.years_worth_today + scenarios.later_worth_today
    by_exit, at_peak = scenarios.by_exit_multiple, scenarios.at_peak_margin
    return ReverseDCFResult(
        historical_financials_3y=list(given.historical_financials or []),  # empty when the accounts could not be read
        explicit_forecast_5y=scenarios.years["base"],
        explicit_forecast_5y_scenarios=scenarios.years,
        sum_pv_5y_fcf=round(scenarios.years_worth_today, 2),
        terminal_value_undiscounted=far.value_then,
        terminal_value_pv=round(scenarios.later_worth_today, 2),
        enterprise_value=round(company_worth, 2),
        net_cash_debt=round(base.net_cash, 2),
        equity_value=round(company_worth + base.net_cash, 2),
        intrinsic_value_today=round(scenarios.base, 2),
        target_price_12m=target.price,
        upside_12m_pct=target.upside_pct,
        current_stock_price=round(given.current_price, 2),
        shares_outstanding=round(given.shares_outstanding, 2),
        terminal_growth_pct=round(rates.terminal_growth * 100.0, 2),
        beta=round(given.beta, 2) if given.beta is not None else None,
        market_implied_growth_pct=implied.growth_pct,
        market_implied_margin_pct=implied.margin_pct,
        solver_status=implied.solver_status,
        fixed_parameters=_fixed_parameters(given, rates, base, scenarios),
        valuation_horizon_months=12,
        status="available",
        is_eligible=True,
        valuation_verdict=upside_verdict(target.upside_pct),
        is_actionable=True,
        raw_wacc_pct=round(rates.cost_of_capital, 2),
        effective_wacc_pct=round(rates.cost_of_capital_used * 100.0, 2),
        wacc_adjustment_reason="WACC clamped to minimum 4.0% floor" if (rates.cost_of_capital / 100.0) < 0.04 else None,
        **given.rounded_margin_and_its_source(),
        target_price_exit_multiple_12m=target.by_exit_multiple,
        exit_multiple_used=exit_multiple,
        intrinsic_value_exit_multiple=round(by_exit, 2) if by_exit is not None else None,
        **given.targets_of_analysts(),
        base_revenue=given.base_revenue,
        base_revenue_period_type=given.base_revenue_period_type,
        valuation_sanity_audit=far.audit,
        sensitivity_matrix=grids.valuation,
        sensitivity_matrices=grids,
        sensitivity_summary=summary,
        discounting_convention="mid_year",
        synthetic_credit_rating=rates.credit_rating,
        interest_coverage_ratio=rates.interest_coverage,
        credit_spread_bps=rates.credit_spread_bps,
        benchmark_cost_of_debt_pct=rates.benchmark_cost_of_debt,
        terminal_ebitda=far.ebitda,
        implied_exit_ebitda_multiple=far.multiple_of_ebitda,
        implied_exit_fcf_multiple=far.multiple_of_cash,
        implied_perpetual_growth_from_exit_pct=far.growth_in_exit_multiple_pct,
        exit_multiple_tv_undiscounted=far.value_by_exit_multiple,
        company_archetype=place.archetype,
        normalized_mid_cycle_ebit_margin_pct=place.mid_cycle_margin_pct if place.is_normalized else None,
        is_mid_cycle_normalized=place.is_normalized,
        intrinsic_value_at_peak_margin=round(at_peak, 2) if at_peak is not None else None,
        archetype_rationale=place.rationale,
        margin_of_safety_pct=MARGIN_OF_SAFETY_PCT,
        mos_entry_price_today=target.safe_entry_today,
        mos_target_price_12m=target.safe_price,
        current_margin_of_safety_pct=target.margin_of_safety_pct,
        is_in_buy_zone=target.is_in_buy_zone,
        required_pullback_pct=target.pullback_needed_pct,
    )


def _fixed_parameters(given: ValueInputs, rates: Rates, base: BaseYear, scenarios: Scenarios) -> Dict[str, Any]:
    anchor = base.reinvested_today
    return {
        "wacc_pct": round(rates.cost_of_capital, 2),
        "cost_of_equity_pct": round(rates.cost_of_equity, 2),
        "cost_of_debt_pct": round(rates.cost_of_debt, 2),
        "synthetic_credit_rating": rates.credit_rating,
        "interest_coverage_ratio": rates.interest_coverage,
        "credit_spread_bps": rates.credit_spread_bps,
        "benchmark_cost_of_debt_pct": rates.benchmark_cost_of_debt,
        "terminal_growth_pct": round(rates.terminal_growth * 100.0, 2),
        "tax_rate_pct": round(given.tax_rate * 100.0, 2),
        # Currency of the two `_usd` amounts here: a Thai share is valued in baht.
        "amounts_currency": "THB" if given.market == "TH" else "USD",
        "base_revenue_usd": given.base_revenue,
        # Reported EBIT margin (the kill-switch falsifier reads this as the GAAP figure);
        # the projection runs on projection_margin_pct = EBIT + acquired-intangible amortisation.
        "base_ebit_margin_pct": round(base.margin * 100.0 - base.amortization_pct, 2),
        "projection_margin_pct": round(base.margin * 100.0, 2),
        "acquired_amortization_pct": round(base.amortization_pct, 2),
        "anchor_reinvestment_rate_pct": round(anchor * 100.0, 2) if anchor is not None else None,
        "net_cash_debt_usd": base.net_cash,
        "risk_free_rate_pct": round(rates.risk_free, 2),
        "erp_pct": round(rates.risk_premium, 2),
        "observable_refs": rates.observable_refs,
        # Same engine, same scenarios: the forward DCF view (derive_dcf_result) reads these.
        "scenario_intrinsic_today": {
            "bear": round(max(0.0, scenarios.bear), 2),
            "base": round(max(0.0, scenarios.base), 2),
            "bull": round(max(0.0, scenarios.bull), 2),
        },
    }
