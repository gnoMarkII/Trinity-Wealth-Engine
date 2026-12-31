"""Everything together, or why there is no value."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List, Tuple

from core.equity_analytics.valuation_bands import upside_verdict
from schemas.micro_quant_schemas import DCFResult, DCFScenario
from tools.market.forward_dcf.growth import FirstYearGrowth
from tools.market.forward_dcf.inputs import ForwardInputs
from tools.market.forward_dcf.per_share import OneShare
from tools.market.forward_dcf.rates import HUNDRED, CostOfCapital, Fractions, MarketRates
from tools.market.forward_dcf.scenarios import CENT, Value, target_by_rates
from tools.market.reverse_dcf.checks import audit_valuation_sanity
from tools.market.reverse_dcf.sensitivity import generate_dcf_sensitivity_matrix


def rates_out_of_domain(market: MarketRates, fractions: Fractions, errors: List[str]) -> DCFResult:
    return DCFResult(
        wacc_pct=None,
        cost_of_equity_pct=None,
        cost_of_debt_pct=None,
        risk_free_rate_pct=float(fractions.risk_free * 100),
        erp_pct=float(fractions.risk_premium * 100),
        observable_refs=market.observable_refs,
        scenarios={},
        valuation_verdict="unavailable",
        is_actionable=False,
        actionability_reason=errors[0],
        invalidation_reasons=["invalid_rate_scale:dcf"] + errors,
    )


def rates_not_to_use(market: MarketRates, capital: CostOfCapital, reasons: List[str]) -> DCFResult:
    return DCFResult(
        wacc_pct=capital.wacc_pct,
        cost_of_equity_pct=round(capital.cost_of_equity_pct, 2),
        cost_of_debt_pct=round(capital.cost_of_debt_pct, 2),
        risk_free_rate_pct=market.risk_free,
        erp_pct=market.risk_premium,
        observable_refs=market.observable_refs,
        scenarios={},  # UNIVERSAL TARGET SUPPRESSION: No distorted targets when invalid
        valuation_verdict="unavailable",
        is_actionable=False,
        actionability_reason=reasons[0],
        invalidation_reasons=reasons,
    )


def forward_result(
    given: ForwardInputs, market: MarketRates, capital: CostOfCapital, share: OneShare, growth: FirstYearGrowth,
    scenarios: Dict[str, DCFScenario], base: Value,
) -> Tuple[DCFResult, List[str]]:
    # Valuation Sanity Audit & 5x5 Sensitivity Matrix (Institutional Standard)
    terminal_growth_pct = float((capital.terminal_growth * HUNDRED).quantize(CENT, rounding=ROUND_HALF_UP))
    audit, flags = audit_valuation_sanity(
        sum_pv_fcf=float(base.cash_flows_today),
        tv_pv=float(base.far_future_today),
        tv_undisc=float(base.far_future),
        last_fcf=float(base.last_cash_flow),
        wacc_pct=capital.wacc_pct,
        terminal_growth_pct=terminal_growth_pct,
        risk_free_rate_pct=market.risk_free,
        last_ebitda=float(base.last_ebitda) if base.last_ebitda is not None else None,
    )
    matrix, summary = generate_dcf_sensitivity_matrix(
        base_wacc_pct=capital.wacc_pct,
        base_g_pct=terminal_growth_pct,
        current_price=given.current_price,
        rf_pct=market.risk_free,
        calc_target_price_fn=target_by_rates(share, growth.base),
    )
    target = Decimal(str(scenarios["base"].target_price))
    return DCFResult(
        wacc_pct=capital.wacc_pct,
        cost_of_equity_pct=float(Decimal(str(capital.cost_of_equity_pct)).quantize(CENT, rounding=ROUND_HALF_UP)),
        cost_of_debt_pct=float(Decimal(str(capital.cost_of_debt_pct)).quantize(CENT, rounding=ROUND_HALF_UP)),
        risk_free_rate_pct=market.risk_free,
        erp_pct=market.risk_premium,
        observable_refs=market.observable_refs,
        scenarios=scenarios,
        # Same ±15 % upside band as the reverse DCF and the scenario verdicts (policy v2.1.0).
        # The 20 % margin-of-safety buy zone is a separate entry signal, not the verdict.
        valuation_verdict=upside_verdict(float((target - share.price) / share.price * HUNDRED)),
        is_actionable=True,
        actionability_reason=None,
        invalidation_reasons=[],
        valuation_sanity_audit=audit,
        sensitivity_matrix=matrix,
        sensitivity_summary=summary,
        discounting_convention="mid_year",
        synthetic_credit_rating=capital.credit_rating,
        interest_coverage_ratio=capital.interest_coverage,
        credit_spread_bps=capital.credit_spread_bps,
        benchmark_cost_of_debt_pct=capital.benchmark_cost_of_debt_pct,
        terminal_ebitda=scenarios["base"].terminal_ebitda,
        implied_exit_ebitda_multiple=audit.implied_exit_ebitda_multiple,
        implied_exit_fcf_multiple=audit.implied_exit_fcf_multiple,
    ), flags
