"""Interest, the risk premium, tax and beta, and the cost of capital that follows from them."""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from core.equity_analytics.country_risk import THAILAND
from schemas.macro_schemas import MarketObservable
from tools.macro.valuation import VALUATION_RICH_ERP_THRESHOLD, _find_dgs10_in_observables
from tools.market.forward_dcf.inputs import ForwardInputs
from tools.market.reverse_dcf.rates import (
    _erp_lineage_flags,
    _extract_obs_erp,
    _th_risk_free_observable,
    calculate_synthetic_credit_rating,
    cost_of_equity_beta,
    marginal_cost_of_debt,
)

HUNDRED = Decimal("100")


@dataclass(frozen=True)
class MarketRates:
    """Percent a year."""

    risk_free: float
    risk_premium: float
    observable_refs: List[str]
    flags: Tuple[str, ...]


@dataclass(frozen=True)
class Fractions:
    risk_free: Decimal
    risk_premium: Decimal
    tax_rate: Decimal
    beta: Decimal
    flags: Tuple[str, ...]

    def out_of_domain(self) -> List[str]:
        errors: List[str] = []
        if not (Decimal("0.0") <= self.risk_free <= Decimal("0.20")):
            errors.append("rate_out_of_domain:rf")
        if not (Decimal("-0.10") <= self.risk_premium <= Decimal("0.20")):
            errors.append("rate_out_of_domain:erp")
        if not (Decimal("0.0") <= self.tax_rate <= Decimal("0.60")):
            errors.append("rate_out_of_domain:tax_rate")
        return errors


@dataclass(frozen=True)
class CostOfCapital:
    """Fractions, except where a name says percent."""

    cost_of_equity: Decimal
    cost_of_equity_pct: float
    cost_of_debt_pct: float
    wacc: Decimal  # rounded like the reported one, so that scenarios and grids agree with it
    wacc_pct: float
    terminal_growth: Decimal
    credit_rating: str
    interest_coverage: Optional[float]
    credit_spread_bps: float
    benchmark_cost_of_debt_pct: float
    flags: Tuple[str, ...]

    def reasons_not_to_use(self, fractions: Fractions, is_fresh: bool) -> List[str]:
        reasons: List[str] = []
        if fractions.risk_premium <= Decimal("0.0"):
            reasons.append("erp_non_positive")
        if self.wacc <= (self.terminal_growth + Decimal("0.005")):
            reasons.append("wacc_terminal_spread_insufficient")
        if self.cost_of_equity < fractions.risk_free:
            reasons.append("cost_of_equity_below_risk_free")
        if not is_fresh:
            reasons.append("macro_inputs_stale_or_misaligned")
        return reasons


def _fed_model_gap_pct(macro_registry: Dict[str, MarketObservable]) -> Optional[float]:
    """Fed-model yield gap (1/Forward P/E − 10Y), used only as a market-richness signal."""
    obs = macro_registry.get("obs_erp_gspc")
    if not obs or not getattr(obs, "is_valid", True):
        return None
    try:
        val = float(obs.value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _observed_or(obs: Optional[MarketObservable], otherwise: float, flag: str) -> Tuple[float, List[str], List[str]]:
    """The observed value with its id, or the usual one with a flag that says so."""
    if obs and getattr(obs, "is_valid", True):
        try:
            return float(obs.value), [obs.observable_id], []
        except ValueError:
            pass
    return otherwise, [], [flag]


def find_market_rates(given: ForwardInputs) -> MarketRates:
    registry = given.macro_registry
    if given.market == "TH":
        risk_free, refs, flags = _observed_or(_th_risk_free_observable(registry), 2.75, "hardcoded_th_risk_free:dcf")
        country_risk, more_refs, more_flags = _observed_or(
            registry.get("obs_th_crp"), float(THAILAND.risk_premium_pct), "hardcoded_country_risk_premium:dcf",
        )
        refs, flags = refs + more_refs, flags + more_flags
        us_erp, erp_id = _extract_obs_erp(registry)
        risk_premium = us_erp + country_risk
    else:
        ten_year, ten_year_id = _find_dgs10_in_observables(list(registry.values()))
        risk_free = 4.25 if ten_year is None else ten_year
        refs = [ten_year_id] if ten_year is not None and ten_year_id else []
        flags = ["hardcoded_us_risk_free:dcf"] if ten_year is None else []
        risk_premium, erp_id = _extract_obs_erp(registry)
    if erp_id:
        refs.append(erp_id)
    flags.extend(_erp_lineage_flags(erp_id, registry))
    # Market richness comes from the Fed-model gap, not from the CAPM premium.
    fed_gap = _fed_model_gap_pct(registry)
    if fed_gap is not None and fed_gap < (VALUATION_RICH_ERP_THRESHOLD * 100.0):
        flags.append("rich_market_valuation_low_erp:dcf")
    return MarketRates(risk_free, risk_premium, refs, tuple(flags))


def as_fractions(given: ForwardInputs, market: MarketRates) -> Fractions:
    flags: List[str] = []
    risk_free = Decimal(str(market.risk_free)) / HUNDRED
    risk_premium = Decimal(str(market.risk_premium)) / HUNDRED
    # Tax Policy application: normalize statutory 21% fallback only for US domestic
    if given.tax_rate is None or given.tax_rate <= 0:
        if given.market == "US" and given.is_us_domestic:
            tax_rate = Decimal("0.21")
            flags.append("tax_policy:US_FEDERAL_STATUTORY_21PCT")
        else:
            tax_rate = Decimal("0.20")
    else:
        tax_rate = Decimal(str(given.tax_rate)) if given.tax_rate <= 1.0 else (Decimal(str(given.tax_rate)) / HUNDRED)
    beta, beta_flags = cost_of_equity_beta(given.beta, given.cost_of_equity_beta_override)
    return Fractions(risk_free, risk_premium, tax_rate, beta, (*flags, *beta_flags))


def find_cost_of_capital(given: ForwardInputs, market: MarketRates, fractions: Fractions) -> CostOfCapital:
    flags: List[str] = []
    market_cap, total_debt, interest_expense = given.market_cap, given.total_debt, given.interest_expense
    cost_of_equity = fractions.risk_free + (fractions.beta * fractions.risk_premium)

    # Damodaran Synthetic Rating & Cost of Debt Benchmark
    approx_ebit = given.fcf_per_share * (market_cap / given.current_price)
    effective_ebit = next((e for e in (given.interest_period_ebit, given.ebit, approx_ebit) if e is not None), None)
    rating, coverage, spread_bps, benchmark = calculate_synthetic_credit_rating(
        ebit=effective_ebit,
        interest_expense=interest_expense,
        total_debt=total_debt,
        risk_free_rate_pct=market.risk_free,
    )
    if total_debt > 0 and interest_expense is not None and interest_expense != 0:
        raw_cost = (abs(interest_expense) / total_debt) * 100.0
        cost_of_debt, was_floored = marginal_cost_of_debt(raw_cost, benchmark)
        if not (2.0 <= raw_cost <= 15.0):
            flags.append("kd_clamped:dcf")
        elif was_floored:
            flags.append("kd_floored_to_marginal:dcf")
    else:
        cost_of_debt = benchmark

    # Capital Structure Weighting (Real WACC)
    whole = market_cap + total_debt if (market_cap is not None and market_cap > 0) else total_debt
    equity_weight = Decimal(str(market_cap / whole)) if (market_cap and whole > 0) else Decimal("1.0")
    debt_weight = Decimal(str(total_debt / whole)) if (total_debt and whole > 0) else Decimal("0.0")
    after_tax_cost_of_debt = debt_weight * (Decimal(str(cost_of_debt)) / HUNDRED) * (Decimal("1.0") - fractions.tax_rate)
    wacc_pct = round(float(((equity_weight * cost_of_equity) + after_tax_cost_of_debt) * 100), 2)
    wacc = Decimal(str(wacc_pct)) / HUNDRED
    terminal_growth = min(Decimal("0.025"), fractions.risk_free)
    if wacc <= terminal_growth:
        flags.append("wacc_below_terminal_growth:dcf")
    return CostOfCapital(
        cost_of_equity=cost_of_equity,
        cost_of_equity_pct=float(cost_of_equity * 100),
        cost_of_debt_pct=cost_of_debt,
        wacc=wacc,
        wacc_pct=wacc_pct,
        terminal_growth=terminal_growth,
        credit_rating=rating,
        interest_coverage=coverage,
        credit_spread_bps=spread_bps,
        benchmark_cost_of_debt_pct=benchmark,
        flags=tuple(flags),
    )
