"""Interest rates, the risk premium, beta and the cost of capital, American and Thai."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from langsmith import traceable

from core.equity_analytics.country_risk import THAILAND
from core.equity_analytics.erp_policy import is_erp_observation_stale, us_erp_policy
from schemas.macro_schemas import MarketObservable
from tools.macro.valuation import _find_dgs10_in_observables
from tools.market.reverse_dcf.inputs import ValueInputs

_CAPM_ERP_KEYS = ("obs_us_damodaran_erp", "obs_damodaran_erp", "obs_capm_erp")
# ThaiBMA / BOT feeds publish the 10Y yield as obs_th_gov_yield_10y; the older key is kept for replays.
TH_RISK_FREE_KEYS = ("obs_th_gov_yield_10y", "obs_th_10y_yield")
BLUME_RAW_WEIGHT = Decimal("0.67")
BLUME_MARKET_WEIGHT = Decimal("0.33")


@dataclass(frozen=True)
class Rates:
    """Percent a year, except where a name says otherwise."""

    risk_free: float
    risk_premium: float
    beta: float  # the one in the cost of equity
    cost_of_equity: float
    cost_of_debt: float
    benchmark_cost_of_debt: float
    credit_rating: str
    interest_coverage: Optional[float]
    credit_spread_bps: float
    equity_weight: float
    debt_weight: float
    cost_of_capital: float
    cost_of_capital_used: float  # a fraction, rounded and never below 4 %
    terminal_growth: float  # a fraction
    observable_refs: List[str]
    flags: Tuple[str, ...]


@traceable(run_type="parser")
def _extract_obs_erp(macro_registry: Dict[str, MarketObservable]) -> Tuple[float, Optional[str]]:
    """Return the CAPM ERP (pct) and its lineage id.

    A real CAPM/implied ERP observable wins. Otherwise the dated Damodaran implied-ERP
    policy is used. The Fed-model yield gap (obs_erp_gspc) is a richness signal and is
    never used as the premium.
    """
    for key in _CAPM_ERP_KEYS:
        obs = macro_registry.get(key)
        if obs and getattr(obs, "is_valid", True):
            try:
                val = float(obs.value)
            except (TypeError, ValueError):
                continue
            # A non-positive observed premium is returned as-is so the DCF invalidates (fail closed).
            if math.isfinite(val):
                return val, obs.observable_id
    policy = us_erp_policy()
    return float(policy.erp_pct), policy.reference_id


def _erp_lineage_flags(erp_id: Optional[str], macro_registry: Optional[Dict[str, MarketObservable]] = None) -> List[str]:
    """Flags that disclose the ERP's lineage: the dated policy constant, or a stale observable."""
    if erp_id and not erp_id.startswith("erp_policy:"):
        obs = next((o for o in (macro_registry or {}).values() if o and o.observable_id == erp_id), None)
        observed = getattr(obs, "observed_at", None) if obs else None
        try:
            as_of = datetime.strptime(str(observed)[:10], "%Y-%m-%d").date() if observed else None
        except ValueError:
            as_of = None
        return ["erp_observable_stale:dcf"] if (as_of and is_erp_observation_stale(as_of)) else []
    if not erp_id:
        return []
    flags = ["erp_policy_constant:dcf"]
    if us_erp_policy().is_stale:
        flags.append("erp_policy_stale:dcf")
    return flags


def _th_risk_free_observable(registry: Dict[str, Any]) -> Any:
    for key in TH_RISK_FREE_KEYS:
        obs = registry.get(key)
        if obs is not None:
            return obs
    return None


def capm_erp_pct(registry: Dict[str, Any]) -> float:
    """Mature-market CAPM ERP (before any country risk premium) the DCFs would use for this registry."""
    return _extract_obs_erp(registry)[0]


def blume_adjusted_beta(raw_beta: float) -> Decimal:
    """Cost-of-equity beta: Blume shrinkage of the raw regression beta toward the market (1.0).

    Raw daily betas of defensive names can sit near zero (correlation ~0), which would put the
    cost of equity at or below the risk-free rate. Shrinkage is the standard correction.
    """
    return (BLUME_RAW_WEIGHT * Decimal(str(raw_beta)) + BLUME_MARKET_WEIGHT).quantize(Decimal("0.01"))


def cost_of_equity_beta(raw_beta: Optional[float], override: Optional[float]) -> Tuple[Decimal, List[str]]:
    """Beta used in CAPM: a caller-supplied bottom-up beta as-is, else the Blume-adjusted raw beta."""
    if override is not None:
        return Decimal(str(override)).quantize(Decimal("0.01")), []
    return blume_adjusted_beta(raw_beta), ["blume_adjusted_beta:dcf"]


def marginal_cost_of_debt(raw_kd: Optional[float], benchmark_kd: float) -> Tuple[float, bool]:
    """Pre-tax Kd for WACC. Historical interest/debt reflects old coupons; the marginal cost of new
    debt cannot be below rf + synthetic default spread. Returns (kd, floored)."""
    if raw_kd is None or not (2.0 <= raw_kd <= 15.0):
        return benchmark_kd, False
    if raw_kd < benchmark_kd:
        return benchmark_kd, True
    return raw_kd, False


def calculate_synthetic_credit_rating(
    ebit: Optional[float],
    interest_expense: Optional[float],
    total_debt: float,
    risk_free_rate_pct: float,
) -> Tuple[str, Optional[float], float, float]:
    """Calculates Damodaran Synthetic Credit Rating based on Interest Coverage Ratio (ICR).

    Formula: ICR = EBIT / max(1.0, |interest_expense|)
    Returns: (rating, interest_coverage_ratio, spread_bps, synthetic_kd_pct)
    Without interest there is no ratio to show, only the rating.
    """
    if total_debt <= 0 or (interest_expense is not None and interest_expense <= 0 and ebit is not None and ebit > 0):
        # Unlevered / Net Cash structure
        spread_bps = 60.0
        synthetic_kd = round(risk_free_rate_pct + 0.60, 2)
        pays = ebit is not None and ebit > 0 and bool(interest_expense) and abs(interest_expense) >= 1.0
        return "AAA", round(ebit / abs(interest_expense), 2) if pays else None, spread_bps, synthetic_kd

    if ebit is None or ebit <= 0:
        spread_bps = 750.0
        synthetic_kd = round(risk_free_rate_pct + 7.50, 2)
        icr = 0.0 if ebit is not None else None
        return "CCC / Distressed", icr, spread_bps, synthetic_kd

    safe_interest = max(1.0, abs(interest_expense)) if (interest_expense is not None and interest_expense != 0) else 1.0
    icr = round(ebit / safe_interest, 2)

    if icr > 8.50:
        rating, spread_bps = "AAA", 60.0
    elif icr >= 6.50:
        rating, spread_bps = "AA", 80.0
    elif icr >= 5.50:
        rating, spread_bps = "A+", 100.0
    elif icr >= 4.25:
        rating, spread_bps = "A", 115.0
    elif icr >= 3.00:
        rating, spread_bps = "A-", 130.0
    elif icr >= 2.50:
        rating, spread_bps = "BBB", 160.0
    elif icr >= 2.25:
        rating, spread_bps = "BB+", 200.0
    elif icr >= 2.00:
        rating, spread_bps = "BB", 240.0
    elif icr >= 1.50:
        rating, spread_bps = "B", 350.0
    else:
        rating, spread_bps = "CCC / Distressed", 750.0

    synthetic_kd = round(risk_free_rate_pct + (spread_bps / 100.0), 2)
    return rating, icr if interest_expense else None, spread_bps, synthetic_kd


def find_rates(given: ValueInputs) -> Rates:
    flags: List[str] = []
    macro_reg = given.macro_registry or {}
    rdcf_observable_refs: List[str] = []
    if given.market == "TH":
        th_rf_obs = _th_risk_free_observable(macro_reg)
        if th_rf_obs and getattr(th_rf_obs, "is_valid", True):
            rf = float(th_rf_obs.value)
            rdcf_observable_refs.append(th_rf_obs.observable_id)
        else:
            rf = 2.75
            flags.append("hardcoded_th_risk_free:dcf")
        th_crp_obs = macro_reg.get("obs_th_crp")
        if th_crp_obs and getattr(th_crp_obs, "is_valid", True):
            crp = float(th_crp_obs.value)
        else:
            crp = float(THAILAND.risk_premium_pct)
            flags.append("hardcoded_country_risk_premium:dcf")
        us_erp, erp_id = _extract_obs_erp(macro_reg)
        erp = us_erp + crp
    else:
        dgs10_val, dgs10_id = _find_dgs10_in_observables(list(macro_reg.values()))
        if dgs10_val is not None:
            rf = dgs10_val
            if dgs10_id:
                rdcf_observable_refs.append(dgs10_id)
        else:
            rf = 4.25
            flags.append("hardcoded_us_risk_free:dcf")
        us_erp, erp_id = _extract_obs_erp(macro_reg)
        erp = us_erp
    if erp_id:
        rdcf_observable_refs.append(erp_id)

    ke_beta_dec, ke_beta_flags = cost_of_equity_beta(given.beta, given.cost_of_equity_beta_override)
    ke_beta = float(ke_beta_dec)
    ke = rf + (ke_beta * erp)
    flags.extend(ke_beta_flags)
    flags.extend(_erp_lineage_flags(erp_id, macro_reg))
    synth_rating, icr_ratio, credit_spread_bps, benchmark_kd = calculate_synthetic_credit_rating(
        ebit=given.interest_period_ebit if given.interest_period_ebit is not None else (
            given.base_revenue * (given.base_ebit_margin_pct / 100.0) if (given.base_ebit_margin_pct and given.base_ebit_margin_pct > 0) else None
        ),
        interest_expense=given.interest_expense,
        total_debt=given.total_debt,
        risk_free_rate_pct=rf,
    )
    if given.total_debt > 0 and given.interest_expense is not None and given.interest_expense != 0:
        raw_kd = (abs(given.interest_expense) / given.total_debt) * 100.0
        kd, _ = marginal_cost_of_debt(raw_kd, benchmark_kd)
    else:
        kd = benchmark_kd

    market_cap = given.current_price * given.shares_outstanding
    v = market_cap + given.total_debt
    e_weight = market_cap / v if v > 0 else 1.0
    d_weight = given.total_debt / v if v > 0 else 0.0
    wacc_pct = (e_weight * ke) + (d_weight * kd * (1.0 - given.tax_rate))
    # Use the reported (2 dp) WACC everywhere so the base cells of all sensitivity grids agree.
    wacc_dec = max(0.04, round(wacc_pct, 2) / 100.0)
    g_terminal = min(0.025, rf / 100.0)
    return Rates(
        risk_free=rf,
        risk_premium=erp,
        beta=ke_beta,
        cost_of_equity=ke,
        cost_of_debt=kd,
        benchmark_cost_of_debt=benchmark_kd,
        credit_rating=synth_rating,
        interest_coverage=icr_ratio,
        credit_spread_bps=credit_spread_bps,
        equity_weight=e_weight,
        debt_weight=d_weight,
        cost_of_capital=wacc_pct,
        cost_of_capital_used=wacc_dec,
        terminal_growth=g_terminal,
        observable_refs=rdcf_observable_refs,
        flags=tuple(flags),
    )
