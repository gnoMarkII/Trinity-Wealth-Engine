"""Companies that are not valued on their free cash flow: lenders on their book value, property on its dividend."""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, Tuple

from core.equity_analytics.bank_value import Lender, value_lender, values_disagree
from core.equity_analytics.country_risk import UNITED_STATES, is_table_old
from core.equity_analytics.sector_policy import is_balance_sheet_business
from schemas.macro_schemas import MarketObservable
from schemas.micro_quant_schemas import BankValueBasis
from tools.macro.valuation import _find_dgs10_in_observables
from tools.market.reverse_dcf.rates import _extract_obs_erp, _th_risk_free_observable, blume_adjusted_beta, capm_erp_pct


def is_dcf_excluded_sector(sector: Optional[str], ticker: Optional[str] = None) -> bool:
    """Banks, insurers, financials and real estate are valued off the balance sheet, not FCFF
    (named asset-light financials such as card networks and exchanges are not excluded)."""
    return is_balance_sheet_business(sector, ticker)


def compute_sector_alternative_valuation(
    sector: Optional[str],
    current_price: float,
    market: str = "US",
    expected_dividend_per_share: float = 0.0,
    dividend_yield_pct: Optional[float] = None,
    beta: Optional[float] = None,
    macro_registry: Optional[Dict[str, MarketObservable]] = None,
) -> Tuple[
    Optional[Literal["ddm_yield_spread"]],
    Optional[float],
    Optional[float],
    Optional[float],
    List[str],
]:
    """Real estate / REITs: Gordon Growth Dividend Discount Model (DDM) & Yield Spread. Lenders have ``_value_of_a_lender``."""
    flags: List[str] = []
    san_sec = (sector or "").strip().lower()
    macro_reg = macro_registry or {}

    if market == "TH":
        # Same problem as the Thai FCFF DCF: a ~2 % THB risk-free rate puts Ke within ~4 pts of g,
        # so DDM values explode. Valuation falls back to the multiples score.
        return None, None, None, None, ["th_alt_valuation_disabled:dcf"]

    dgs10_val, _ = _find_dgs10_in_observables(list(macro_reg.values()))
    if dgs10_val is not None:
        rf = dgs10_val
    else:
        rf = 4.25
        flags.append("hardcoded_us_risk_free:dcf")
    us_erp, _ = _extract_obs_erp(macro_reg)
    erp = us_erp

    if beta is not None:
        effective_beta = float(blume_adjusted_beta(beta))
    else:
        effective_beta = 1.0
        flags.append("beta_assumed_market:dcf")
    ke = rf + (effective_beta * erp)
    ke_dec = ke / 100.0
    g_terminal = min(0.025, rf / 100.0)

    if any(k in san_sec for k in ("real estate", "reit", "property")):
        d0 = expected_dividend_per_share
        if d0 <= 0 and dividend_yield_pct is not None and dividend_yield_pct > 0 and current_price > 0:
            d0 = current_price * (dividend_yield_pct / 100.0)

        if d0 > 0 and ke_dec > g_terminal:
            intrinsic_val = round((d0 * (1.0 + g_terminal)) / (ke_dec - g_terminal), 2)
            target_price = round(max(0.0, intrinsic_val * (1.0 + ke_dec) - d0), 2)
            upside = round(((target_price - current_price) / current_price * 100.0), 2) if current_price > 0 else None
            return "ddm_yield_spread", intrinsic_val, target_price, upside, flags

    return None, None, None, None, flags


def _cents(amount: Optional[Decimal]) -> Optional[float]:
    return round(float(amount), 2) if amount is not None else None


def _value_of_a_lender(
    bank: Lender, price: float, book_value: Optional[float], dividend: float, beta: Optional[float],
    macro_registry: Dict[str, MarketObservable],
) -> Tuple[Dict[str, Any], List[str]]:
    """The fields of the result that say what the bank is worth and why, and the flags."""
    flags = []
    if bank.country is not UNITED_STATES:
        flags.append("hardcoded_country_risk_premium:dcf")
        if is_table_old():
            flags.append("country_risk_table_old:dcf")
    if bank.trades_in_dollars:
        risk_free, _ = _find_dgs10_in_observables(list(macro_registry.values()))
        fallback, missing = 4.25, "hardcoded_us_risk_free:dcf"
    else:
        observed = _th_risk_free_observable(macro_registry)
        risk_free = float(observed.value) if observed is not None and getattr(observed, "is_valid", True) else None
        fallback, missing = 2.75, "hardcoded_th_risk_free:dcf"
    if risk_free is None:
        flags.append(missing)
    if beta is None:
        flags.append("beta_assumed_market:dcf")
    risk_free, premium = Decimal(str(fallback if risk_free is None else risk_free)), Decimal(str(capm_erp_pct(macro_registry)))
    exact_price = Decimal(str(price))
    value = value_lender(
        bank,
        book_value=Decimal(str(book_value)) if book_value is not None else None,
        price=exact_price,
        dividend=Decimal(str(dividend)),
        risk_free_pct=risk_free,
        premium_pct=premium,
        beta=blume_adjusted_beta(beta) if beta is not None else Decimal(1),
    )
    upside = (value.target_12m - exact_price) / exact_price * 100 if value.target_12m is not None and price > 0 else None
    basis = BankValueBasis(
        country=bank.country.country,
        country_risk_premium_pct=float(bank.country.risk_premium_pct),
        risk_free_rate_pct=float(risk_free),
        equity_risk_premium_pct=float(premium),
        beta=_cents(value.beta),
        cost_of_equity_pct=_cents(value.cost_pct),
        book_value_per_share=_cents(Decimal(str(book_value))) if book_value is not None else None,
        reported_roe_pct=_cents(bank.return_pct),
        used_roe_pct=_cents(value.return_used_pct),
        average_roe_pct=_cents(bank.average_return_pct),
        value_low=_cents(value.lowest),
        value_high=_cents(value.highest),
        value_on_average_roe=_cents(value.today_on_average_return),
        values_disagree=values_disagree(exact_price, value.today, value.today_on_average_return),
    ) if bank.country else None
    return {
        "alternative_valuation_model": "justified_pbv" if value.today is not None else None,
        "alternative_intrinsic_value": _cents(value.today),
        "alternative_target_price_12m": _cents(value.target_12m),
        "alternative_upside_12m_pct": _cents(upside),
        "alternative_withheld_reason": value.withheld_because,
        "market_implied_roe_pct": _cents(value.return_in_price_pct),
        "bank_value_basis": basis,
    }, flags if value.today is not None else []
