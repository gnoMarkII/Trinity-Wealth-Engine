"""What a share is worth: the cost of equity, then the DCF engines of ``dcf_valuation``."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from core.equity_analytics.cash_earnings import amortization_addback_pct, fcf_after_sbc
from core.equity_analytics.industry_betas import bottom_up_beta
from schemas.micro_quant_schemas import DCFResult, ReverseDCFResult
from tools.market.dcf_valuation import (
    compute_dcf_valuation, compute_institutional_reverse_dcf, derive_dcf_result, is_dcf_excluded_sector,
)
from tools.market.equity_analysis.basis import Basis
from tools.market.equity_analysis.earning_power import EarningPower
from tools.market.equity_analysis.inputs import Company, Prices, Surroundings
from tools.market.equity_analysis.numbers import to_dec, to_float
from tools.market.equity_analysis.quality import Quality
from tools.market.industry_beta_map import resolve_damodaran_industry

# Below this |correlation| a daily regression beta is noise (R^2 < 9 %): use a bottom-up beta.
LOW_BETA_CORRELATION = 0.30
# Used by the reverse DCF only when ROIC is unavailable.
FALLBACK_REINVESTMENT_PCT = 10.0

CycleMargin = Callable[[str, Sequence[Decimal], Decimal, str], Optional[Decimal]]


@dataclass(frozen=True)
class CostOfEquityBeta:
    override: Optional[float]  # None: the regression beta is good enough
    basis: Dict[str, str]
    flags: List[str]


@dataclass(frozen=True)
class CashEarnings:
    amortization_pct: Optional[float] = None
    fcf_after_sbc: Optional[float] = None
    flags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Value:
    beta: CostOfEquityBeta
    th_dcf_disabled: bool
    reverse: ReverseDCFResult
    reverse_flags: List[str]
    forward: Optional[DCFResult]
    forward_flags: List[str]
    cash_earnings_flags: Tuple[str, ...]


def work_out_value(
    company: Company, basis: Basis, prices: Prices, around: Surroundings, quality: Quality, power: EarningPower,
    cycle_margin: CycleMargin,
) -> Value:
    """`cycle_margin` asks for older years of accounts, and only when the margin of today looks like a peak."""
    beta = _cost_of_equity_beta(company.market, basis, prices, quality)
    # Thai FCFF DCFs are switched off: with a ~2 % THB risk-free rate WACC - g is only ~2.5-3 %,
    # so terminal value dominates and every name reads deeply undervalued. Lenders/REITs keep
    # their P/BV alternative valuation; everyone else falls back to the multiples value score.
    th_dcf_disabled = company.market == "TH" and not is_dcf_excluded_sector(basis.sector)
    cash_earnings = CashEarnings()
    if basis.valuation_block:
        # Fundamentals in another currency than the price, an unreliable share count or old figures: no target price.
        why = basis.valuation_block.split(":")[0]
        reverse, reverse_flags = _no_reverse_value(
            basis, eligible=True, exclusion_reason=basis.valuation_block,
            # Without this the scorecard would still rate the price on P/E alone.
            is_actionable=basis.no_rating_reason is None, actionability_reason=basis.no_rating_reason,
        ), [f"{why}:reverse_dcf"]
        forward, forward_flags = None, [f"{why}:dcf"]
    elif th_dcf_disabled:
        reverse, reverse_flags = _no_reverse_value(basis, eligible=False, exclusion_reason="th_dcf_disabled"), []
        forward, forward_flags = None, ["th_dcf_disabled:dcf"]
    else:
        cash_earnings = _cash_earnings(basis, power)
        reverse, reverse_flags = _reverse_value(company, basis, prices, around, quality, power, beta, cash_earnings, cycle_margin)
        forward, forward_flags = derive_dcf_result(reverse), ["dcf_unified_with_reverse:dcf"]
        if forward is None:
            # No reverse valuation (e.g. negative EBIT): the FCF-growth model is the only forward view.
            forward, forward_flags = _value_from_cash_flow_growth(company, basis, prices, around, quality, power, beta)
            if forward is not None:
                forward_flags = [*forward_flags, "generic_fcf_growth_fallback:dcf"]
    return Value(
        beta=beta, th_dcf_disabled=th_dcf_disabled, reverse=reverse, reverse_flags=reverse_flags,
        forward=forward, forward_flags=forward_flags, cash_earnings_flags=cash_earnings.flags,
    )


def _cost_of_equity_beta(market: str, basis: Basis, prices: Prices, quality: Quality) -> CostOfEquityBeta:
    """A regression beta that barely co-moves with the index carries no information, so US names with
    |correlation| < 0.30 (or no beta) use a bottom-up beta."""
    override: Optional[float] = None
    flags: list[str] = []
    described = {"beta_source": "blume_regression", "beta_benchmark": prices.benchmark}
    correlation = prices.beta_quality.correlation if prices.beta_quality is not None else None
    if correlation is not None:
        described["beta_correlation"] = str(correlation)
    is_noise = correlation is not None and abs(correlation) < LOW_BETA_CORRELATION
    if is_noise:
        flags.append("beta_low_correlation:beta")
    # Lenders: debt is operating raw material, Hamada relevering does not apply.
    if market == "US" and (is_noise or prices.beta is None) and not basis.is_lender:
        industry, match_level = resolve_damodaran_industry(basis.info.get("industry"), basis.sector)
        if industry is None or not (basis.market_cap and basis.market_cap > 0):
            flags.append("industry_beta_unmapped:dcf")
        else:
            debt_to_equity = Decimal(str(basis.total_debt or 0.0)) / Decimal(str(basis.market_cap))
            found = bottom_up_beta(industry, debt_to_equity, Decimal(str(quality.tax_rate)))
            if found is not None:
                override = float(found.levered_beta)
                flags.append("bottom_up_beta:dcf")
                if found.is_stale:
                    flags.append("industry_beta_stale:dcf")
                described.update({
                    "beta_source": f"bottom_up_{match_level}",
                    "beta_industry": industry,
                    "cost_of_equity_beta": str(found.levered_beta),
                    "beta_unlevered": str(found.unlevered_beta),
                    "beta_debt_to_equity": str(debt_to_equity.quantize(Decimal("0.01"))),
                })
    return CostOfEquityBeta(override, described, flags)


def _no_reverse_value(basis: Basis, *, eligible: bool, exclusion_reason: str, **other: object) -> ReverseDCFResult:
    return ReverseDCFResult(
        status="unavailable",
        is_eligible=eligible,
        exclusion_reason=exclusion_reason,
        solver_status="no_solution",
        valuation_verdict="unavailable",
        consensus_target_price=basis.info.get("targetMeanPrice"),
        consensus_target_high=basis.info.get("targetHighPrice"),
        consensus_target_low=basis.info.get("targetLowPrice"),
        **other,
    )


def _cash_earnings(basis: Basis, power: EarningPower) -> CashEarnings:
    """From one period: TTM when the revenue base is TTM, else the latest year."""
    period = basis.trailing if (power.revenue_period_type == "ttm" and basis.trailing is not None) else basis.latest
    if period is None or basis.currency_blocked:
        return CashEarnings()
    flags: list[str] = []
    # Goodwill is a balance-sheet item: TTM periods carry none, so use the latest annual.
    goodwill = period.goodwill if period.goodwill is not None else (basis.latest.goodwill if basis.latest else None)
    addback = amortization_addback_pct(to_dec(period.amortization_of_intangibles), to_dec(period.total_revenue), to_dec(goodwill))
    if addback is None and (period.amortization_of_intangibles or 0) > 0:
        flags.append("amortization_addback_rejected_no_goodwill:dcf")
    after_sbc = fcf_after_sbc(to_dec(period.free_cash_flow), to_dec(period.stock_based_compensation))
    if after_sbc is not None and period.stock_based_compensation is None:
        flags.append("sbc_unavailable_treated_as_zero:dcf")
    return CashEarnings(to_float(addback), to_float(after_sbc), tuple(flags))


def _reverse_value(
    company: Company, basis: Basis, prices: Prices, around: Surroundings, quality: Quality, power: EarningPower,
    beta: CostOfEquityBeta, cash_earnings: CashEarnings, cycle_margin: CycleMargin,
) -> Tuple[ReverseDCFResult, List[str]]:
    margin = power.margin
    middle_of_the_cycle = None
    if margin.pct and not is_dcf_excluded_sector(basis.sector):
        middle_of_the_cycle = cycle_margin(company.provider_symbol, power.yearly_margins, to_dec(margin.pct), company.market)
    return compute_institutional_reverse_dcf(
        ticker=company.symbol,
        market=company.market,
        current_price=basis.price or 0.0,
        shares_outstanding=basis.shares or 0.0,
        base_revenue=power.base_revenue,
        base_ebit_margin_pct=margin.pct,
        tax_rate=quality.tax_rate,
        reinvestment_rate_pct=FALLBACK_REINVESTMENT_PCT,
        beta=prices.beta,
        total_debt=basis.total_debt or 0.0,
        minority_interest=basis.minority_interest,
        cash_and_equivalents=basis.cash or 0.0,
        interest_expense=basis.interest_expense,
        interest_period_ebit=basis.interest_period_ebit,
        macro_registry=around.macro_registry,
        sector=basis.sector,
        forecast_revenue_growth_pct=power.revenue_growth_pct,
        expected_dividend_per_share=(basis.dividend_yield or 0.0) * (basis.price or 0.0),
        ebit_margin_fiscal_period=margin.fiscal_period,
        ebit_margin_period_type=margin.period_type,
        ebit_margin_source_tier=margin.source_tier,
        consensus_target_price=basis.info.get("targetMeanPrice"),
        consensus_target_high=basis.info.get("targetHighPrice"),
        consensus_target_low=basis.info.get("targetLowPrice"),
        analyst_count=basis.info.get("numberOfAnalystOpinions"),
        base_revenue_period_type=power.revenue_period_type,
        roe_pct=basis.roe_pct,
        book_value_per_share=to_float(basis.book_value),
        bank_abroad=basis.bank_abroad,
        dividend_yield_pct=basis.dividend_yield_pct,
        historical_financials=power.history or None,
        cycle_margin_pct=to_float(middle_of_the_cycle),
        base_roic_pct=quality.reinvestment_roic_pct,
        cost_of_equity_beta_override=beta.override,
        acquired_amortization_pct=cash_earnings.amortization_pct,
        ttm_fcf_after_sbc=cash_earnings.fcf_after_sbc,
    )


def _value_from_cash_flow_growth(
    company: Company, basis: Basis, prices: Prices, around: Surroundings, quality: Quality, power: EarningPower,
    beta: CostOfEquityBeta,
) -> Tuple[Optional[DCFResult], List[str]]:
    latest, trailing, free = basis.latest, basis.trailing, quality.cash_flow.free
    # D&A from the same period as the EBIT.
    if trailing and (trailing.operating_income is not None or trailing.ebit is not None):
        depreciation = trailing.depreciation
        ebit = float(power.trailing_operating_income if trailing.operating_income is not None else trailing.ebit)
    else:
        depreciation, ebit = latest.depreciation if latest else None, quality.operating_income
    return compute_dcf_valuation(
        sector=basis.sector,
        ticker=company.symbol,
        market=company.market,
        current_price=basis.price or 0.0,
        beta=prices.beta,
        fcf_per_share=(free / basis.shares) if (free is not None and basis.shares is not None and basis.shares > 0) else 0.0,
        market_cap=basis.market_cap or 0.0,
        total_debt=basis.total_debt or 0.0,
        minority_interest=basis.minority_interest,
        interest_expense=basis.interest_expense,
        interest_period_ebit=basis.interest_period_ebit,
        tax_rate=quality.tax_rate,
        fcf_cagr_3y=quality.cash_flow.cagr_3y,
        macro_registry=around.macro_registry,
        forward_eps=basis.forward_eps,
        trailing_eps=basis.trailing_eps,
        cash_and_equivalents=basis.cash or 0.0,
        ebit=ebit,
        depreciation=depreciation,
        consensus_revenue_growth_pct=(around.revisions or {}).get("revenue_growth_next_year_pct"),
        cost_of_equity_beta_override=beta.override,
    )
