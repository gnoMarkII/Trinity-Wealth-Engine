"""How much cash the business earns, on how much capital, and what the debt costs."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from core.equity_analytics.cash_earnings import operating_invested_capital
from core.equity_analytics.sector_policy import is_managed_care
from tools.market.equity_analysis.basis import Basis
from tools.market.equity_analysis.inputs import Company
from tools.market.equity_analysis.numbers import to_dec
from tools.market.equity_analysis.statement_checks import StatementCheck, check_dupont, check_sloan
from tools.market.financial_autopsy import PiotroskiFScoreBreakdown, calculate_piotroski_f_score
from tools.market.quant_scoring import compute_debt_quality_score, compute_fcf_quality_score, compute_net_shareholder_yield
from tools.market.sector_kpi_engine import compute_sector_kpis


@dataclass(frozen=True)
class CashFlow:
    free: Optional[float]
    yield_pct: Optional[float]
    margin_pct: Optional[float]
    margin_basis: str
    cagr_3y: Optional[float]
    operating: Optional[float]
    operating_to_net_income: Optional[float]


@dataclass(frozen=True)
class Quality:
    cash_flow: CashFlow
    operating_income: Optional[float]  # of the latest full year
    tax_rate: float
    tax_flag: Optional[str]
    roic_pct: Optional[float]
    reinvestment_roic_pct: Optional[float]  # what new capital earns: the value uses this one
    roic_flag: Optional[str]
    interest_coverage: Optional[float]
    net_debt_ebitda: Optional[float]
    lender_flags: List[str]
    cash_score: Optional[float]
    cash_flag: Optional[str]
    debt_score: Optional[float]
    debt_flag: Optional[str]
    net_buyback_yield_pct: Optional[float]
    net_shareholder_yield_pct: Optional[float]
    dilution_flag: Optional[str]
    sector_kpis: Optional[Dict[str, Any]]
    piotroski: PiotroskiFScoreBreakdown
    dupont: StatementCheck
    sloan: StatementCheck


def judge_quality(company: Company, basis: Basis) -> Quality:
    latest, trailing = basis.latest, basis.trailing
    # GAAP Operating Income (prioritized over vendor EBIT)
    operating_income = (latest.operating_income or latest.ebit) if latest else None
    tax_rate, tax_flag = _tax_rate(basis, company.market)
    roic_pct, reinvestment_roic_pct, roic_flag = _returns_on_capital(basis, operating_income, tax_rate)
    cash_flow = _cash_flow(basis)
    lender_flags: list[str] = []
    if basis.is_lender:
        # Deposits/loans run through operating cash flow and debt is raw material, so FCF, OCF/NI and ROIC
        # say nothing about a bank or insurer. Drop them instead of scoring noise.
        cash_flow = replace(cash_flow, yield_pct=None, margin_pct=None, cagr_3y=None, operating_to_net_income=None)
        roic_pct = None
        lender_flags.append("fcf_metrics_not_applicable:financials")
    cash_score, cash_flag = compute_fcf_quality_score(cash_flow.yield_pct, cash_flow.operating_to_net_income)

    profit, interest = basis.interest_period_ebit, basis.interest_expense
    interest_coverage = round(profit / interest, 2) if (profit is not None and interest is not None and interest > 0) else None
    debt, cash, ebitda = basis.total_debt, basis.cash, basis.ebitda
    net_debt_ebitda = (
        round((debt - cash) / ebitda, 2)
        if (debt is not None and cash is not None and ebitda is not None and ebitda > 0) else None
    )
    debt_score, debt_flag = compute_debt_quality_score(interest_coverage, net_debt_ebitda)

    # Net Shareholder Yield (Dividend + Buyback - Dilution)
    net_buyback_yield_pct, net_shareholder_yield_pct, dilution_flag = compute_net_shareholder_yield(
        basis.dividend_yield_pct,
        (latest.shares_outstanding if latest else None) or basis.shares,
        basis.periods[1].shares_outstanding if len(basis.periods) >= 2 else None,
    )
    sector_kpis = compute_sector_kpis(
        "" if basis.asset_light else (basis.sector or ""), basis.periods, industry=basis.info.get("industry"), ttm_period=trailing,
    )
    return Quality(
        cash_flow=cash_flow, operating_income=operating_income, tax_rate=tax_rate, tax_flag=tax_flag,
        roic_pct=roic_pct, reinvestment_roic_pct=reinvestment_roic_pct, roic_flag=roic_flag,
        interest_coverage=interest_coverage, net_debt_ebitda=net_debt_ebitda, lender_flags=lender_flags,
        cash_score=cash_score, cash_flag=None if lender_flags else cash_flag, debt_score=debt_score, debt_flag=debt_flag,
        net_buyback_yield_pct=net_buyback_yield_pct, net_shareholder_yield_pct=net_shareholder_yield_pct,
        dilution_flag=dilution_flag, sector_kpis=sector_kpis.model_dump() if sector_kpis else None,
        piotroski=calculate_piotroski_f_score(basis.periods, sector=basis.sector, ticker=company.raw_symbol),
        dupont=check_dupont(basis.periods, company.provider_symbol),
        sloan=check_sloan(basis.periods, basis.sector, company),
    )


def _cash_flow(basis: Basis) -> CashFlow:
    latest, trailing, info = basis.latest, basis.trailing, basis.info
    # Prioritize rolling 4-quarter TTM FCF over stale vendor attributes
    free = (trailing.free_cash_flow if trailing else None) or info.get("freeCashflow") or (latest.free_cash_flow if latest else None)
    operating = (
        (trailing.operating_cash_flow if trailing else None)
        or info.get("operatingCashflow") or (latest.operating_cash_flow if latest else None)
    )
    yield_pct = None
    if not basis.currency_blocked and free is not None and basis.market_cap is not None and basis.market_cap > 0:
        yield_pct = round((free / basis.market_cap) * 100.0, 2)

    if trailing and trailing.free_cash_flow is not None and trailing.total_revenue and trailing.total_revenue > 0:
        margin_pct, margin_basis = round((trailing.free_cash_flow / trailing.total_revenue) * 100.0, 2), "ttm"
    else:
        margin_basis = "annual_reported" if (latest and latest.free_cash_flow is not None) else "provider_mixed"
        # With an unusable currency basis only same-period statement pairs are comparable.
        amount = latest.free_cash_flow if (latest and latest.free_cash_flow is not None) else (None if basis.currency_blocked else free)
        revenue = latest.total_revenue if (latest and latest.total_revenue is not None) else (
            None if basis.currency_blocked else info.get("totalRevenue")
        )
        margin_pct = round((amount / revenue) * 100.0, 2) if (amount is not None and revenue is not None and revenue > 0) else None

    cagr_3y = None
    if len(basis.periods) >= 4:
        now, before = basis.periods[0].free_cash_flow, basis.periods[3].free_cash_flow
        if now is not None and before is not None and now > 0 and before > 0:
            cagr_3y = round((((now / before) ** (1.0 / 3.0)) - 1.0) * 100.0, 2)

    if trailing and trailing.operating_cash_flow is not None and trailing.net_income and trailing.net_income > 0:
        to_net_income = round(trailing.operating_cash_flow / trailing.net_income, 2)
    else:
        amount = latest.operating_cash_flow if (latest and latest.operating_cash_flow is not None) else operating
        profit = latest.net_income if latest else None
        to_net_income = round(amount / profit, 2) if (amount is not None and profit is not None and profit > 0) else None
    return CashFlow(
        free=free, yield_pct=yield_pct, margin_pct=margin_pct, margin_basis=margin_basis, cagr_3y=cagr_3y,
        operating=operating, operating_to_net_income=to_net_income,
    )


def _tax_rate(basis: Basis, market: str) -> Tuple[float, Optional[str]]:
    """The rate paid, unless a one-off moved it outside 5%-35%."""
    statutory = 0.21 if market == "US" else 0.20
    tax = basis.latest.tax_expense if basis.latest else None
    pretax_income = basis.latest.income_before_tax if basis.latest else None
    if tax is None or pretax_income is None or pretax_income <= 0:
        return statutory, None
    paid = tax / pretax_income
    return (paid, None) if 0.05 <= paid <= 0.35 else (statutory, "tax_policy:normalized_statutory")


def _returns_on_capital(
    basis: Basis, operating_income: Optional[float], tax_rate: float,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    """ROIC on all capital, for scores and display; the return that new capital earns, for the value; and its note."""
    latest, info = basis.latest, basis.info
    roic_pct = on_operating_capital = None
    all_equity = (
        (latest.stockholders_equity if latest else None) or info.get("totalStockholderEquity") or info.get("stockholderEquity")
    )
    # Invested capital comes from the same fiscal year-end as the operating income; current
    # provider debt/cash is used only when that balance sheet is incomplete.
    if latest and latest.total_debt is not None and latest.stockholders_equity is not None and latest.cash_and_equivalents is not None:
        debt = latest.total_debt_with_leases if latest.total_debt_with_leases is not None else latest.total_debt
        equity, cash = latest.stockholders_equity, latest.cash_and_equivalents
    else:
        debt, equity, cash = basis.total_debt, all_equity, basis.cash
    # ROIC mixes statement income with info debt/cash, so it needs a usable currency basis.
    if operating_income is not None and not basis.currency_blocked:
        nopat = operating_income * (1.0 - tax_rate)
        if debt is not None and equity is not None and cash is not None:
            invested = debt + equity - cash
            if invested > 0:
                roic_pct = round((nopat / invested) * 100.0, 2)
            elif latest and latest.total_assets and latest.current_liabilities:
                # Net Cash Tech Company: Use Operating Invested Capital (Total Assets - Current Liabilities)
                invested = latest.total_assets - latest.current_liabilities
                if invested > 0:
                    roic_pct = round((nopat / invested) * 100.0, 2)
        elif all_equity is not None and all_equity > 0:
            roic_pct = round((nopat / all_equity) * 100.0, 2)
        # Organic growth earns on operating capital: goodwill and acquired intangibles are the
        # price of past acquisitions, so ROIC including them understates the return on new
        # capital and g / ROIC eats most of a serial acquirer's NOPAT. Same-year EBITA
        # (operating income + acquired-intangible amortisation) is the matching numerator.
        if latest and (latest.goodwill or latest.other_intangible_assets):
            # When acquired intangibles exceed the remaining book capital (ROP-style roll-ups),
            # excluding them leaves nothing to divide by; fall back to excluding goodwill only.
            capital = (to_dec(debt), to_dec(equity), to_dec(cash), to_dec(latest.goodwill))
            operating_capital = (
                operating_invested_capital(*capital, to_dec(latest.other_intangible_assets)) or operating_invested_capital(*capital)
            )
            if operating_capital is not None:
                before_amortization = Decimal(str(operating_income + (latest.amortization_of_intangibles or 0.0)))
                after_tax = before_amortization * (Decimal("1") - Decimal(str(tax_rate)))
                on_operating_capital = float((after_tax / operating_capital * Decimal("100")).quantize(Decimal("0.01")))
    if is_managed_care(info.get("industry")):
        # Premium growth needs statutory capital: with goodwill removed, operating capital is
        # near zero (ELV ROIC ~680 %) and growth would look free. Price it on ROE instead.
        if basis.roe_pct is not None and basis.roe_pct > 0:
            return roic_pct, round(basis.roe_pct, 2), "reinvestment_on_regulatory_equity:dcf"
        flag: Optional[str] = "regulatory_equity_roe_unavailable:dcf"
    else:
        flag = "roic_operating_capital_reinvestment:dcf" if on_operating_capital is not None else None
    return roic_pct, on_operating_capital if on_operating_capital is not None else roic_pct, flag
