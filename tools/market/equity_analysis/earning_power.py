"""What the value is built on: the revenue of a year, the margin earned on it, and how fast revenue grows."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
from typing import List, Optional

from schemas.micro_quant_schemas import HistoricalFinancialItem
from tools.market.equity_analysis.basis import Basis
from tools.market.equity_analysis.inputs import Surroundings
from tools.market.equity_analysis.numbers import to_dec
from tools.market.equity_analysis.quality import Quality
from tools.market.equity_analysis.scores import Scores
from tools.market.financial_autopsy import FinancialAutopsyPeriod, lasting_operating_income


@dataclass(frozen=True)
class Margin:
    pct: Optional[float]
    source_tier: Optional[str] = None
    period_type: Optional[str] = None
    fiscal_period: Optional[str] = None
    flags: tuple[str, ...] = ()
    name: str = ""  # as shown to people


@dataclass(frozen=True)
class EarningPower:
    base_revenue: float
    revenue_period_type: str
    trailing_operating_income: Optional[float]  # without a gain that comes once
    margin: Margin
    history: List[HistoricalFinancialItem]  # up to three full years, oldest first
    yearly_margins: List[Decimal]  # of every full year there is, oldest first
    revenue_growth_pct: Optional[float]
    flags: List[str]


def find_earning_power(basis: Basis, scores: Scores, quality: Quality, around: Surroundings) -> EarningPower:
    base_revenue, revenue_period_type = _base_revenue(basis)
    lasting = lasting_operating_income(basis.autopsy) if basis.autopsy else None
    margin = _margin(basis, lasting, revenue_period_type)
    history = _history(basis.periods)

    # Street growth = analyst revenue consensus (next FY vs current FY), not trailing quarter YoY.
    street = (around.revisions or {}).get("revenue_growth_next_year_pct")
    if street is not None and not math.isfinite(street):
        street = None
    return EarningPower(
        base_revenue=base_revenue, revenue_period_type=revenue_period_type, trailing_operating_income=lasting, margin=margin,
        history=history,
        yearly_margins=[
            to_dec(p.operating_income) / to_dec(p.total_revenue) * 100
            for p in sorted(basis.periods, key=lambda p: str(p.fiscal_period_end or ""))
            if p.period_type == "annual" and p.operating_income is not None and p.total_revenue and p.total_revenue > 0
        ],
        revenue_growth_pct=_revenue_growth(
            scores.growth.rates.get("revenue_growth_yoy_pct"), street, _fundamental_growth(basis, quality, history),
        ),
        flags=[*margin.flags, *(["revenue_consensus_unavailable:growth"] if street is None else [])],
    )


def _base_revenue(basis: Basis) -> tuple[float, str]:
    if basis.trailing and basis.trailing.total_revenue and basis.trailing.total_revenue > 0:
        return float(basis.trailing.total_revenue), "ttm"
    trailing = basis.info.get("totalRevenue")
    if trailing is not None and trailing > 0:
        return float(trailing), "ttm"
    if basis.latest and basis.latest.total_revenue and basis.latest.total_revenue > 0:
        return float(basis.latest.total_revenue), "annual"
    return 0.0, "unknown"


def _margin(basis: Basis, lasting: Optional[float], revenue_period_type: str) -> Margin:
    latest, trailing = basis.latest, basis.trailing
    provider = basis.info.get("operatingMargins") or None  # Yahoo writes 0 for a margin it does not know
    # Prioritize true SEC GAAP Operating Margin
    if trailing and trailing.operating_income is not None and trailing.total_revenue and trailing.total_revenue > 0:
        pct = round((lasting / trailing.total_revenue) * 100.0, 2)
        if lasting != trailing.operating_income:
            return Margin(
                pct, "filing_authoritative", "ttm", "TTM (GAAP 10-Q ไม่รวมกำไรครั้งเดียว)",
                name="TTM GAAP Operating Margin without a one-off gain",
            )
        return Margin(pct, "filing_authoritative", "ttm", "TTM (GAAP 10-Q)", name="Standardized TTM GAAP Operating Margin")
    if revenue_period_type == "ttm" and provider is not None:
        return Margin(round(provider * 100.0, 2), "primary_best_effort", "ttm", "TTM", name="Vendor EBIT Proxy")
    if latest and latest.total_revenue and latest.total_revenue > 0 and (latest.operating_income is not None or latest.ebit is not None):
        profit = latest.operating_income if latest.operating_income is not None else latest.ebit
        tier = latest.source_tier or basis.autopsy.source_tier or "unknown"
        period_type = latest.period_type or "unknown"
        flags = ()
        if latest.operating_income is None:
            flags = (
                *(("unknown_financial_source_tier:dcf",) if tier == "unknown" else ()),
                *(("unknown_financial_period_type:dcf",) if period_type == "unknown" else ()),
            )
        return Margin(
            round((profit / latest.total_revenue) * 100.0, 2), tier, period_type, latest.fiscal_period_end or "FY", flags,
            name="Annual EBIT Margin" if latest.operating_income is None else "Standardized Annual GAAP Operating Margin",
        )
    if provider is not None:
        return Margin(round(provider * 100.0, 2), "fallback", "ttm", "TTM", ("operating_margin_proxy:dcf",), "Vendor EBIT Proxy")
    return Margin(None, flags=("missing_operating_margin:dcf",))


def _history(periods: List[FinancialAutopsyPeriod]) -> List[HistoricalFinancialItem]:
    years = sorted([p for p in periods if p.period_type == "annual"][:3], key=lambda p: str(p.fiscal_period_end or ""))
    return [
        _history_item(year, years[i - 1] if i > 0 else None, len(years) - i)
        for i, year in enumerate(years) if (year.operating_income if year.operating_income is not None else year.ebit) is not None
    ]


def _history_item(year: FinancialAutopsyPeriod, before: Optional[FinancialAutopsyPeriod], ago: int) -> HistoricalFinancialItem:
    revenue = float(year.total_revenue or 0.0)

    def of_revenue(amount: Optional[float]) -> Optional[float]:
        return round((amount / revenue * 100.0), 2) if (amount is not None and revenue > 0) else None

    ebit = float(year.operating_income if year.operating_income is not None else year.ebit)
    growth = None
    if before and before.total_revenue and before.total_revenue > 0:
        growth = round(((revenue / float(before.total_revenue)) - 1.0) * 100.0, 2)
    capex, depreciation = _float(year.capital_expenditure), _float(year.depreciation)
    ratio, phase = None, "unavailable"
    if capex is not None and depreciation is not None and depreciation > 0:
        ratio = round(abs(capex) / abs(depreciation), 2)
        phase = (
            "aggressive_expansion" if ratio >= 1.5 else "sustainable_maintenance" if ratio >= 0.85 else "underinvestment_warning"
        )
    gross_profit, research, selling = map(_float, (year.gross_profit, year.research_and_development, year.selling_general_admin))
    return HistoricalFinancialItem(
        fiscal_year=(year.fiscal_period_end[:4] + "A") if year.fiscal_period_end else f"Y-{ago}A",
        revenue=revenue,
        revenue_growth_pct=growth,
        ebit=ebit,
        ebit_margin_pct=of_revenue(ebit) or 0.0,
        depreciation=depreciation,
        capex=capex,
        fcf=_float(year.free_cash_flow),
        gross_profit=gross_profit,
        gross_margin_pct=of_revenue(gross_profit),
        research_and_development=research,
        rd_pct_of_rev=of_revenue(research),
        selling_general_admin=selling,
        sga_pct_of_rev=of_revenue(selling),
        capex_to_depreciation_ratio=ratio,
        reinvestment_lifecycle_phase=phase,
    )


def _float(value: Optional[float]) -> Optional[float]:
    return float(value) if value is not None else None


def _fundamental_growth(basis: Basis, quality: Quality, history: List[HistoricalFinancialItem]) -> Optional[float]:
    """Historical net reinvestment rate x return on capital."""
    returns = next((r for r in (quality.roic_pct, basis.roe_pct) if r is not None and r > 0), None)
    newest = history[-1] if history else None
    if returns is None or newest is None or newest.capex is None or newest.depreciation is None or newest.ebit <= 0:
        return None
    nopat = newest.ebit * (1.0 - quality.tax_rate)
    reinvested = max(0.0, min(1.0, (abs(newest.capex) - abs(newest.depreciation)) / nopat))
    return round(reinvested * returns, 2)


def _revenue_growth(reported: Optional[float], street: Optional[float], fundamental: Optional[float]) -> Optional[float]:
    def bounded(growth: float) -> float:
        return max(min(growth, 45.0), -20.0)

    if street is not None and reported is not None:
        return round(0.5 * bounded(reported) + 0.5 * bounded(street), 2)
    if street is not None:
        return round(bounded(street), 2)
    if fundamental is not None and reported is not None:
        return round(0.5 * reported + 0.5 * fundamental, 2)
    return reported
