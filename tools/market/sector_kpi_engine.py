"""Declarative Sector KPI & Multi-Period Forensics Engine (Phase 3 & v3.1).

Computes sector-specific operating metrics (SaaS Rule of 40, Retail Working Capital Days,
Banking ROE/NIM, Semi Gross Margins & CapEx Intensity, Energy FCF Conversion)
from multi-period financial statements without penalizing unavailable operational data.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Callable, Literal, Optional
from pydantic import BaseModel, Field

from schemas.micro_quant_schemas import DataStatus
from tools.market.financial_autopsy import FinancialAutopsyPeriod


def _gross_margin_percent(gross_profit: Any, revenue: Any) -> Optional[Decimal]:
    if gross_profit is None or revenue is None:
        return None
    try:
        gross_profit_decimal = Decimal(str(gross_profit))
        revenue_decimal = Decimal(str(revenue))
        if not gross_profit_decimal.is_finite() or not revenue_decimal.is_finite() or revenue_decimal <= 0:
            return None
        return gross_profit_decimal / revenue_decimal * Decimal("100")
    except (InvalidOperation, TypeError, ValueError):
        return None


class SectorKPIItem(BaseModel):
    name: str
    value: Optional[float]
    unit: str  # "%", "days", "x", "USD"
    benchmark: Optional[str] = None
    status: DataStatus = "available"
    period_basis: Optional[Literal["annual", "quarterly", "ttm", "unknown"]] = None


class SectorKPISummary(BaseModel):
    sector_name: str
    kpis: list[SectorKPIItem] = Field(default_factory=list)
    sector_health_score: Optional[float] = None  # 0 - 100
    status: DataStatus = "available"
    flags: list[str] = Field(default_factory=list)


def _gross_margin_period(
    ttm: Optional[FinancialAutopsyPeriod], latest: Optional[FinancialAutopsyPeriod],
) -> Optional[FinancialAutopsyPeriod]:
    """Not every company files a gross profit; the year has the one that the usual source works out."""
    has_none_filed = ttm is not None and ttm.source == "sec" and ttm.gross_profit is None
    return latest if ttm is None or has_none_filed else ttm


Period = Optional[FinancialAutopsyPeriod]
Basis = Literal["annual", "quarterly", "ttm", "unknown"]


@dataclass(frozen=True)
class Reports:
    latest: FinancialAutopsyPeriod
    before: Period
    last_twelve_months: Period
    newest_first: list[FinancialAutopsyPeriod]

    def twelve_months_or_latest(self, *needed: Callable[[Period], Optional[float]], with_sales: bool = False) -> FinancialAutopsyPeriod:
        """Every figure of one KPI has to come from the same period."""
        ttm = self.last_twelve_months
        if ttm and all(figure(ttm) is not None for figure in needed) and (not with_sales or (_revenue(ttm) or 0) > 0):
            return ttm
        return self.latest


# The figures of one sector, and the points of those that count for its health.
Judged = tuple[list[SectorKPIItem], list[float]]


def _revenue(period: Period) -> Optional[float]:
    return period.total_revenue if period is not None else None


def _capex(period: Period) -> Optional[float]:
    return period.capital_expenditure


def _free_cash_flow(period: Period) -> Optional[float]:
    return period.free_cash_flow


def _operating_cash_flow(period: Period) -> Optional[float]:
    return period.operating_cash_flow


def _period_basis(period: FinancialAutopsyPeriod) -> Basis:
    return period.period_type if period.period_type in ("annual", "quarterly", "ttm") else "unknown"


def _percent(part: Optional[float], whole: Optional[float]) -> Optional[float]:
    return (part / whole * 100.0) if (part is not None and whole and whole > 0) else None


def _item(name: str, value: Optional[float], benchmark: str, unit: str = "%", **more: Any) -> SectorKPIItem:
    return SectorKPIItem(
        name=name, value=round(value, 1) if value is not None else None, unit=unit, benchmark=benchmark,
        status="available" if value is not None else "unavailable", **more,
    )


def _gross_margin(reports: Reports, name: str, benchmark: str) -> tuple[SectorKPIItem, Optional[Decimal]]:
    """Must use one period basis; a partial TTM gross profit stays unavailable."""
    source = _gross_margin_period(reports.last_twelve_months, reports.latest)
    margin = _gross_margin_percent(source.gross_profit, _revenue(source))
    shown = float(margin.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)) if margin is not None else None
    return _item(name, shown, benchmark, period_basis=_period_basis(source)), margin


def _financials(reports: Reports) -> Judged:
    latest, scores = reports.latest, []
    equity = latest.stockholders_equity or None
    roe = _percent(latest.net_income, equity)
    if roe is not None:
        scores.append(95.0 if roe >= 15.0 else (75.0 if roe >= 10.0 else 45.0))
    net_margin = _percent(latest.net_income, _revenue(latest))
    if net_margin is not None:
        scores.append(90.0 if net_margin >= 30.0 else (75.0 if net_margin >= 20.0 else 45.0))
    buffer = _percent(equity, latest.total_assets)
    if buffer is not None:
        scores.append(90.0 if buffer >= 10.0 else (75.0 if buffer >= 7.0 else 40.0))
    return [
        _item("Return on Equity (ROE %)", roe, ">= 12% healthy bank ROE"),
        _item("Net Profit Margin (%)", net_margin, ">= 25% strong banking margin"),
        _item("Equity-to-Assets Capital Buffer (%)", buffer, ">= 8% solid capital buffer"),
    ], scores


def _semiconductors(reports: Reports) -> Judged:
    scores = []
    gross, margin = _gross_margin(reports, "Gross Margin (%)", ">= 50% fabless/semi moat")
    if margin is not None:
        scores.append(95.0 if margin >= Decimal("55.0") else (75.0 if margin >= Decimal("40.0") else 45.0))
    intensity = _capex_intensity(reports)
    if intensity is not None:
        scores.append(90.0 if intensity <= 20.0 else (75.0 if intensity <= 35.0 else 50.0))
    source = reports.twelve_months_or_latest(_free_cash_flow, _operating_cash_flow)
    conversion = _percent(_free_cash_flow(source), _operating_cash_flow(source))
    if conversion is not None:
        scores.append(90.0 if conversion >= 60.0 else (75.0 if conversion >= 40.0 else 45.0))
    return [
        gross,
        _item("CapEx Intensity (CapEx / Revenue %)", intensity, "< 20% asset-light / 20-35% foundry"),
        _item("FCF Conversion (FCF / OCF %)", conversion, ">= 50% strong cash conversion"),
    ], scores


def _capex_intensity(reports: Reports) -> Optional[float]:
    source = reports.twelve_months_or_latest(_capex, with_sales=True)
    spent = _capex(source)
    return _percent(abs(spent) if spent is not None else None, _revenue(source))


def _real_estate(reports: Reports) -> Judged:
    latest, scores = reports.latest, []
    source = reports.twelve_months_or_latest(_operating_cash_flow, with_sales=True)
    cash_margin = _percent(_operating_cash_flow(source), _revenue(source))
    if cash_margin is not None:
        scores.append(90.0 if cash_margin >= 45.0 else (70.0 if cash_margin >= 25.0 else 40.0))
    paid = abs(latest.dividends_paid) if latest.dividends_paid is not None else None
    coverage = _percent(paid, _operating_cash_flow(latest))
    if coverage is not None:
        scores.append(90.0 if coverage <= 85.0 else (70.0 if coverage <= 100.0 else 35.0))
    return [
        _item("Operating Cash Flow Margin (OCF / Revenue %)", cash_margin, ">= 40% strong rental cash flow"),
        _item("Dividend / OCF Coverage (%)", coverage, "<= 90% sustainable distribution"),
    ], scores


def _software(reports: Reports) -> Judged:
    """Rule of 40: annual revenue growth and the free cash flow margin, in percent."""
    scores = []
    source = reports.twelve_months_or_latest(_free_cash_flow, with_sales=True)
    cash_margin = _percent(_free_cash_flow(source), _revenue(source))
    years = [p for p in reports.newest_first if p.period_type not in ("quarterly", "ttm")]
    this_year, last_year = years[:2] if len(years) >= 2 else (reports.latest, reports.before)
    sales, sales_before, growth = _revenue(this_year), _revenue(last_year), 0.0
    if sales_before and sales_before > 0 and sales is not None:
        growth = ((sales - sales_before) / sales_before) * 100.0
    rule_of_40 = round(cash_margin + growth, 1) if cash_margin is not None else None
    if rule_of_40 is not None:
        scores.append(100.0 if rule_of_40 >= 40.0 else (80.0 if rule_of_40 >= 25.0 else 50.0))
    gross, margin = _gross_margin(reports, "Subscription / Gross Margin", ">= 70% for pure software")
    if margin is not None:
        scores.append(90.0 if margin >= Decimal("70.0") else (70.0 if margin >= Decimal("50.0") else 40.0))
    return [_item("Rule of 40 (Growth + FCF Margin)", rule_of_40, ">= 40% is Elite SaaS"), gross], scores


def _consumer_goods(reports: Reports) -> Judged:
    latest = reports.latest
    sales, gross_profit, inventory = _revenue(latest), latest.gross_profit, latest.inventory
    cost_of_sales = (sales - gross_profit) if (sales and gross_profit) else None
    days = round((inventory / cost_of_sales) * 365.0, 1) if (inventory and cost_of_sales and cost_of_sales > 0) else None
    scores = [90.0 if days <= 60.0 else (70.0 if days <= 100.0 else 40.0)] if days is not None else []
    return [_item("Days Inventory Outstanding (DIO)", days, "< 60 days optimal", unit="days")], scores


def _energy_and_industry(reports: Reports) -> Judged:
    source = reports.twelve_months_or_latest(_free_cash_flow, _operating_cash_flow)
    conversion = _percent(_free_cash_flow(source), _operating_cash_flow(source))
    conversion = round(conversion, 1) if conversion is not None else None
    scores = [95.0 if conversion >= 60.0 else (75.0 if conversion >= 40.0 else 45.0)] if conversion is not None else []
    return [
        _item("FCF Conversion (FCF / OCF)", conversion, ">= 60% indicates disciplined CapEx"),
        _item("CapEx Intensity (CapEx / Revenue)", _capex_intensity(reports), "10-25% typical for E&P"),
    ], scores


def _other_business(reports: Reports) -> Judged:
    ttm = reports.last_twelve_months
    told = ttm and (ttm.ebit is not None or ttm.operating_income is not None) and (_revenue(ttm) or 0) > 0
    source = ttm if told else reports.latest
    reported = source.operating_income
    margin = _percent(reported if reported is not None else source.ebit, _revenue(source))
    scores = [90.0 if margin >= 20.0 else (75.0 if margin >= 10.0 else 40.0)] if margin is not None else []
    name = "Operating Margin (GAAP)" if reported is not None else "Operating (EBIT) Margin"
    return [_item(name, margin, ">= 15% healthy", period_basis=_period_basis(source))], scores


# The first line with a word of the industry or the sector in it decides.
SECTORS: tuple[tuple[tuple[str, ...], Callable[[Reports], Judged]], ...] = (
    (("financial", "bank", "insurance"), _financials),
    (("semiconductor", "semi", "hardware"), _semiconductors),
    (("real estate", "reit", "property"), _real_estate),
    (("tech", "software", "saas", "internet", "cloud"), _software),
    (("retail", "consumer", "goods", "commerce"), _consumer_goods),
    (("energy", "oil", "gas", "mining", "utility", "industrial"), _energy_and_industry),
)


def _newest_first(periods: list[FinancialAutopsyPeriod]) -> list[FinancialAutopsyPeriod]:
    if all(p.fiscal_period_end for p in periods):
        return sorted(periods, key=lambda p: str(p.fiscal_period_end), reverse=True)
    return list(periods)  # in financial_autopsy.py the first one is typically the latest


def compute_sector_kpis(
    sector: str,
    periods: list[FinancialAutopsyPeriod],
    *,
    industry: Optional[str] = None,
    ttm_period: Optional[FinancialAutopsyPeriod] = None,
) -> SectorKPISummary:
    """Computes declarative sector KPIs from multi-period financial autopsy statements."""
    if not periods and ttm_period is None:
        return SectorKPISummary(
            sector_name=sector or industry or "Unknown",
            kpis=[],
            sector_health_score=None,
            status="unavailable",
            flags=["insufficient_financial_periods"],
        )
    newest_first = _newest_first(periods or [])
    reports = Reports(
        latest=newest_first[0] if newest_first else ttm_period,
        before=newest_first[1] if len(newest_first) >= 2 else None,
        last_twelve_months=ttm_period,
        newest_first=newest_first,
    )
    words = f"{industry or ''} {sector or ''}".strip().lower()
    judge = next((judge for keys, judge in SECTORS if any(key in words for key in keys)), _other_business)
    kpis, scores = judge(reports)
    return SectorKPISummary(
        sector_name=sector or industry or "General",
        kpis=kpis,
        sector_health_score=round(sum(scores) / len(scores), 1) if scores else None,
        status="available",
        flags=[],
    )
