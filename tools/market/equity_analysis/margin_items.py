"""The operating margins shown side by side, each with its period and where it comes from."""
from __future__ import annotations

from typing import Any, Dict, Optional

from schemas.micro_quant_schemas import MarginMetricItem
from tools.market.equity_analysis.basis import Basis
from tools.market.financial_autopsy import FinancialAutopsyPeriod


def margin_items(basis: Basis, guidance: Any, lasting_operating_income: Optional[float], as_of_date: str) -> Dict[str, Any]:
    """The fields of ``QuantSignals`` about margins, by name."""
    filed = _filed(basis)
    without_gain = _without_one_off_gain(basis, filed, lasting_operating_income)
    guided = _guided(guidance)
    if without_gain:
        used = "TTM GAAP Operating Margin without a one-off gain"
    elif filed:
        used = "Standardized TTM GAAP Operating Margin"
    else:
        used = "Non-GAAP Guidance Margin" if guided else "Vendor EBIT Proxy"
    return {
        "gaap_operating_margin": filed,
        "operating_margin_before_special_items": _before_special_items(basis, filed),
        "operating_margin_without_one_off_gain": without_gain,
        "non_gaap_operating_margin": guided,
        "historical_gaap_operating_margin": _of_a_full_year(basis),
        "provider_ebit_margin": _of_the_provider(basis, as_of_date),
        "valuation_margin_source_used": used,
    }


def _pct(profit: float, revenue: float) -> float:
    return round((profit / revenue) * 100.0, 2)


def _has_margin(period: Optional[FinancialAutopsyPeriod]) -> bool:
    return bool(period and period.operating_income is not None and period.total_revenue and period.total_revenue > 0)


def _yahoo(period: FinancialAutopsyPeriod) -> str:
    return "Yahoo Finance, as filed" if period.operating_income_is_filed else "Yahoo Finance"


def _filed(basis: Basis) -> Optional[MarginMetricItem]:
    latest, trailing = basis.latest, basis.trailing
    if _has_margin(trailing):
        return MarginMetricItem(
            value_pct=_pct(trailing.operating_income, trailing.total_revenue),
            period_end=trailing.fiscal_period_end,
            period_type="ttm",
            definition=(
                "Standardized Rolling 4-Quarter TTM GAAP Operating Margin" if trailing.operating_income_is_filed
                else "Rolling 4-Quarter Operating Margin, special items may be left out"
            ),
            source_provenance="SEC, as filed" if trailing.source == "sec" else _yahoo(trailing),
        )
    if _has_margin(latest):
        return MarginMetricItem(
            value_pct=_pct(latest.operating_income, latest.total_revenue),
            period_end=latest.fiscal_period_end,
            period_type=latest.period_type or "annual",
            definition=(
                "Standardized Annual GAAP Operating Margin" if latest.operating_income_is_filed
                else "Annual Operating Margin, special items may be left out"
            ),
            source_provenance=_yahoo(latest),
        )
    return None


def _without_one_off_gain(
    basis: Basis, filed: Optional[MarginMetricItem], lasting_operating_income: Optional[float],
) -> Optional[MarginMetricItem]:
    trailing = basis.trailing
    if not (filed and filed.period_type == "ttm") or lasting_operating_income == trailing.operating_income:
        return None
    gain = basis.autopsy.one_off_gain
    return MarginMetricItem(
        value_pct=_pct(lasting_operating_income, trailing.total_revenue),
        period_end=trailing.fiscal_period_end,
        period_type="ttm",
        definition=(
            f"Operating margin used in the valuation: {gain.taken_out / 1e6:,.0f} million of a one-off gain of "
            f"{gain.reported / 1e6:,.0f} million in the period to {gain.period_end} is left out"
        ),
        source_provenance=f"SEC {gain.report}, filed {gain.filed_on}",
    )


def _before_special_items(basis: Basis, filed: Optional[MarginMetricItem]) -> Optional[MarginMetricItem]:
    if not filed:
        return None
    period = basis.trailing if filed.period_type == "ttm" else basis.latest
    if period.operating_income_before_special_items is None:
        return None
    before = _pct(period.operating_income_before_special_items, period.total_revenue)
    if abs(before - filed.value_pct) < 0.1:
        return None
    return MarginMetricItem(
        value_pct=before,
        period_end=filed.period_end,
        period_type=filed.period_type,
        definition="Operating margin without special items such as lawsuits and restructuring; not used in the valuation",
        source_provenance="Yahoo Finance",
    )


def _guided(guidance: Any) -> Optional[MarginMetricItem]:
    names = ("non_gaap_operating_margin_midpoint_pct", "non_gaap_operating_margin_pct")
    claims = (guidance.verified_claims if guidance else None) or []
    claim = next((c for c in claims if c.metric_name in names), None)
    if claim is None:
        return None
    return MarginMetricItem(
        value_pct=claim.numeric_value,
        period_end=guidance.fiscal_quarter,
        period_type="guidance_forward",
        definition="Non-GAAP Operating Margin Guidance",
        source_provenance=f"Earnings Call ({guidance.source_note_path})",
    )


def _of_a_full_year(basis: Basis) -> Optional[MarginMetricItem]:
    if len(basis.periods) < 2:
        return None
    year = next((p for p in basis.periods if p.period_type == "annual"), basis.periods[-1])
    if not (_has_margin(year) and year.operating_income):
        return None
    return MarginMetricItem(
        value_pct=_pct(year.operating_income, year.total_revenue),
        period_end=year.fiscal_period_end,
        period_type="annual",
        definition="Historical Annual Operating Margin",
        source_provenance=_yahoo(year),
    )


def _of_the_provider(basis: Basis, as_of_date: str) -> Optional[MarginMetricItem]:
    margin = basis.info.get("operatingMargins")
    if margin is None:
        return None
    return MarginMetricItem(
        value_pct=round(margin * 100.0, 2),
        period_end=as_of_date,
        period_type="ttm",
        definition="Vendor Reported EBIT/Operating Margin Proxy",
        source_provenance="Vendor Market Data",
    )
