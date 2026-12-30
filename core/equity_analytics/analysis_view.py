"""What the rest of the program may read from the analysis of one stock.

A figure that can be had in more than one way (our own valuation, the margin, the sector) is chosen here and only here,
so that two pages cannot give two answers about one stock. The maker takes a checked analysis and reads it by attribute:
a name that the analysis does not have is an error, never a silent gap.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Mapping, Optional

_NO_SECTOR = "General"  # the name of the figures that fit any company


@dataclass(frozen=True)
class OwnValuation:
    """Three figures of one model of ours, never mixed with those of another model or of the analysts."""

    upside_pct: Decimal
    target_price: Decimal
    method: str
    is_12_months_ahead: bool


@dataclass(frozen=True)
class WarningSign:
    """What would prove the reasons to own the stock wrong."""

    sign_id: str
    metric_name: str
    threshold: Optional[Decimal]


@dataclass(frozen=True)
class AnalysisView:
    ticker: str
    market: str
    company_name: Optional[str] = None
    sector: Optional[str] = None
    analysis_date: str = ""
    base_case_summary: str = ""

    price: Optional[Decimal] = None
    valuation: Optional[OwnValuation] = None
    bear_case_value: Optional[Decimal] = None

    revenue_growth_pct: Optional[Decimal] = None
    operating_margin_pct: Optional[Decimal] = None
    fcf_margin_pct: Optional[Decimal] = None
    f_score: Optional[Decimal] = None
    composite_score: Optional[Decimal] = None

    action_stance: Optional[str] = None
    action_stance_reason: Optional[str] = None
    core_conviction: Optional[Decimal] = None
    business_conviction: Optional[Decimal] = None

    price_stage: Optional[str] = None
    stop_loss: Optional[Decimal] = None
    buy_zone_min: Optional[Decimal] = None
    buy_zone_max: Optional[Decimal] = None

    beta: Optional[Decimal] = None
    volatility_pct: Optional[Decimal] = None
    daily_traded_value: Optional[Decimal] = None  # average of 20 days, in the currency of the listing

    warning_signs: tuple[WarningSign, ...] = ()
    data_quality_flags: tuple[str, ...] = ()
    # Every plain number by its name in the analysis, for rules in which the user names the figure.
    figures: Mapping[str, Decimal] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def target_price_12m(self) -> Optional[Decimal]:
        return self.valuation.target_price if self.valuation and self.valuation.is_12_months_ahead else None

    @property
    def upside_12m_pct(self) -> Optional[Decimal]:
        return self.valuation.upside_pct if self.valuation and self.valuation.is_12_months_ahead else None


def _number(value: Any) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _price(signals: Any) -> Optional[Decimal]:
    if signals.raw_analysis_price is not None:
        return _number(signals.raw_analysis_price)
    market = signals.atomic_market_snapshot
    return _number(market.analysis_price) if market is not None else None


def _valuation(signals: Any) -> Optional[OwnValuation]:
    """The upside to the analysts' target is no valuation of ours, so it never stands in."""
    ahead, today = signals.reverse_dcf_result, signals.dcf_result
    choices = []
    if ahead is not None and ahead.is_actionable:
        lender_method = f"{ahead.alternative_valuation_model}, 12-month target"
        choices += [
            (ahead.upside_12m_pct, ahead.target_price_12m, "Reverse DCF, 12-month target", True),
            (ahead.alternative_upside_12m_pct, ahead.alternative_target_price_12m, lender_method, True),
        ]
    base = today.scenarios.get("base") if today is not None else None
    if base is not None and today.is_actionable:
        choices.append((base.upside_pct, base.target_price, "DCF base case, value today", False))
    for raw_upside, raw_target, method, is_ahead in choices:
        upside, target = _number(raw_upside), _number(raw_target)
        if upside is not None and target is not None:
            return OwnValuation(upside, target, method, is_ahead)
    return None


def _operating_margin(signals: Any) -> Optional[Decimal]:
    # A gain that comes once would hide a business that earns less
    margin = signals.operating_margin_without_one_off_gain or signals.gaap_operating_margin
    return _number(margin.value_pct) if margin is not None else None


def _sector(signals: Any) -> Optional[str]:
    named = signals.peer_sector or (signals.sector_kpis or {}).get("sector_name")
    return named if named and named != _NO_SECTOR else None


def view_of(signals: Any, *, analysis_date: str = "", base_case_summary: str = "") -> AnalysisView:
    """``signals`` is a checked analysis: an object with the attributes of ``QuantSignals``."""
    scorecard, setup, today = signals.deterministic_scorecard, signals.tactical_setup, signals.dcf_result
    bear = today.scenarios.get("bear") if today is not None else None
    numbers = {name: _number(value) for name, value in signals if isinstance(value, (int, float))}
    return AnalysisView(
        ticker=signals.ticker,
        market=signals.market,
        company_name=signals.company_name,
        sector=_sector(signals),
        analysis_date=analysis_date,
        base_case_summary=base_case_summary,
        price=_price(signals),
        valuation=_valuation(signals),
        bear_case_value=_number(bear.target_price) if bear is not None else None,
        revenue_growth_pct=_number(signals.revenue_growth_yoy_pct),
        operating_margin_pct=_operating_margin(signals),
        fcf_margin_pct=_number(signals.fcf_margin_pct),
        f_score=_number(signals.piotroski_breakdown.f_score) if signals.piotroski_breakdown is not None else None,
        composite_score=_number(signals.composite_score),
        action_stance=scorecard.action_stance if scorecard is not None else None,
        action_stance_reason=scorecard.action_stance_reason if scorecard is not None else None,
        core_conviction=_number(scorecard.core_conviction_score) if scorecard is not None else None,
        business_conviction=_number(scorecard.business_conviction_score) if scorecard is not None else None,
        price_stage=setup.price_stage if setup is not None else None,
        stop_loss=_number(setup.invalidation_stop_loss) if setup is not None else None,
        buy_zone_min=_number(setup.buy_zone_min) if setup is not None else None,
        buy_zone_max=_number(setup.buy_zone_max) if setup is not None else None,
        beta=_number(signals.beta),
        volatility_pct=_number(signals.volatility_pct),
        daily_traded_value=_number(signals.adtv_local_currency),
        warning_signs=tuple(
            WarningSign(s.falsifier_id, s.metric_name, _number(s.threshold_value)) for s in signals.thesis_falsifiers
        ),
        data_quality_flags=tuple(signals.data_quality_flags),
        figures=MappingProxyType({name: number for name, number in numbers.items() if number is not None}),
    )
