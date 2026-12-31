"""How risky the portfolio is as a whole: concentration, industries, currencies, swings and the cost of the orders."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Literal, Optional, Tuple

from core.portfolio.sector_taxonomy import is_industry
from core.portfolio.security_identity import is_coop
from core.portfolio.stock_cap import StockCap
from core.portfolio_advisory.advice.holding import Holding, above_zero
from core.portfolio_advisory.advice.inputs import Buckets, Cash, extract, look_through_exposures
from core.portfolio_advisory.advice.orders import Advice
from core.portfolio_advisory.advice.overall_risk import OverallRisk
from core.portfolio_advisory.friction import estimate_order_friction
from core.portfolio_advisory.guardrails import check_look_through_concentration_cap, safe_decimal
from core.portfolio_advisory.models import (
    AdvisoryActionCode,
    DataAnomalyWarning,
    HoldingAdvisoryItem,
    PortfolioRiskRadar,
)
from core.portfolio_advisory.risk_parity import compute_bucket_active_share_pct, compute_risk_contributions_and_parity

_BUYS = (
    AdvisoryActionCode.ACCUMULATE_NOW,
    AdvisoryActionCode.ACCUMULATE_ON_DIP,
    AdvisoryActionCode.BREAKOUT_BUY,
    AdvisoryActionCode.INITIATE_WATCHLIST,
)


@dataclass(frozen=True)
class Concentration:
    hhi: Optional[Decimal]
    effective_count: Optional[Decimal]
    top_1_pct: Decimal
    top_3_pct: Decimal
    top_5_pct: Decimal
    level: Literal["LOW", "MODERATE", "HIGH"]


def summarize_risk(
    advice: Advice,
    holdings: List[Holding],
    *,
    buckets: Buckets,
    cash: Cash,
    risk: OverallRisk,
    fx_rate: Optional[Decimal],
    look_through_summary: Optional[Any],
    looks_through_funds: bool,
    warnings: List[DataAnomalyWarning],
) -> PortfolioRiskRadar:
    """The figures of the whole portfolio; also puts the share of the risk and the cost of its order on each holding."""
    crowded, sectors_warning = _crowded_industries(
        look_through_summary, _industries_thb(holdings), risk.total_nav_thb, any(h.asset_class in ("FUND", "ETF") for h in holdings)
    )
    if sectors_warning and looks_through_funds:
        warnings.append(sectors_warning)
    concentration = measure_concentration(advice.items)

    weights, volatilities, estimated = _note_volatility(advice.items, holdings)
    shares = compute_risk_contributions_and_parity(weights=weights, volatilities=volatilities)
    for item in advice.items:
        item.risk_contribution_pct = (
            shares.risk_contributions_pct.get(item.symbol) if shares.risk_contribution_status == "AVAILABLE" else None
        )
    _note_friction(advice, holdings)

    has_active_share = risk.total_nav_thb > Decimal("0") and bool(buckets.target_pct)
    drawdown = risk.drawdown
    return PortfolioRiskRadar(
        weighted_beta=_weighted_beta(advice, holdings),
        sector_crowding=crowded,
        fx_exposure_pct=_currency_split(holdings, cash, risk.total_nav_thb, fx_rate),
        purpose_bucket_drift=risk.bucket_drift_pct,
        unassigned_holdings_value_thb=buckets.unassigned_thb,
        unassigned_holdings_nav_pct=risk.unassigned_nav_pct,
        unassigned_drift_guard_active=risk.too_much_unassigned,
        hhi=concentration.hhi,
        effective_holdings_count=concentration.effective_count,
        top_1_weight_pct=concentration.top_1_pct,
        top_3_weight_pct=concentration.top_3_pct,
        top_5_weight_pct=concentration.top_5_pct,
        concentration_risk_level=concentration.level,
        bucket_active_share_pct=(
            compute_bucket_active_share_pct(risk.bucket_pct_unrounded, buckets.target_pct) if has_active_share else None
        ),
        bucket_active_share_status="AVAILABLE" if has_active_share else "UNAVAILABLE",
        risk_contributions_pct=shares.risk_contributions_pct,
        inverse_vol_weights_pct=shares.inverse_vol_weights_pct,
        total_portfolio_volatility_pct=(
            shares.total_portfolio_volatility_pct if shares.risk_contribution_status != "NO_ACTIVE_ASSETS" else None
        ),
        risk_contribution_status=shares.risk_contribution_status,
        volatility_estimated_symbols=estimated,
        drawdown_pct=drawdown.drawdown_pct if drawdown.is_peak_available else None,
        drawdown_posture_tier=drawdown.posture_tier.value,
        drawdown_status=drawdown.status,
        drawdown_hurdle_adjustment=drawdown.hurdle_adjustment,
        drawdown_action_restrictions=list(drawdown.action_restrictions),
    )


def look_through_warnings(look_through_summary: Optional[Any], stock_cap: StockCap) -> List[DataAnomalyWarning]:
    """Stocks above the cap when the part inside the funds counts too."""
    found = []
    for exposure in look_through_exposures(look_through_summary) if look_through_summary else []:
        cap = stock_cap.for_asset(str(extract(exposure, "asset_type", "EQUITY")))
        is_breach, warning = check_look_through_concentration_cap(exposure, cap_threshold_pct=cap.pct)
        if is_breach and warning:
            found.append(warning)
    return found


def _has_market_risk(asset_type: str) -> bool:
    """Cash and cooperative shares keep their value, so they are no part of concentration or volatility."""
    return not asset_type.lower().startswith("cash") and not is_coop(asset_type)


def _weighted_beta(advice: Advice, holdings: List[Holding]) -> Optional[Decimal]:
    value_thb = sum((holdings[idx].value_thb for idx in advice.betas), Decimal("0"))
    if value_thb <= Decimal("0"):
        return None
    total = sum((beta * holdings[idx].value_thb for idx, beta in advice.betas.items()), Decimal("0"))
    return safe_decimal(total / value_thb, quantum="0.01")


def _industries_thb(holdings: List[Holding]) -> Dict[str, Decimal]:
    values: Dict[str, Decimal] = {}
    for h in holdings:
        if h.sector != "Other" and h.asset_class in ("EQUITY", "REIT"):
            values[h.sector] = values.get(h.sector, Decimal("0")) + h.value_thb
    return values


def _currency_split(holdings: List[Holding], cash: Cash, total_nav_thb: Decimal, fx_rate: Optional[Decimal]) -> Dict[str, Decimal]:
    if total_nav_thb <= Decimal("0"):
        return {"THB": Decimal("100"), "USD": Decimal("0")}
    values: Dict[str, Decimal] = {"THB": cash.thb, "USD": cash.usd_in_thb(fx_rate)}
    for h in holdings:
        values[h.currency_group] = values.get(h.currency_group, Decimal("0")) + h.value_thb
    return {
        group: safe_decimal(value / total_nav_thb * Decimal("100"), quantum="0.1")
        for group, value in values.items()
        if value > Decimal("0") or group in ("THB", "USD")
    }


def measure_concentration(items: List[HoldingAdvisoryItem]) -> Concentration:
    """HHI and the number of holdings it equals; the largest weights are of the whole portfolio, cash included."""
    invested = [h for h in items if _has_market_risk(h.asset_type) and h.current_value_thb > Decimal("0")]
    total = sum((h.current_value_thb for h in invested), Decimal("0"))
    hhi: Optional[Decimal] = None
    count: Optional[Decimal] = None
    if total > Decimal("0"):
        squares = Decimal("0")
        for h in invested:
            share = h.current_value_thb / total
            squares += share * share
        hhi = safe_decimal(squares, quantum="0.0001")
        if hhi and hhi > Decimal("0"):
            count = safe_decimal(Decimal("1") / hhi, quantum="0.1")

    weights = sorted((h.current_weight_pct for h in invested), reverse=True)
    top_1, top_3, top_5 = (sum(weights[:n], Decimal("0")) for n in (1, 3, 5))
    level: Literal["LOW", "MODERATE", "HIGH"] = "LOW"
    if hhi is not None:
        if hhi >= Decimal("0.2500") or top_1 >= Decimal("20.0") or (count is not None and count < Decimal("4.0")):
            level = "HIGH"
        elif hhi >= Decimal("0.1500") or (count is not None and count < Decimal("8.0")) or top_3 >= Decimal("50.0"):
            level = "MODERATE"
    return Concentration(hhi, count, top_1, top_3, top_5, level)


def _note_volatility(
    items: List[HoldingAdvisoryItem], holdings: List[Holding],
) -> Tuple[Dict[str, Decimal], Dict[str, Decimal], List[str]]:
    """Value and yearly swing of each symbol, and the symbols whose swing is only assumed."""
    values: Dict[str, Decimal] = {}
    volatilities: Dict[str, Decimal] = {}
    estimated: set[str] = set()
    for item, h in zip(items, holdings):
        if not item.symbol or item.current_value_thb <= Decimal("0") or not _has_market_risk(item.asset_type):
            continue
        values[item.symbol] = values.get(item.symbol, Decimal("0")) + item.current_value_thb
        observed = above_zero(h.analysis.volatility_pct if h.analysis is not None else None, "0.0001")
        item.is_volatility_estimated = observed is None
        if observed is not None:
            volatilities[item.symbol] = observed
            item.volatility_pct = observed.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            item.volatility_source = "observed"
            continue
        volatilities.setdefault(item.symbol, Decimal("20.0"))
        estimated.add(item.symbol)
        item.volatility_pct = None
        item.volatility_source = "estimated_default"
        note = "Observed volatility unavailable; using 20.0% estimated default for risk parity weighting."
        if note not in item.data_warnings:
            item.data_warnings.append(note)
    return values, volatilities, sorted(estimated)


def _note_friction(advice: Advice, holdings: List[Holding]) -> None:
    """What fees and the thinness of the market cost each order."""
    for idx, (item, h) in enumerate(zip(advice.items, holdings)):
        if not item.lot_sizing or item.lot_sizing.amount_native <= Decimal("0"):
            continue
        analysis = h.analysis
        friction = estimate_order_friction(
            market=advice.markets.get(idx, "US" if item.market == "US" else "TH"),
            action_side="BUY" if item.action_code in _BUYS else "SELL",
            order_amount_native=item.lot_sizing.amount_native,
            adtv_native=above_zero(analysis.daily_traded_value if analysis is not None else None, "0.01"),
            annualized_volatility_pct=above_zero(analysis.volatility_pct if analysis is not None else None, "0.0001"),
        )
        item.estimated_friction_bps = friction.total_friction_bps
        if friction.liquidity_warning and friction.liquidity_warning not in item.data_warnings:
            item.data_warnings.append(friction.liquidity_warning)


def _crowded_industries(
    look_through_summary: Any, direct_thb: Dict[str, Decimal], total_nav_thb: Decimal, holds_funds: bool,
) -> Tuple[Dict[str, Decimal], Optional[DataAnomalyWarning]]:
    """Industries above 30% of the portfolio, funds included, and a warning when the funds' part is not known."""
    sectors = extract(look_through_summary, "sector_exposure", []) or [] if look_through_summary else []
    if sectors:
        weights = {
            str(extract(s, "sector_name")): Decimal(str(extract(s, "weight_pct", 0)))
            for s in sectors if is_industry(str(extract(s, "sector_name")))
        }
    else:
        weights = {k: v / total_nav_thb * Decimal("100") for k, v in direct_thb.items()} if total_nav_thb > Decimal("0") else {}
    crowded = {k: safe_decimal(v, quantum="0.1") for k, v in weights.items() if v > Decimal("30.0")}

    known = (extract(extract(look_through_summary, "coverage"), "sector_coverage") or 0) if sectors else 0
    if not holds_funds or Decimal(str(known)) >= Decimal("99"):
        return crowded, None
    return crowded, DataAnomalyWarning(
        guardrail_code="FUND_SECTORS_INCOMPLETE",
        ticker="PORTFOLIO",
        message=f"รู้อุตสาหกรรมของเงินในกองทุนเพียง {Decimal(str(known)):.0f}% สัดส่วนรายอุตสาหกรรมจริงอาจสูงกว่าที่แสดง",
        severity="info",
        remedy_hint="Refresh the funds' holdings.",
    )
