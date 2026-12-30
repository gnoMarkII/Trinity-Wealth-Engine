"""The five pillars, and the figures shown beside them that do not count in the composite score."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from tools.market.earnings_momentum import compute_earnings_revision_score
from tools.market.equity_analysis.basis import Basis
from tools.market.equity_analysis.inputs import Prices, Surroundings
from tools.market.equity_analysis.numbers import to_float
from tools.market.peer_valuation import compute_peer_relative_score
from tools.market.quant_engine import compute_amihud_illiquidity_20d_with_metadata, compute_growth_rates
from tools.market.quant_scoring import (
    compute_composite_score, compute_composite_score_waterfall, compute_dividend_score, compute_growth_score,
    compute_momentum_score, compute_price_target_outlook, compute_quality_score, compute_solvency_score,
    compute_trading_liquidity, compute_value_score,
)


@dataclass(frozen=True)
class Growth:
    rates: Dict[str, Optional[float]]
    rates_flags: List[str]
    recent: Optional[dict]
    score: Optional[float]
    flag: Optional[str]
    basis: str


@dataclass(frozen=True)
class Scores:
    value: Optional[float]
    value_flag: Optional[str]
    quality: Optional[float]
    quality_flag: Optional[str]
    growth: Growth
    momentum: Optional[float]
    momentum_flag: Optional[str]
    payout_ratio_pct: Optional[float]
    dividend: Optional[float]
    dividend_flag: Optional[str]
    de_ratio_pct: Optional[float]
    current_ratio: Optional[float]
    solvency: Optional[float]
    solvency_flag: Optional[str]
    composite: Optional[float]
    composite_flag: Optional[str]
    composite_waterfall: Any
    # Shown only
    upside_pct: Optional[float]
    downside_pct: Optional[float]
    adtv: Optional[float]
    liquidity_flag: Optional[str]
    illiquidity: Dict[str, Any]
    peer_relative: Optional[float]
    pe_vs_peer_avg_pct: Optional[float]
    peer_count: Optional[int]
    peer_flag: Optional[str]
    eps_revision_net_30d: Optional[int]
    eps_estimate_change_30d_pct: Optional[float]
    earnings_momentum: Optional[float]
    revision_flag: Optional[str]


def score(market: str, basis: Basis, prices: Prices, around: Surroundings) -> Scores:
    info = basis.info
    value, value_flag = compute_value_score(
        basis.judged_pe, *((basis.pb, basis.ev_ebitda) if basis.may_judge_price else (None, None)),
        # Bank P/E 7-18 and P/B bands do not fit fee-based networks/exchanges: use the general bands.
        sector=None if basis.asset_light else basis.sector, market=market,
    )
    quality, quality_flag = _quality(basis)
    growth = _growth(basis)
    momentum, momentum_flag = _momentum(basis, prices)
    payout_ratio_pct = _payout_ratio(basis)
    dividend, dividend_flag = compute_dividend_score(basis.dividend_yield_pct, payout_ratio_pct)
    pillars = (value, quality, growth.score, momentum, dividend)
    composite, composite_flag = compute_composite_score(*pillars)

    de_ratio_pct, current_ratio = to_float(basis.facts.debt_to_equity_pct), info.get("currentRatio")
    solvency, solvency_flag = compute_solvency_score(de_ratio_pct, current_ratio)
    upside_pct, downside_pct = compute_price_target_outlook(
        basis.price,
        target_mean=info.get("targetMeanPrice"),
        target_high=info.get("targetHighPrice"),
        target_low=info.get("targetLowPrice"),
    )
    adtv, liquidity_flag = compute_trading_liquidity(info.get("averageVolume"), info.get("averageVolume10Day"), basis.price, market)
    peer_relative, pe_vs_peer_avg_pct, peer_count, peer_flag = compute_peer_relative_score(basis.judged_pe, around.peers)
    revision_net, estimate_change, earnings_momentum, revision_flag = compute_earnings_revision_score(around.revisions)
    return Scores(
        value=value, value_flag=value_flag, quality=quality, quality_flag=quality_flag, growth=growth,
        momentum=momentum, momentum_flag=momentum_flag, payout_ratio_pct=payout_ratio_pct,
        dividend=dividend, dividend_flag=dividend_flag, de_ratio_pct=de_ratio_pct, current_ratio=current_ratio,
        solvency=solvency, solvency_flag=solvency_flag, composite=composite, composite_flag=composite_flag,
        composite_waterfall=compute_composite_score_waterfall(*pillars),
        upside_pct=upside_pct, downside_pct=downside_pct, adtv=adtv, liquidity_flag=liquidity_flag,
        illiquidity=compute_amihud_illiquidity_20d_with_metadata(prices.year, currency="THB" if market == "TH" else "USD"),
        peer_relative=peer_relative, pe_vs_peer_avg_pct=pe_vs_peer_avg_pct, peer_count=peer_count, peer_flag=peer_flag,
        eps_revision_net_30d=revision_net, eps_estimate_change_30d_pct=estimate_change, earnings_momentum=earnings_momentum,
        revision_flag=revision_flag,
    )


def _quality(basis: Basis) -> tuple[Optional[float], Optional[str]]:
    margin = basis.info.get("profitMargins")
    fcf_debt_ratio = None
    if basis.latest and not basis.is_lender:
        debt = basis.latest.total_debt if basis.currency_blocked else basis.total_debt
        if basis.latest.free_cash_flow is not None and debt:
            fcf_debt_ratio = basis.latest.free_cash_flow / debt
    return compute_quality_score(basis.roe_pct, margin * 100 if margin is not None else None, fcf_debt_ratio)


def _growth(basis: Basis) -> Growth:
    """The freshest exact YoY: the latest 2-4 quarters against the same quarters a year earlier where Yahoo has them (it
    rarely has the 8 quarters that a full TTM-vs-TTM needs); else annual."""
    rates, rates_flags = compute_growth_rates(basis.periods)
    recent = newest_quarter_growth(basis.info, basis.autopsy.trailing_quarters_growth if basis.autopsy else None)
    if _is_fresher(recent, basis):
        growth, flag = compute_growth_score(recent["revenue_growth_yoy_pct"], recent.get("net_income_growth_yoy_pct"))
        return Growth(rates, rates_flags, recent, growth, flag, f"trailing_{recent.get('quarters')}q_yoy")
    growth, flag = compute_growth_score(rates["revenue_growth_yoy_pct"], rates["net_income_growth_yoy_pct"])
    return Growth(rates, rates_flags, recent, growth, flag, "annual_reported")


def _is_fresher(recent: Optional[dict], basis: Basis) -> bool:
    if not isinstance(recent, dict) or recent.get("revenue_growth_yoy_pct") is None:
        return False
    if (recent.get("quarters") or 0) >= 2:
        return True
    # One quarter is noisy: only worth it when the annual figure is over ~6 months stale.
    try:
        recent_end = datetime.strptime(str(recent.get("period_end"))[:10], "%Y-%m-%d")
        if not (basis.latest and basis.latest.fiscal_period_end):
            return True
        annual_end = datetime.strptime(str(basis.latest.fiscal_period_end)[:10], "%Y-%m-%d")
        return (recent_end - annual_end).days > 180
    except (TypeError, ValueError):
        return False


def newest_quarter_growth(info: dict, from_accounts: Optional[dict]) -> Optional[dict]:
    """Growth of the latest quarters. Yahoo's quarterly accounts can be a quarter behind its own summary, or have
    gaps; then the growth of the one newest quarter comes from the summary."""
    newest, revenue, income = (info.get(k) for k in ("mostRecentQuarter", "revenueGrowth", "earningsQuarterlyGrowth"))
    if not newest or revenue is None:
        return from_accounts
    ended = datetime.fromtimestamp(newest, timezone.utc).date()
    if from_accounts and (ended - date.fromisoformat(from_accounts["period_end"])).days <= 20:
        return from_accounts
    return {
        "revenue_growth_yoy_pct": round(revenue * 100, 2),
        "net_income_growth_yoy_pct": None if income is None else round(income * 100, 2),
        "quarters": 1,
        "period_end": ended.isoformat(),
    }


def _momentum(basis: Basis, prices: Prices) -> tuple[Optional[float], Optional[str]]:
    if prices.technicals_quality is not None and not prices.technicals_quality.is_valid:
        return compute_momentum_score(None, None, None)
    technicals = prices.technicals or {}
    return compute_momentum_score(
        technicals.get("rsi_14"), technicals.get("macd_signal"),
        _ma_cross_label(basis.info.get("fiftyDayAverage"), basis.info.get("twoHundredDayAverage")),
    )


def _ma_cross_label(ma50: Optional[float], ma200: Optional[float]) -> Optional[str]:
    if ma50 is None or ma200 is None:
        return None
    # A state (MA50 above/below MA200), not the crossing event itself.
    return "ma50_above_ma200" if ma50 > ma200 else "ma50_below_ma200"


def _payout_ratio(basis: Basis) -> Optional[float]:
    """It must cover the same trailing window as the TTM dividend yield; annual only as fallback."""
    payout = basis.trailing.payout_ratio_pct if basis.trailing else None
    if payout is None and basis.latest:
        payout = basis.latest.payout_ratio_pct
    return 0.0 if payout is None and basis.dividend_yield == 0.0 else payout
