"""The short list of figures the advisor reads first; the whole analysis follows behind it."""
from __future__ import annotations

from typing import Any, Dict

from core.equity_analytics.ai_figures import is_possible
from core.equity_analytics.analysis_view import view_of
from schemas.micro_quant_schemas import DCFResult, DCFScenario, QuantSignals, ReverseDCFResult


def summarize_signals(signals: QuantSignals) -> Dict[str, Any]:
    """Only what is known. The target and the upside are the ones every page of the app shows."""
    view = view_of(signals)
    market, scores = signals.atomic_market_snapshot, signals.piotroski_breakdown
    gaap = signals.gaap_operating_margin
    today, ahead = signals.dcf_result or DCFResult(), signals.reverse_dcf_result or ReverseDCFResult()
    base = today.scenarios.get("base") or DCFScenario()
    own = view.valuation
    margin_of_safety = ahead.current_margin_of_safety_pct
    verdicts = [found.valuation_verdict for found in (signals.reverse_dcf_result, signals.dcf_result) if found]
    found = {
        "current_price": signals.raw_analysis_price,
        "market_cap": market.market_cap if market else None,
        "pe_ratio": signals.pe_ratio,
        "forward_pe": signals.forward_pe,
        "pb_ratio": signals.pb_ratio,
        "ev_ebitda": signals.ev_ebitda,
        "roe_pct": (signals.dupont_breakdown or {}).get("roe_pct"),
        "roic_pct": signals.roic_pct,
        "revenue_growth_yoy_pct": signals.revenue_growth_yoy_pct,
        "net_income_growth_yoy_pct": signals.net_income_growth_yoy_pct,
        "operating_margin_pct": float(view.operating_margin_pct) if view.operating_margin_pct is not None else None,
        "gaap_operating_margin_pct": gaap.value_pct if gaap else None,
        "fcf_yield_pct": signals.fcf_yield_pct,
        "fcf_margin_pct": signals.fcf_margin_pct,
        "fcf_cagr_3y": signals.fcf_cagr_3y,
        "ocf_to_net_income": signals.ocf_to_net_income,
        "net_debt_ebitda": signals.net_debt_ebitda,
        "de_ratio_pct": signals.de_ratio_pct,
        "current_ratio": signals.current_ratio,
        "dividend_yield_pct": signals.dividend_yield_pct,
        "net_shareholder_yield_pct": signals.net_shareholder_yield_pct,
        "piotroski_f_score": scores.f_score if scores else None,
        "own_target_price": float(own.target_price) if own else None,
        "own_upside_pct": float(own.upside_pct) if own else None,
        "own_valuation_method": own.method if own else None,
        "dcf_fair_value": base.target_price,
        "rdcf_intrinsic_value_today": ahead.intrinsic_value_today,
        "rdcf_mos_entry_price_today": ahead.mos_entry_price_today,
        "margin_of_safety_pct": margin_of_safety if margin_of_safety is not None else base.margin_of_safety_pct,
        "market_implied_growth_pct": ahead.market_implied_growth_pct,
        "action_stance": view.action_stance,
        "core_conviction_score": float(view.core_conviction) if view.core_conviction is not None else None,
        "verdict": verdicts[0] if verdicts else None,
        "recent_revenue_growth_yoy_pct": signals.recent_revenue_growth_yoy_pct,
        "recent_net_income_growth_yoy_pct": signals.recent_net_income_growth_yoy_pct,
        "value_score": signals.value_score,
        "quality_score": signals.quality_score,
        "growth_score": signals.growth_score,
        "momentum_score": signals.momentum_score,
        "beta": signals.beta,
        "volatility_pct": signals.volatility_pct,
        "mdd_pct": signals.mdd_pct,
    }
    return {name: value for name, value in found.items() if value is not None and is_possible(name, value)}
