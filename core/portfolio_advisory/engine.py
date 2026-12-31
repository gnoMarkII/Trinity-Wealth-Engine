"""Tier 1 Deterministic Portfolio Advisory Engine (< 50ms).

Architecture Layer: core/portfolio_advisory/ (Pure Domain)
Performs deterministic calculations, 11-point guardrails, market lot sizing,
dual-currency cash ledger, and conviction-adjusted advice using Python Decimal.
The rules themselves are in ``advice/``, one part for each stage.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, Mapping, Optional

from core.equity_analytics.analysis_view import AnalysisView
from core.portfolio.currency_exposure import CurrencyGroup
from core.portfolio.stock_cap import DEFAULT_STOCK_CAP, StockCap
from core.portfolio_advisory.advice.budget import fit_to_buckets, plan_cash
from core.portfolio_advisory.advice.cache_key import compute_portfolio_state_hash, compute_synthesis_input_hash
from core.portfolio_advisory.advice.holding import read_holding
from core.portfolio_advisory.advice.inputs import (
    data_mode_of,
    macro_date_warnings,
    read_buckets,
    read_fx_rate,
    split_cash,
    stock_values_thb,
)
from core.portfolio_advisory.advice.orders import advise_holdings
from core.portfolio_advisory.advice.overall_risk import measure_drawdown, measure_risk, read_sector_view
from core.portfolio_advisory.advice.risk_summary import look_through_warnings, summarize_risk
from core.portfolio_advisory.guardrails import safe_decimal
from core.portfolio_advisory.models import PortfolioAdvisoryQuantReport


def evaluate_portfolio_advisory(
    portfolio_state: Any,
    macro_direction: Optional[Any] = None,
    sector_rotation_snapshot: Optional[Any] = None,
    equity_sidecars: Optional[Mapping[str, AnalysisView]] = None,
    watchlist_sidecars: Optional[Mapping[str, AnalysisView]] = None,
    cached_narrative: Optional[Dict[str, Any]] = None,
    look_through_summary: Optional[Any] = None,
    peak_nav_thb: Optional[Decimal] = None,
    flow_adjusted_current_nav_thb: Optional[Decimal] = None,
    enable_drawdown_defense: bool = True,
    stock_cap: StockCap = DEFAULT_STOCK_CAP,
    fund_currency_groups: Optional[Dict[str, CurrencyGroup]] = None,
    looks_through_funds: bool = True,
) -> PortfolioAdvisoryQuantReport:
    """Deterministic Tier 1 Advisory Engine executing Stages A through D."""
    evaluated_at = datetime.now(timezone.utc).isoformat()

    # Stage A: what came in
    warnings = macro_date_warnings(macro_direction, sector_rotation_snapshot)
    fx_rate = read_fx_rate(portfolio_state, warnings)
    raw_holdings, cash = split_cash(portfolio_state, fx_rate)
    buckets = read_buckets(portfolio_state, raw_holdings, cash, fx_rate, warnings)

    # Stage B: the portfolio and the market as a whole
    total_nav_thb = sum(
        (safe_decimal(getattr(h, "market_value_thb", None)) for h in raw_holdings), Decimal("0"),
    ) + cash.total_thb(fx_rate)
    drawdown = measure_drawdown(
        getattr(portfolio_state, "summary", None), total_nav_thb,
        peak_nav_thb=peak_nav_thb,
        current_nav_thb=flow_adjusted_current_nav_thb,
        is_defended=enable_drawdown_defense,
        warnings=warnings,
    )
    risk = measure_risk(buckets, total_nav_thb, drawdown, warnings)

    # Stage C: each holding
    holdings = [
        read_holding(
            h, total_nav_thb=total_nav_thb, analyses=equity_sidecars, stock_cap=stock_cap,
            fund_currency_groups=fund_currency_groups or {},
        )
        for h in raw_holdings
    ]
    advice = advise_holdings(
        raw_holdings, holdings,
        buckets=buckets,
        risk=risk,
        sectors=read_sector_view(macro_direction, sector_rotation_snapshot),
        stock_value_thb=stock_values_thb(raw_holdings, look_through_summary, total_nav_thb),
        fx_rate=fx_rate,
        warnings=warnings,
    )

    # Stage D: all orders together, and the risk that is left
    orders = fit_to_buckets(advice, buckets, cash, risk, fx_rate)
    cash_plan = plan_cash(advice.items, orders, cash, fx_rate, warnings)
    risk_radar = summarize_risk(
        advice, holdings,
        buckets=buckets,
        cash=cash,
        risk=risk,
        fx_rate=fx_rate,
        look_through_summary=look_through_summary,
        looks_through_funds=looks_through_funds,
        warnings=warnings,
    )
    warnings.extend(look_through_warnings(look_through_summary, stock_cap))

    data_mode = data_mode_of(macro_direction, equity_sidecars)
    state_hash = compute_portfolio_state_hash(raw_holdings, cash.thb, cash.usd)
    return PortfolioAdvisoryQuantReport(
        evaluated_at=evaluated_at,
        data_mode=data_mode,
        portfolio_state_hash=state_hash,
        total_nav_thb=total_nav_thb,
        cash_plan=cash_plan,
        risk_radar=risk_radar,
        holdings_advisory=advice.items,
        quarantined_holdings=advice.quarantined,
        anomaly_warnings=warnings,
        macro_regime_summary=(
            macro_direction.model_dump() if hasattr(macro_direction, "model_dump") else (
                macro_direction if isinstance(macro_direction, dict) else None
            )
        ),
        cached_narrative=cached_narrative,
        look_through_summary=look_through_summary,
        synthesis_input_hash=compute_synthesis_input_hash(
            portfolio_state_hash=state_hash,
            data_mode=data_mode,
            macro_direction=macro_direction,
            sector_rotation_snapshot=sector_rotation_snapshot,
            risk_radar=risk_radar,
            holdings_advisory=advice.items,
            quarantined_holdings=advice.quarantined,
            anomaly_warnings=warnings,
            look_through_summary=look_through_summary,
            stock_cap=stock_cap,
        ),
        stock_cap=stock_cap,
    )
