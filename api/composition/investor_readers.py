"""The portfolio, the goals and the rules of the investor."""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

from api.composition.entrance import wiring
from core.portfolio.stock_cap import resolve_stock_cap


def _goals_reader(portfolio_id: str = "default") -> List[Dict[str, Any]]:
    """Shared read-only loader for structured financial goals progress."""
    try:
        raw_goals = wiring().get_portfolio_service().get_structured_goals(portfolio_id=portfolio_id) or ()
        out_goals: List[Dict[str, Any]] = []
        for g in raw_goals:
            if not isinstance(g, dict):
                continue
            out_goals.append({
                "name": g.get("name"),
                "goal_type": g.get("goal_type"),
                "target_amount_thb": g.get("target_amount_thb"),
                "current_amount_thb": g.get("current_amount_thb"),
                "progress_pct": g.get("progress_pct"),
                "deadline": g.get("deadline"),
                "deadline_days_left": g.get("deadline_days_left"),
                "priority_tier": g.get("priority_tier") or "wants",
                "flexibility": g.get("flexibility") or "none",
                "monthly_savings_thb": g.get("monthly_savings_thb"),
                "required_return_pct": g.get("required_return_pct"),
                "tension_level": g.get("tension_level"),
                "adjustment_levers": g.get("adjustment_levers"),
            })
        return out_goals
    except Exception:
        return []


def _floatify(d: Dict[str, Any]) -> Dict[str, Any]:
    """JSON-wire boundary: Decimal domain values (B2) -> float in read-model dicts."""
    from decimal import Decimal as _Dec

    return {k: (float(v) if isinstance(v, _Dec) else v) for k, v in d.items()}


def _portfolio_state_reader(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Shared read-only loader for structured portfolio state, cash, targets, goals, look-through."""
    try:
        state = wiring().get_portfolio_service().get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=False
        )
        if not state:
            return None
        summary = getattr(state, "summary", None)
        total_val = float(getattr(summary, "total_value_thb", 0.0) or 0.0) if summary else 0.0
        total_cost = float(getattr(summary, "total_cost_basis_thb", 0.0) or 0.0) if summary else 0.0
        total_unrealized = float(getattr(summary, "total_unrealized_profit", 0.0) or 0.0) if summary else 0.0
        fx_rates = getattr(state, "fx_rates", {}) or {}
        fx_usd_thb = float(fx_rates.get("USDTHB") or 0.0)

        cash_thb = float(getattr(summary, "cash_thb", 0.0) or 0.0) if summary else 0.0
        cash_thb_only = 0.0
        cash_usd_val_thb = 0.0
        computed_cash_from_holdings = 0.0
        raw_holdings = getattr(state, "holdings", ()) or ()
        holdings = []
        for h in raw_holdings:
            sym = str(getattr(h, "symbol", "") or "").strip()
            asset_type = str(getattr(h, "asset_type", "") or "").strip()
            h_val = float(getattr(h, "market_value_thb", 0.0) or 0.0)
            is_cash_holding = asset_type.lower() == "cash" or sym.upper() in {"CASH_THB", "CASH_USD", "CASH"}
            if is_cash_holding:
                computed_cash_from_holdings += h_val
                if sym.upper() == "CASH_USD":
                    cash_usd_val_thb += h_val
                else:
                    cash_thb_only += h_val
            weight_pct = round((h_val / total_val * 100.0), 2) if total_val > 0 else None
            if sym.upper() == "CASH_USD":
                currency = "USD"
            elif sym.upper() == "CASH_THB":
                currency = "THB"
            elif getattr(h, "avg_cost_usd", None) is not None:
                currency = "USD"
            elif getattr(h, "avg_cost_thb", None) is not None:
                currency = "THB"
            elif getattr(h, "current_price_usd", None) is not None:
                currency = "USD"
            else:
                currency = "THB"
            holdings.append(wiring()._floatify({
                "symbol": sym,
                "company_name": getattr(h, "company_name", None),
                "asset_type": asset_type or None,
                "currency": currency,
                "units": getattr(h, "units", 0),
                "avg_cost": getattr(h, "avg_cost_usd", None) or getattr(h, "avg_cost_thb", None) or getattr(h, "avg_cost", None),
                "current_price_thb": getattr(h, "current_price_thb", None),
                "current_price_usd": getattr(h, "current_price_usd", None),
                "fx_rate": getattr(h, "fx_rate", None),
                "market_value_thb": h_val,
                "current_weight_pct": weight_pct,
                "unrealized_pnl_percent": getattr(h, "unrealized_pnl_percent", None),
                "accumulated_dividend_thb": getattr(h, "accumulated_dividend_thb", None),
                "accumulated_dividend_native": getattr(h, "accumulated_dividend_native", None),
                "upcoming_dividend_thb": getattr(h, "upcoming_dividend_thb", None),
                "upcoming_dividend_native": getattr(h, "upcoming_dividend_native", None),
                "dividend_rounds": [
                    r.model_dump() if hasattr(r, "model_dump") else r
                    for r in (getattr(h, "dividend_rounds", None) or [])
                ],
                "dividend_source": getattr(h, "dividend_source", None),
                "pe_ratio": getattr(h, "pe_ratio", None),
                "eps": getattr(h, "eps", None),
                "payout_ratio": getattr(h, "payout_ratio", None),
                "market_cap_value": getattr(h, "market_cap_value", None),
                "dividend_per_share": getattr(h, "dividend_per_share", None),
                "dividend_yield": getattr(h, "dividend_yield", None),
                "bucket_id": getattr(h, "bucket_id", None),
            }))

        if cash_thb <= 0.0 and computed_cash_from_holdings > 0.0:
            cash_thb = computed_cash_from_holdings
        holdings.sort(key=lambda item: float(item.get("market_value_thb") or 0.0), reverse=True)
        cash_pct = round((cash_thb / total_val * 100.0), 2) if total_val > 0 else None

        alloc_targets = [
            {
                "bucket_id": getattr(t, "bucket_id", ""),
                "name": getattr(t, "name", ""),
                "target_percent": float(getattr(t, "target_percent", 0.0) or 0.0),
            }
            for t in (getattr(state, "allocation_targets", ()) or ())
        ]
        stock_cap = resolve_stock_cap(wiring()._confirmed_axis_reader(portfolio_id))
        lt_summary = wiring()._compute_offline_look_through_summary(state, portfolio_id, total_val, stock_cap)

        out: Dict[str, Any] = {
            "total_value_thb": total_val,
            "total_cost_basis_thb": total_cost,
            "total_unrealized_profit_thb": total_unrealized,
            "cash_thb": round(cash_thb, 2),
            "cash_thb_only": round(cash_thb_only, 2),
            "cash_usd_val_thb": round(cash_usd_val_thb, 2),
            "cash_pct": cash_pct,
            "fx_usd_thb": fx_usd_thb if fx_usd_thb > 0 else None,
            "holdings": holdings,
            "allocation_targets": alloc_targets,
            "watchlist_items": wiring()._read_watchlist_items(portfolio_id),
            "goals_progress": wiring()._goals_reader(portfolio_id),
            "single_stock_cap_pct": float(stock_cap.pct),
            "single_stock_cap_is_investors_own": stock_cap.is_investors_own,
        }
        if lt_summary:
            out["look_through_summary"] = lt_summary
        return out
    except Exception:
        return None


def _confirmed_axis_reader(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    try:
        from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

        return wiring().ConfirmedPolicyAdapter(uow_factory=SqliteInvestorRuntimeUowFactory()).get_confirmed_investment_axis(
            portfolio_id
        )
    except Exception:
        return None


def _financial_context_reader(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    try:
        fc = wiring().get_financial_context_service().get_financial_context(portfolio_id)
        return dataclasses.asdict(fc) if fc is not None else None
    except Exception:
        return None


def _bucket_policy_reader(portfolio_id: str = "default") -> Optional[List[Dict[str, Any]]]:
    try:
        from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

        uow_factory = SqliteInvestorRuntimeUowFactory()
        scope = f"portfolio:{portfolio_id}"
        with uow_factory.open() as uow:
            snap = uow.planning.get_confirmed_snapshot(scope, "bucket_policy")
            if snap:
                b = snap.get("buckets") or snap.get("purpose_buckets")
                if b:
                    return b
    except Exception:
        pass
    try:
        p_state = wiring().get_portfolio_service().get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=False
        )
        if p_state:
            snap = getattr(p_state, "accepted_policy_snapshot", None)
            if isinstance(snap, dict):
                b = snap.get("purpose_buckets") or snap.get("buckets")
                if b:
                    return b
            pol = getattr(p_state, "allocation_policy", None)
            if isinstance(pol, dict):
                b = pol.get("purpose_buckets") or pol.get("buckets")
                if b:
                    return b
            targets = getattr(p_state, "allocation_targets", None)
            if targets:
                return [
                    {
                        "id": getattr(t, "bucket_id", ""),
                        "name": getattr(t, "name", ""),
                        "target_pct": float(getattr(t, "target_percent", 0.0) or 0.0),
                    }
                    for t in targets
                ]
    except Exception:
        pass
    return None


def _investor_essence_reader(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    try:
        from api.db.investor_essence_adapters import SqliteInvestorRuntimeUowFactory

        uow_factory = SqliteInvestorRuntimeUowFactory()
        with uow_factory.open() as uow:
            snap = uow.planning.get_confirmed_snapshot("workspace", "investor_essence")
        if not isinstance(snap, dict):
            return None
        claims = []
        for c in (snap.get("accepted_claims") or []):
            if isinstance(c, dict):
                txt = str(c.get("effective_text") or c.get("final_text") or c.get("text") or "").strip()
                if txt:
                    claims.append({
                        "text": txt,
                        "source_kind": c.get("source_kind"),
                        "fit_rating": c.get("fit_rating"),
                    })
        return {
            "statement": snap.get("statement") or "",
            "accepted_claims": claims,
            "unresolved_topics": list(snap.get("unresolved_topics") or []),
            "confirmed_at_iso": snap.get("confirmed_at_iso"),
            "content_hash": snap.get("content_hash") or "",
        }
    except Exception:
        return None


def _read_portfolio_overview_for_export(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Combine offline portfolio state and risk/cash advisory summary for export parity."""
    state = wiring()._portfolio_state_reader(portfolio_id=portfolio_id)
    adv = wiring()._read_offline_portfolio_advisory(portfolio_id=portfolio_id)
    if state is None and adv is None:
        return None
    out: Dict[str, Any] = dict(state or {})
    if isinstance(adv, dict):
        out["advisory_summary"] = {
            "evaluated_at": adv.get("evaluated_at"),
            "data_mode": adv.get("data_mode"),
            "total_nav_thb": adv.get("total_nav_thb"),
            "risk_radar": adv.get("risk_radar"),
            "cash_plan": adv.get("cash_plan"),
            "anomaly_warnings": adv.get("anomaly_warnings") or [],
        }
    return out


def _read_investor_essence_bundle(portfolio_id: str = "default") -> Optional[Dict[str, Any]]:
    """Combine confirmed @Essence statement, 8-section axis, financial context, and bucket policy."""
    essence = wiring()._investor_essence_reader(portfolio_id)
    confirmed_axis = wiring()._confirmed_axis_reader(portfolio_id)
    financial_context = wiring()._financial_context_reader(portfolio_id)
    bucket_policy = wiring()._bucket_policy_reader(portfolio_id)
    if not any((essence, confirmed_axis, financial_context, bucket_policy)):
        return None
    return {
        "investor_essence": essence,
        "confirmed_axis": confirmed_axis,
        "financial_context": financial_context,
        "bucket_policy": bucket_policy,
    }
