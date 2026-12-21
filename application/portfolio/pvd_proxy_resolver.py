"""Shared helper for resolving user-configured PVD proxy symbol overrides.

Architecture Layer: application/portfolio/ (Shared Application Helper).
Used by both FundLookThroughService and FundPerformanceService so proxy
override semantics remain identical across look-through and performance views.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


def build_pvd_proxy_map(state: Any) -> Dict[str, str]:
    """Extract normalized {FUND_CODE: PROXY_SYMBOL} overrides from PortfolioState.pvd_plan_config."""
    cfg = getattr(state, "pvd_plan_config", None)
    funds = getattr(cfg, "funds", None)
    if not isinstance(funds, (list, tuple)):
        return {}
    out: Dict[str, str] = {}
    for item in funds:
        raw_code = getattr(item, "fund_code", None)
        raw_proxy = getattr(item, "proxy_symbol", None)
        if isinstance(raw_code, str) and isinstance(raw_proxy, str):
            clean_code = raw_code.strip().upper()
            clean_proxy = raw_proxy.strip().upper()
            if clean_code and clean_proxy:
                out[clean_code] = clean_proxy
    return out


def resolve_pvd_proxy_override(
    portfolio_reader: Any,
    symbol: str,
    portfolio_id: Optional[str] = None,
) -> Optional[str]:
    """Resolve a PVD fund's user-configured proxy_symbol from pvd_plan_config (fail-open)."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None

    if portfolio_id is not None:
        try:
            state = portfolio_reader.get_current_portfolio_state(portfolio_id=portfolio_id)
        except Exception as e:
            log.debug("Could not read portfolio state '%s' for proxy override: %s", portfolio_id, e)
            return None
        return build_pvd_proxy_map(state).get(sym)

    portfolio_ids: List[str] = ["default"]
    list_ids_fn = getattr(portfolio_reader, "list_portfolio_ids", None)
    if callable(list_ids_fn):
        try:
            raw_ids = list_ids_fn()
            if isinstance(raw_ids, (list, tuple)):
                clean_ids = [pid.strip() for pid in raw_ids if isinstance(pid, str) and pid.strip()]
                if clean_ids:
                    portfolio_ids = clean_ids
        except Exception as e:
            log.debug("Could not enumerate portfolio IDs for proxy override: %s", e)

    fallback_proxy: Optional[str] = None
    for pid in portfolio_ids:
        try:
            state = portfolio_reader.get_current_portfolio_state(portfolio_id=pid)
        except Exception as e:
            log.debug("Could not read portfolio state '%s' during proxy lookup: %s", pid, e)
            continue
        proxy = build_pvd_proxy_map(state).get(sym)
        if not proxy:
            continue
        holdings = getattr(state, "holdings", None)
        if isinstance(holdings, (list, tuple)):
            is_held = any(
                isinstance(getattr(h, "symbol", None), str)
                and getattr(h, "symbol").strip().upper() == sym
                for h in holdings
            )
            if is_held:
                return proxy
        if fallback_proxy is None:
            fallback_proxy = proxy
    return fallback_proxy

