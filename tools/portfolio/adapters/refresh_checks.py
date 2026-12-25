"""Notes how each price arrived and holds back an exchange rate that looks wrong."""
from __future__ import annotations

from datetime import datetime
from typing import Optional, Tuple

from core.data_health import Outcome, report
from core.market_calendar import BANGKOK_TZ
from tools.portfolio.domain.calculations import confirm_refresh_fx, price_jump_pct, resolve_refresh_fx
from tools.portfolio.domain.models import Holding, PortfolioState


def refresh_fx(state: PortfolioState, fetched_rate: Optional[float], source: str) -> Tuple[Optional[float], str]:
    """Put the rate to use into the state; returns it with the text shown to the user."""
    prior = state.fx_rates.get("USDTHB")
    rate, label = resolve_refresh_fx(prior, fetched_rate, source)
    if source not in ("historical", "live") or rate is None:
        report("portfolio.fx", Outcome.SAVED if rate else Outcome.FAILED, reason="no rate")
    else:
        today = datetime.now(BANGKOK_TZ).date()
        accepted, state.fx_to_confirm = confirm_refresh_fx(prior, rate, state.fx_to_confirm, today)
        if accepted:
            report("portfolio.fx", Outcome.OK)
        else:
            change = price_jump_pct(prior, rate, limit_pct=0)
            report("portfolio.fx", Outcome.SAVED, reason=f"moved {change:+.1f}%")
            rate, label = prior, f"{prior:.4f} (kept: new rate {rate:.4f} moved {change:+.1f}%, waiting for another day)"
    if rate is not None:
        state.fx_rates["USDTHB"] = rate
    return rate, label


def today_in_bangkok() -> str:
    return datetime.now(BANGKOK_TZ).date().isoformat()


def note_price(holding: Holding, new_price: Optional[float], currency: str, is_fund: bool = False) -> None:
    """Call before the new price replaces the old one."""
    old = holding.current_price_usd if currency == "USD" else holding.current_price_thb
    outcome, reason = Outcome.OK, ""
    if new_price is None or new_price <= 0:
        outcome, reason = Outcome.FAILED, "no price"
    elif (change := price_jump_pct(old, new_price)) is not None:
        outcome, reason = Outcome.SUSPECT, f"moved {change:+.0f}%"
    report("portfolio.fund_nav" if is_fund else "portfolio.prices", outcome, holding.symbol, reason)
