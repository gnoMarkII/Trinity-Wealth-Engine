"""Reads every portfolio as saved and adds them up. It never fetches a price and never writes."""
from __future__ import annotations

import logging
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable

from application.net_worth.ports import PortfoliosReaderPort
from core.market_calendar import BANGKOK_TZ
from core.portfolio.net_worth import NetWorth, OwnedAsset, OwnedPortfolio, add_up
from core.portfolio.price_age import bangkok_day

log = logging.getLogger(__name__)


def _today() -> date:
    return datetime.now(BANGKOK_TZ).date()


def _asset(holding: Any) -> OwnedAsset:
    statement = holding.pvd_valuation
    in_dollars = holding.current_price_usd is not None or holding.avg_cost_usd is not None
    return OwnedAsset(
        symbol=holding.symbol,
        asset_type=holding.asset_type,
        value_thb=Decimal(str(holding.market_value_thb)),
        currency="USD" if in_dollars else "THB",
        valued_on=statement.as_of_date if statement else bangkok_day(holding.price_as_of),
        has_price=holding.valuation_status != "MISSING_PRICE",
    )


class NetWorthService:
    def __init__(self, portfolios: PortfoliosReaderPort, today: Callable[[], date] = _today) -> None:
        self._portfolios = portfolios
        self._today = today

    def get(self) -> NetWorth:
        read: list[OwnedPortfolio] = []
        unreadable: list[str] = []
        for meta in self._portfolios.list_portfolios():
            try:
                state = self._portfolios.get_structured_portfolio_state(refresh_prices=False, portfolio_id=meta.id)
                held = [_asset(h) for h in state.holdings if h.status == "active" and h.units]
            except Exception:
                log.exception("[NET WORTH] | portfolio %s not read | total is short of it", meta.id)
                unreadable.append(meta.name)
                continue
            read.append(OwnedPortfolio(portfolio_id=meta.id, name=meta.name, assets=held))
        return add_up(read, self._today(), unreadable)
