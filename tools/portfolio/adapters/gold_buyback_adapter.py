"""What shops pay for gold ornaments, as announced by the Gold Traders Association of Thailand."""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Callable

from application.net_worth.ports import GoldBuybackPort, GoldPriceUnavailableError
from tools.market.terminal_v2.domain.errors import DataUnavailableError, ProviderError


def _quote() -> Any:
    from tools.market.terminal_v2.bootstrap import get_terminal_service

    return get_terminal_service().get_retail_gold()


class GoldTradersBuyback(GoldBuybackPort):
    def __init__(self, quote: Callable[[], Any] = _quote) -> None:
        self._quote = quote

    def ornament_buy_thb(self) -> Decimal:
        try:
            quote = self._quote()
        except (DataUnavailableError, ProviderError) as exc:
            raise GoldPriceUnavailableError(str(exc)) from exc
        price = Decimal(str(quote.ornament.buy))
        if quote.is_stale or price <= 0:
            raise GoldPriceUnavailableError("no price of now")
        return price
