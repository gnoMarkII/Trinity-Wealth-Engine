"""Reading what shops pay for gold ornaments. All prices are made up."""
from decimal import Decimal
from types import SimpleNamespace

import pytest

from application.net_worth.ports import GoldPriceUnavailableError
from tools.market.terminal_v2.domain.errors import DataUnavailableError
from tools.portfolio.adapters.gold_buyback_adapter import GoldTradersBuyback


def quote(ornament_buy, is_stale=False):
    return SimpleNamespace(
        bar=SimpleNamespace(buy=51000.0, sell=51100.0), ornament=SimpleNamespace(buy=ornament_buy, sell=51900.0), is_stale=is_stale,
    )


def test_it_is_the_buying_price_of_ornaments_not_of_bars():
    assert GoldTradersBuyback(lambda: quote(49983.4)).ornament_buy_thb() == Decimal("49983.4")


def _down():
    raise DataUnavailableError("down", capability="retail_gold_price", source="x")


@pytest.mark.parametrize("read", [_down, lambda: quote(49983.4, is_stale=True), lambda: quote(0.0)])
def test_no_price_of_now_is_said_so(read):
    with pytest.raises(GoldPriceUnavailableError):
        GoldTradersBuyback(read).ornament_buy_thb()
