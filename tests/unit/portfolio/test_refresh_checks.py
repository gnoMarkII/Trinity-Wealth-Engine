"""An exchange rate that jumps waits a day; a price that jumps is used but pointed out."""
from datetime import date
from unittest.mock import MagicMock

import pytest

from core.data_health import set_sink
from tools.portfolio.adapters.composite_price_adapter import CompositeMarketPriceAdapter
from tools.portfolio.adapters.price_yfinance_adapter import PriceYFinanceAdapter
from tools.portfolio.domain.calculations import confirm_refresh_fx
from tools.portfolio.domain.models import FxToConfirm, Holding, PortfolioState
from tools.portfolio.ports.price_port import MarketPricePort
from tools.portfolio.ports.thai_fund_port import ThaiFundPricePort
from tools.portfolio.services.portfolio_state_service import _merge_refreshed_market_fields

MON, TUE = date(2026, 12, 21), date(2026, 12, 22)


@pytest.fixture
def notes():
    got = []
    set_sink(got.append)
    yield got
    set_sink(None)


def test_ordinary_moves_are_used_at_once():
    assert confirm_refresh_fx(34.0, 35.7, None, MON) == (True, None)
    assert confirm_refresh_fx(None, 35.7, None, MON) == (True, None)


def test_a_jump_waits_for_another_day():
    used, waiting = confirm_refresh_fx(34.0, 40.0, None, MON)
    assert not used and waiting == FxToConfirm(rate=40.0, first_seen=MON)
    assert confirm_refresh_fx(34.0, 40.1, waiting, MON) == (False, waiting)
    assert confirm_refresh_fx(34.0, 40.1, waiting, TUE) == (True, None)


def test_a_different_jump_starts_waiting_again():
    waiting = FxToConfirm(rate=40.0, first_seen=MON)
    assert confirm_refresh_fx(34.0, 3.4, waiting, TUE) == (False, FxToConfirm(rate=3.4, first_seen=TUE))


def test_back_to_normal_forgets_the_jump():
    assert confirm_refresh_fx(34.0, 34.1, FxToConfirm(rate=40.0, first_seen=MON), TUE) == (True, None)


def _state():
    holding = Holding(symbol="AAPL", asset_type="Stock", units=1.0, avg_cost_usd=90.0, current_price_usd=100.0)
    return PortfolioState(last_updated="2026-12-21T00:00:00Z", fx_rates={"USDTHB": 34.0}, holdings=[holding])


def _composite(price, fx):
    equity = MagicMock(spec=MarketPricePort)
    equity.fetch_quote.return_value = (price, None)
    equity.fetch_fx_rate.return_value = fx
    funds = MagicMock(spec=ThaiFundPricePort)
    funds.has_fund.return_value = False
    return CompositeMarketPriceAdapter(equity, funds)


def _yahoo(price, fx):
    adapter = PriceYFinanceAdapter()
    adapter.fetch_quote = lambda *_: (price, None)
    adapter.fetch_fx_rate = lambda *_: fx
    return adapter


@pytest.mark.parametrize("make", [_composite, _yahoo])
def test_a_refresh_keeps_the_old_rate_and_does_not_ask_for_a_retry(make, notes):
    from api.workers.portfolio_snapshot_worker import _failed_prices

    state = _state()
    results = make(101.0, (40.0, "live")).refresh_portfolio_prices(state)
    assert state.fx_rates["USDTHB"] == 34.0
    assert state.fx_to_confirm.rate == 40.0
    assert state.holdings[0].current_price_thb == pytest.approx(3434.0)
    assert "kept" in results["USDTHB"] and _failed_prices(results) == []
    assert [(n.dataset, n.outcome.value, n.reason) for n in notes] == [
        ("portfolio.fx", "saved", "moved +17.6%"), ("portfolio.prices", "ok", "")]


@pytest.mark.parametrize("make", [_composite, _yahoo])
@pytest.mark.parametrize("price, outcome, reason", [(50.0, "suspect", "moved -50%"), (None, "failed", "no price")])
def test_prices_say_how_they_arrived(make, price, outcome, reason, notes):
    state = _state()
    make(price, (34.0, "live")).refresh_portfolio_prices(state)
    assert state.holdings[0].current_price_usd == (price or 100.0)
    assert [(n.outcome.value, n.item, n.reason) for n in notes if n.dataset == "portfolio.prices"] == [(outcome, "AAPL", reason)]


def test_the_waiting_rate_is_kept_with_the_portfolio():
    target, refreshed = _state(), _state()
    refreshed.fx_to_confirm = FxToConfirm(rate=40.0, first_seen=MON)
    _merge_refreshed_market_fields(target, refreshed, merge_prices=True, merge_fundamentals=False)
    again = PortfolioState.model_validate(target.model_dump(mode="json"))
    assert again.fx_to_confirm == FxToConfirm(rate=40.0, first_seen=MON)
    _merge_refreshed_market_fields(target, _state(), merge_prices=True, merge_fundamentals=False)
    assert target.fx_to_confirm is None
