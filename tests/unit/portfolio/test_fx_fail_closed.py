"""Regression: USD/THB rates are never invented or silently persisted (review 2026-12-16, A1/A8)."""
from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from core.portfolio_advisory.lot_rounding import calculate_market_lot_sizing
from tools.portfolio.adapters.composite_price_adapter import CompositeMarketPriceAdapter
from tools.portfolio.domain.calculations import recalc_all, resolve_refresh_fx
from tools.portfolio.domain.models import Holding, PortfolioState
from tools.portfolio.ports.price_port import MarketPricePort
from tools.portfolio.ports.thai_fund_port import ThaiFundPricePort
from tools.portfolio.services.trading_service import PortfolioTradingService


def _state(fx_rates, holdings):
    return PortfolioState(name="T", last_updated="2026-12-16T00:00:00Z", fx_rates=fx_rates, holdings=holdings)


class _FallbackPriceProvider:
    """Simulates a provider whose market FX fetch failed."""

    def __init__(self, source="fallback"):
        self.source = source

    def fetch_fx_rate(self, date_str=None, fallback_rate=None):
        return 36.5, self.source


class _Repo:
    def __init__(self, state):
        self.state = state
        self.commits = 0

    @contextmanager
    def unit_of_work(self, _pid):
        repo = self

        class _Uow:
            def load_state(self):
                return repo.state.model_copy(deep=True)

            def read_trade_log_locked(self):
                return []

            def commit(self, state, _change):
                repo.commits += 1
                repo.state = state

        yield _Uow()


# --- resolve_refresh_fx -------------------------------------------------------

def test_refresh_fx_market_rate_replaces_portfolio_rate():
    assert resolve_refresh_fx(34.0, 33.5, "live")[0] == 33.5
    assert resolve_refresh_fx(None, 33.5, "historical")[0] == 33.5


def test_refresh_fx_fallback_keeps_previous_rate_or_none():
    rate, label = resolve_refresh_fx(34.07, 36.5, "fallback")
    assert rate == 34.07 and "kept previous" in label
    rate, label = resolve_refresh_fx(None, 36.5, "fallback")
    assert rate is None and "unavailable" in label


def test_price_refresh_does_not_persist_fallback_fx():
    equity = MagicMock(spec=MarketPricePort)
    equity.fetch_fx_rate.return_value = (36.5, "fallback")
    equity.fetch_quote.return_value = (100.0, None)
    fund = MagicMock(spec=ThaiFundPricePort)
    fund.has_fund.return_value = False
    adapter = CompositeMarketPriceAdapter(equity_provider=equity, fund_provider=fund)
    state = _state(
        {"USDTHB": 34.07},
        [Holding(symbol="AAPL", asset_type="Stock", units=1.0, avg_cost_usd=90.0, current_price_usd=95.0)],
    )
    results = adapter.refresh_portfolio_prices(state)
    assert state.fx_rates["USDTHB"] == 34.07
    assert "kept previous" in results["USDTHB"]
    assert state.holdings[0].current_price_usd == 100.0
    assert state.holdings[0].current_price_thb == pytest.approx(3407.0)


# --- recalc_all (A8) ----------------------------------------------------------

def test_recalc_all_refuses_usd_positions_without_fx():
    state = _state(
        {},
        [Holding(symbol="AAPL", asset_type="Stock", units=2.0, avg_cost_usd=100.0, current_price_usd=110.0)],
    )
    with pytest.raises(ValueError, match="USDTHB"):
        recalc_all(state)


def test_recalc_all_refuses_usd_cash_without_fx():
    state = _state({"USDTHB": 0.0}, [Holding(symbol="CASH_USD", asset_type="Cash", units=50.0)])
    with pytest.raises(ValueError, match="CASH_USD"):
        recalc_all(state)


def test_recalc_all_thb_only_or_empty_usd_cash_needs_no_fx():
    state = _state(
        {},
        [
            Holding(symbol="CASH_THB", asset_type="Cash", units=1000.0),
            Holding(symbol="CASH_USD", asset_type="Cash", units=0.0),
            Holding(symbol="PTT", asset_type="Stock", units=100.0, avg_cost_thb=30.0, current_price_thb=33.0),
        ],
    )
    recalc_all(state)
    assert state.summary.total_value_thb == 4300.0


# --- trading service (A1) -----------------------------------------------------

def test_usd_trade_without_market_fx_is_rejected():
    state = _state({"USDTHB": 34.0}, [Holding(symbol="CASH_USD", asset_type="Cash", units=1000.0)])
    repo = _Repo(state)
    svc = PortfolioTradingService(repo=repo, price_provider=_FallbackPriceProvider(), journal_provider=None)
    with pytest.raises(ValueError, match="exchange_rate"):
        svc._execute_trade_internal(
            symbol="AAPL", asset_type="Stock", action="buy", units=1, price=100, currency="USD", portfolio_id="default"
        )
    assert repo.commits == 0
    assert repo.state.fx_rates["USDTHB"] == 34.0


def test_update_fx_rate_auto_fetch_fallback_is_an_error():
    repo = _Repo(_state({"USDTHB": 34.0}, []))
    svc = PortfolioTradingService(repo=repo, price_provider=_FallbackPriceProvider(), journal_provider=None)
    msg = svc.update_fx_rate(rate=None, portfolio_id="default")
    assert msg.startswith("Error:")
    assert repo.commits == 0 and repo.state.fx_rates["USDTHB"] == 34.0


def test_update_fx_rate_live_fetch_is_persisted():
    repo = _Repo(_state({}, []))
    svc = PortfolioTradingService(repo=repo, price_provider=_FallbackPriceProvider(source="live"), journal_provider=None)
    msg = svc.update_fx_rate(rate=None, portfolio_id="default")
    assert "N/A → 36.5000" in msg
    assert repo.state.fx_rates["USDTHB"] == 36.5


# --- lot sizing ---------------------------------------------------------------

def test_lot_sizing_never_invents_fx():
    with pytest.raises(ValueError, match="fx_rate"):
        calculate_market_lot_sizing(
            market="US",
            native_currency="USD",
            target_amount_native=Decimal("1000"),
            current_price_native=Decimal("100"),
            fx_rate=Decimal("0"),
        )



def test_thb_lot_sizing_needs_no_fx():
    """THB orders never convert currency, so a missing rate must not block them."""
    from core.portfolio_advisory.lot_rounding import calculate_fee_inclusive_lot_sizing

    th = calculate_market_lot_sizing(
        market="TH", native_currency="THB", target_amount_native=Decimal("25000"),
        current_price_native=Decimal("240"), fx_rate=None,
    )
    assert th.whole_shares == 104 and th.board_lot_shares == 100 and th.odd_lot_shares == 4
    fund = calculate_fee_inclusive_lot_sizing(
        market="GLOBAL", native_currency="THB", max_cash_budget_native=Decimal("10000"),
        current_price_native=Decimal("12.5"), fx_rate=None,
    )
    assert fund.amount_thb <= Decimal("10000")
    with pytest.raises(ValueError, match="fx_rate"):
        calculate_fee_inclusive_lot_sizing(
            market="US", native_currency="USD", max_cash_budget_native=Decimal("1000"),
            current_price_native=Decimal("100"), fx_rate=None,
        )

# ---------------------------------------------------------------- no invented default FX


def test_new_portfolio_state_has_no_default_fx():
    from tools.portfolio.domain.models import PortfolioState

    assert PortfolioState(last_updated="2026-12-17T00:00:00").fx_rates == {}


def test_seed_fx_only_fills_missing_rate_with_a_real_value():
    from tools.portfolio.domain.calculations import seed_fx_if_missing
    from tools.portfolio.domain.models import PortfolioState

    state = PortfolioState(last_updated="2026-12-17T00:00:00")
    assert seed_fx_if_missing(state, None) is False
    assert seed_fx_if_missing(state, 0) is False
    assert state.fx_rates == {}
    assert seed_fx_if_missing(state, "33.25") is True
    assert state.fx_rates["USDTHB"] == 33.25
    assert seed_fx_if_missing(state, 40) is False  # an existing rate is never overwritten
    assert state.fx_rates["USDTHB"] == 33.25


def test_thb_only_portfolio_values_without_fx():
    from tools.portfolio.domain.calculations import recalc_all, valuation_fx
    from tools.portfolio.domain.models import Holding, PortfolioState

    state = PortfolioState(
        last_updated="2026-12-17T00:00:00",
        holdings=[Holding(symbol="PTT", asset_type="Stock", units=100, avg_cost_thb=30, current_price_thb=35)],
    )
    assert valuation_fx(state) == 0.0
    recalc_all(state)
    assert state.summary.total_value_thb == 3500.0
