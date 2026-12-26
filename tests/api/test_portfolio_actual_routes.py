"""Tests for Actual Portfolio Hub Read Endpoints (/api/portfolio/actual/*)."""
import importlib
import sys
from unittest.mock import MagicMock, patch
import pytest
from filelock import Timeout
from api.main import app
from api.dependencies import get_portfolio_service


@pytest.fixture
def isolated_api_portfolio(tmp_path, monkeypatch):
    """Set up isolated vault path and reattach modules for API tests."""
    from tests.conftest import _reset_portfolio_modules
    mods = _reset_portfolio_modules(tmp_path, monkeypatch)
    core = mods.core
    trading = mods.trading
    watchlist = mods.watchlist
    goals = mods.goals
    perf = mods.perf
    journal = mods.journal

    # Initialize basic files
    post, state = core._load_or_init()
    h = core.Holding(
        symbol="CASH_THB",
        asset_type="Cash",
        units=100_000.0,
        current_price_thb=1.0,
        avg_cost_thb=1.0,
    )
    state.holdings = [h]
    core._save(post, state)

    watchlist.add_to_watchlist.invoke({"symbol": "AAPL", "asset_type": "Stock", "target_price": 180.0})
    goals.set_goal.invoke({"name": "Emergency Fund", "target_amount_thb": 500_000.0, "goal_type": "cash_target"})
    perf.record_performance_snapshot.invoke({"refresh_prices": False})
    journal.append_trading_journal.invoke({"entry": "Test API journal entry."})

    return tmp_path


def test_actual_portfolio_state_route_no_network_calls(authed_client, isolated_api_portfolio):
    with patch("yfinance.Ticker") as mock_ticker:
        r = authed_client.get("/api/portfolio/actual/state?refresh_prices=false&fetch_fundamentals=false")
        assert r.status_code == 200
        data = r.json()
        assert data["summary"]["total_value_thb"] == 100_000.0
        assert len(data["holdings"]) == 1
        assert data["holdings"][0]["symbol"] == "CASH_THB"
        # Zero network calls when fetch_fundamentals=false and refresh_prices=false
        assert mock_ticker.call_count == 0


def test_state_says_which_day_each_price_is_from(authed_client, isolated_api_portfolio):
    from tools.portfolio import core

    post, state = core._load_or_init()
    state.holdings[0].price_as_of = "2026-12-24"
    core._save(post, state)
    assert authed_client.get("/api/portfolio/actual/state").json()["holdings"][0]["price_as_of"] == "2026-12-24"


def test_actual_portfolio_state_route_lock_timeout(authed_client, isolated_api_portfolio):
    fake_service = MagicMock()
    fake_service.get_structured_portfolio_state.side_effect = Timeout("test lock")
    app.dependency_overrides[get_portfolio_service] = lambda: fake_service
    try:
        r = authed_client.get("/api/portfolio/actual/state")
        assert r.status_code == 503
        assert "timeout" in r.json()["detail"].lower()
    finally:
        app.dependency_overrides.pop(get_portfolio_service, None)


def test_actual_allocations_route(authed_client, isolated_api_portfolio):
    r = authed_client.get("/api/portfolio/actual/allocations")
    assert r.status_code == 200
    data = r.json()
    assert "summaries" in data
    cash_bucket = next((s for s in data["summaries"] if s["bucket_id"] == "cash"), None)
    assert cash_bucket is not None


def test_actual_watchlist_route(authed_client, isolated_api_portfolio):
    r = authed_client.get("/api/portfolio/actual/watchlist")
    assert r.status_code == 200
    data = r.json()
    assert len(data["items"]) == 1
    assert data["items"][0]["symbol"] == "AAPL"


def test_actual_goals_route(authed_client, isolated_api_portfolio):
    r = authed_client.get("/api/portfolio/actual/goals")
    assert r.status_code == 200
    data = r.json()
    assert data["n_goals"] == 1
    assert data["goals"][0]["name"] == "Emergency Fund"


def test_actual_performance_route(authed_client, isolated_api_portfolio):
    r = authed_client.get("/api/portfolio/actual/performance")
    assert r.status_code == 200
    data = r.json()
    assert len(data) >= 1
    assert data[0]["Total_NAV"] == 100_000.0


def test_actual_journal_route(authed_client, isolated_api_portfolio):
    r = authed_client.get("/api/portfolio/actual/journal")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert "Test API journal entry." in data[0]["content"]


def test_value_error_mapping(authed_client, isolated_api_portfolio):
    fake_service = MagicMock()
    fake_service.get_structured_bucket_allocation.side_effect = ValueError("Invalid state")
    app.dependency_overrides[get_portfolio_service] = lambda: fake_service
    try:
        r = authed_client.get("/api/portfolio/actual/allocations")
        assert r.status_code == 422
        assert "Invalid state" in r.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_portfolio_service, None)


def test_actual_transactions_route_and_note_update(authed_client, isolated_api_portfolio):
    import tools.portfolio.trading as trading
    trading.execute_trade.invoke({
        "symbol": "PTT",
        "asset_type": "Stock",
        "action": "buy",
        "units": 100.0,
        "price": 35.0,
        "currency": "THB",
        "notes": "Initial trade note",
    })

    # GET transactions
    r = authed_client.get("/api/portfolio/actual/transactions")
    assert r.status_code == 200
    data = r.json()
    assert data["portfolio_id"] == "default"
    assert len(data["transactions"]) == 1
    tx = data["transactions"][0]
    assert tx["symbol"] == "PTT"
    assert tx["action"] == "BUY"
    assert tx["units"] == 100.0
    assert tx["price"] == 35.0
    assert tx["notes"] == "Initial trade note"
    assert data["summary"]["total_buy_count"] == 1
    assert data["summary"]["total_buy_thb"] == 3500.0

    tx_id = tx["transaction_id"]

    # PATCH note
    patch_r = authed_client.patch(
        f"/api/portfolio/actual/transactions/{tx_id}/note",
        json={"notes": "Updated note via API"}
    )
    assert patch_r.status_code == 200
    updated_tx = patch_r.json()
    assert updated_tx["transaction_id"] == tx_id
    assert updated_tx["notes"] == "Updated note via API"

    # GET again to verify persistence
    r2 = authed_client.get("/api/portfolio/actual/transactions")
    assert r2.status_code == 200
    assert r2.json()["transactions"][0]["notes"] == "Updated note via API"


def test_actual_transactions_keeps_pvd_rows_without_changing_buy_sell_summary(authed_client, monkeypatch):
    """Existing transaction consumers still receive their ordinary trade totals."""
    import json

    base = {"Timestamp": "2026-09-30 00:00:00", "Currency": "THB", "Notes": ""}
    metadata = json.dumps({"as_of_date": "2026-09-30", "total_nav": "1250.00"})
    rows = [
        dict(base, Transaction_ID="stock-buy", Symbol="PTT", Action="BUY", Units="100", Price="35", Cost_THB="3500.00", Realized_PnL_THB=""),
        dict(base, Transaction_ID="stock-sell", Symbol="PTT", Action="SELL", Units="20", Price="40", Cost_THB="700.00", Realized_PnL_THB="100.00"),
        dict(base, Transaction_ID="pvd-snapshot", Symbol="PVD_SINSA_FI", Action="PVD_SNAPSHOT", Units="123.4567", Price="10.1234", Cost_THB="900.00", Realized_PnL_THB="", Gross_Amount="1250.00", Reconciliation_Adjustment="0.01", Source="BBLAM_PVD", Asset_Type="PVD", Cash_Adjusted="NO", PVD_Metadata_JSON=metadata),
    ]
    service = MagicMock()
    from tools.portfolio.services.ledger_service import PortfolioLedgerService; service.get_structured_trades_log.return_value = rows; service.compute_transactions_summary.side_effect = PortfolioLedgerService.compute_transactions_summary
    monkeypatch.setitem(app.dependency_overrides, get_portfolio_service, lambda: service)

    response = authed_client.get("/api/portfolio/actual/transactions?portfolio_id=mixed")
    assert response.status_code == 200
    data = response.json()
    service.get_structured_trades_log.assert_called_once_with(portfolio_id="mixed", symbol=None)
    assert data["portfolio_id"] == "mixed"
    assert data["summary"] == {
        "total_buy_count": 1,
        "total_sell_count": 1,
        "total_buy_thb": 3500.0,
        "total_sell_thb": 800.0,
        "total_realized_pnl_thb": 100.0,
    }
    assert len(data["transactions"]) == 3
    pvd = next(row for row in data["transactions"] if row["action"] == "PVD_SNAPSHOT")
    assert pvd["gross_amount"] == "1250.00"
    assert pvd["pvd_metadata_json"] == metadata
    assert pvd["asset_type"] == "PVD"
    assert pvd["cash_adjusted"] == "NO"
    assert pvd["reconciliation_adjustment"] == "0.01"
    assert next(row for row in data["transactions"] if row["transaction_id"] == "stock-buy")["reconciliation_adjustment"] is None


@pytest.mark.parametrize("source", ["historical", "live"])
def test_fx_rate_route_returns_real_rate(authed_client, source):
    fake_service = MagicMock()
    fake_service.fetch_fx_rate.return_value = (34.1234, source)
    app.dependency_overrides[get_portfolio_service] = lambda: fake_service
    try:
        r = authed_client.get("/api/portfolio/actual/fx-rate?date=2026-08-14&portfolio_id=default")
        assert r.status_code == 200
        assert r.json() == {"date": "2026-08-14", "currency_pair": "USDTHB", "rate": 34.1234, "source": source}
        fake_service.fetch_fx_rate.assert_called_once_with(date_str="2026-08-14")
    finally:
        app.dependency_overrides.pop(get_portfolio_service, None)


def test_fx_rate_route_fails_closed_on_fallback(authed_client):
    """A placeholder rate must never reach a form as if it were a market rate."""
    fake_service = MagicMock()
    fake_service.fetch_fx_rate.return_value = (36.5, "fallback")
    app.dependency_overrides[get_portfolio_service] = lambda: fake_service
    try:
        r = authed_client.get("/api/portfolio/actual/fx-rate?date=2026-08-14")
        assert r.status_code == 503
        assert "36.5" not in r.text
    finally:
        app.dependency_overrides.pop(get_portfolio_service, None)


def test_simulate_goal_route(authed_client):
    plan = {"current_amount": 566658.57, "target_amount": 10_000_000, "monthly_savings": 20_000, "months": 121, "annual_return_pct": 7}
    r = authed_client.post("/api/portfolio/actual/goals/simulate", json=plan)
    assert r.status_code == 200
    assert r.json()["projected_amount_thb"] == 4581383.52
    assert r.json()["months_to_reach"] == 212
    for wrong in ({"months": 0}, {"annual_return_pct": 61}, {"target_amount": 0}, {"monthly_savings": -1}):
        assert authed_client.post("/api/portfolio/actual/goals/simulate", json={**plan, **wrong}).status_code == 422


def _simulate_buckets(client, **shares):
    body = {"shares": [{"bucket_id": b, "share_pct": s} for b, s in shares.items()]}
    return client.post("/api/portfolio/actual/allocations/simulate", json=body)


def _three_buckets(asset_types=("Stock", "Stock", "Cash")):
    from tools.portfolio.domain.models import AllocationTarget, Holding, PortfolioState

    symbols = ("AAA", "BBB", "CASH_THB")
    return PortfolioState(
        last_updated="2026-12-24",
        allocation_targets=[AllocationTarget(bucket_id=b, name=b, target_percent=p) for b, p in (("a", 50), ("b", 30), ("c", 20))],
        holdings=[
            Holding(symbol=s, asset_type=t, units=v, current_price_thb=1, avg_cost_thb=1, bucket_id=b)
            for s, t, v, b in zip(symbols, asset_types, (333.33, 333.33, 333.35), ("a", "b", "c"))
        ],
    )


def test_simulated_bucket_moves_cancel_out_and_store_nothing(authed_client, isolated_api_portfolio):
    from tools.portfolio import core

    post, state = core._load_or_init()
    new = _three_buckets()
    state.allocation_targets, state.holdings = new.allocation_targets, new.holdings
    core._save(post, state)
    before = authed_client.get("/api/portfolio/actual/state").json()

    r = _simulate_buckets(authed_client, a=33.34, b=33.33, c=33.33)
    assert r.status_code == 200
    body = r.json()
    assert round(sum(b["change_thb"] for b in body["buckets"]), 2) == 0
    assert round(sum(b["value_thb"] for b in body["buckets"]), 2) == body["total_thb"] == 1000.01

    assert _simulate_buckets(authed_client, a=100, b=0, c=0).json()["moved_thb"] == 666.68
    for wrong in ({"a": 50, "b": 50}, {"a": 50, "b": 30, "c": 10}, {"a": 50, "b": 30, "x": 20}):
        assert _simulate_buckets(authed_client, **wrong).status_code == 422
    assert authed_client.get("/api/portfolio/actual/state").json() == before


def test_simulated_buckets_leave_unsorted_holdings_alone_and_know_provident_funds():
    from decimal import Decimal
    from tools.portfolio.domain.calculations import simulate_bucket_shares

    shares = {"a": Decimal(50), "b": Decimal(30), "c": Decimal(20)}
    state = _three_buckets()
    assert simulate_bucket_shares(state, shares)["pvd"] == "none"
    assert simulate_bucket_shares(_three_buckets(("PVD", "PVD", "PVD")), shares)["pvd"] == "only"

    state = _three_buckets(("PVD", "Stock", "Cash"))
    state.holdings[1].bucket_id = None
    result = simulate_bucket_shares(state, shares)
    assert result["pvd"] == "mixed"
    assert (result["total_thb"], result["left_out_thb"]) == (Decimal("666.68"), Decimal("333.33"))
