"""The net worth routes. All data is made up."""
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from api.db.adapters import SqliteNetWorthItemsAdapter
from api.dependencies import get_net_worth_service
from api.main import app
from application.net_worth.ports import GoldPriceUnavailableError
from application.net_worth.service import NetWorthService

STATE = SimpleNamespace(holdings=[SimpleNamespace(
    symbol="AAA", asset_type="Stock", market_value_thb=Decimal("74.50"), status="active", units=1, price_as_of="2026-12-28",
    pvd_valuation=None, current_price_usd=None, avg_cost_usd=None, valuation_status=None,
)])


class Shops:
    price = Decimal("50000")

    def ornament_buy_thb(self):
        if self.price is None:
            raise GoldPriceUnavailableError("down")
        return self.price


@pytest.fixture
def shops():
    return Shops()


@pytest.fixture
def served(tmp_path, authed_client, shops):
    portfolios = SimpleNamespace(
        list_portfolios=lambda: [SimpleNamespace(id="p1", name="One")],
        get_structured_portfolio_state=lambda refresh_prices, portfolio_id: STATE,
        get_structured_performance_history=lambda portfolio_id: [
            {"Date": "2026-11-29", "Revision": "1", "Total_NAV_THB": "70.00", "Snapshot_ID": "PERF-1"},
        ],
        get_structured_trades_log=lambda portfolio_id: [{"Asset_Type": "Stock"}],
    )
    items = SqliteNetWorthItemsAdapter(db_path=str(tmp_path / "net_worth.sqlite"))
    app.dependency_overrides[get_net_worth_service] = lambda: NetWorthService(portfolios, items, shops, lambda: date(2026, 12, 28))
    yield authed_client
    app.dependency_overrides.pop(get_net_worth_service)


def test_it_needs_a_session(client):
    assert client.get("/api/net-worth").status_code == 401
    assert client.delete("/api/net-worth/items/x").status_code == 401


def test_assets_and_debts_are_typed_in_changed_and_closed(served):
    body = served.get("/api/net-worth").json()
    assert (body["net_thb"], body["items"], body["portfolios"][0]["newest_day"]) == (74.5, [], "2026-12-28")

    assert body["months"] == [
        {"day": "2026-11-30", "net_thb": 70.0, "assets_thb": 70.0, "debts_thb": 0.0, "started": []},
        {"day": "2026-12-28", "net_thb": 74.5, "assets_thb": 74.5, "debts_thb": 0.0, "started": []},
    ]
    assert body["change_thb"] == 4.5

    served.post("/api/net-worth/items", json={"kind": "asset", "name": "Bank", "category": "bank", "amount_thb": 25.5, "day": "2026-12-01"})
    r = served.post("/api/net-worth/items", json={"kind": "debt", "name": "Loan", "category": "car_loan", "amount_thb": 40, "day": "2026-12-01"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["assets_thb"], body["debts_thb"], body["net_thb"]) == (100.0, 40.0, 60.0)
    assert [(g["access"], g["share_pct"]) for g in body["access"]] == [("now", 25.5), ("days", 74.5), ("tied", 0.0)]
    # Typing in what was already there is not a gain
    assert (body["change_thb"], body["months"][1]["started"]) == (4.5, ["Bank", "Loan"])

    loan = f"/api/net-worth/items/{body['items'][0]['item_id']}"
    body = served.put(f"{loan}/amounts/2026-12-28", json={"amount_thb": 30}).json()
    assert body["items"][0]["amounts"] == [
        {"day": "2026-12-01", "amount_thb": 40.0, "gold_baht": None}, {"day": "2026-12-28", "amount_thb": 30.0, "gold_baht": None},
    ]
    assert served.put(loan, json={"name": "Car loan", "category": "car_loan"}).json()["items"][0]["name"] == "Car loan"
    assert served.delete(f"{loan}/amounts/2026-12-28").json()["net_thb"] == 60.0
    body = served.put(f"{loan}/closed", json={"closed_on": "2026-12-28"}).json()
    assert (body["net_thb"], body["items"][0]["closed_on"]) == (100.0, "2026-12-28")
    assert len(served.delete(loan).json()["items"]) == 1


def test_wrong_entries_and_unknown_items_are_refused(served):
    entry = {"kind": "asset", "name": "Bank", "category": "bank", "amount_thb": 1, "day": "2026-12-01"}
    for wrong in ({"amount_thb": -1}, {"day": "2026-12-29"}, {"category": "card"}, {"category": "yacht"}, {"kind": "gift"}):
        assert served.post("/api/net-worth/items", json={**entry, **wrong}).status_code == 422, wrong
    assert served.put("/api/net-worth/items/x/amounts/2026-12-01", json={"amount_thb": 1}).status_code == 404
    assert served.put("/api/net-worth/items/x/closed", json={}).status_code == 422


def test_gold_is_entered_by_weight(served, shops):
    shops.price = None
    assert served.post("/api/net-worth/gold", json={"name": "Ring", "gold_baht": 0.5}).status_code == 503
    shops.price = Decimal("50000")
    body = served.post("/api/net-worth/gold", json={"name": "Ring", "gold_baht": 0.5}).json()
    assert (body["net_thb"], body["gold_price"]) == (25074.5, {"day": "2026-12-28", "buy_thb": 50000.0})
    ring = body["items"][0]
    assert ring["latest"] == {"day": "2026-12-28", "amount_thb": 25000.0, "gold_baht": 0.5}
    gold = f"/api/net-worth/items/{ring['item_id']}/gold"
    assert served.put(gold, json={"gold_baht": 1.5}).json()["net_thb"] == 75074.5
    assert served.put(gold, json={"gold_baht": 0}).status_code == 422
    assert served.put("/api/net-worth/items/x/gold", json={"gold_baht": 1}).status_code == 404
