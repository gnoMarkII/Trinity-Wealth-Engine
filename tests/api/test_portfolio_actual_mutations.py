"""Tests for Actual Portfolio Hub Mutation Endpoints (/api/portfolio/actual/*)."""
import sys
from unittest.mock import MagicMock, patch
import pytest
from filelock import Timeout


@pytest.fixture
def isolated_mutation_portfolio(tmp_path, monkeypatch):
    """Set up isolated vault path and reattach modules for mutation API tests."""
    from tests.conftest import _reset_portfolio_modules
    mods = _reset_portfolio_modules(tmp_path, monkeypatch)
    core = mods.core
    watchlist = mods.watchlist
    goals = mods.goals

    # Initialize basic holdings
    post, state = core._load_or_init()
    h_cash = core.Holding(
        symbol="CASH_THB",
        asset_type="Cash",
        units=100_000.0,
        current_price_thb=1.0,
        avg_cost_thb=1.0,
    )
    h_stock = core.Holding(
        symbol="PTT",
        asset_type="Stock",
        units=100.0,
        current_price_thb=35.0,
        avg_cost_thb=30.0,
        bucket_id="thai_equities",
    )
    state.holdings = [h_cash, h_stock]
    core._save(post, state)

    watchlist.add_to_watchlist.invoke({"symbol": "TSLA", "asset_type": "Stock", "target_price": 250.0})
    goals.set_goal.invoke({"name": "Retirement Fund", "target_amount_thb": 10_000_000.0, "goal_type": "nav_target"})

    return tmp_path


def test_upsert_allocation_targets(authed_client, isolated_mutation_portfolio):
    payload = {
        "targets": [
            {"bucket_id": "us_growth", "name": "US Growth", "target_percent": 60.0, "color": "#10B981"},
            {"bucket_id": "cash", "name": "Cash Reserve", "target_percent": 40.0, "color": "#6B7280"}
        ]
    }
    r = authed_client.put("/api/portfolio/actual/allocations/targets", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert len(data["allocation_targets"]) == 2
    assert data["allocation_targets"][0]["bucket_id"] == "us_growth"


def test_assign_holding_bucket(authed_client, isolated_mutation_portfolio):
    authed_client.put("/api/portfolio/actual/allocations/targets", json={"targets": [{"bucket_id": "energy_sector", "name": "Energy", "target_percent": 100.0, "color": None}]})
    r = authed_client.put("/api/portfolio/actual/holdings/PTT/bucket", json={"bucket_id": "energy_sector"})
    assert r.status_code == 200
    data = r.json()
    ptt = next((h for h in data["holdings"] if h["symbol"] == "PTT"), None)
    assert ptt is not None
    assert ptt["bucket_id"] == "energy_sector"


def test_assign_holding_bucket_invalid_raises_400(authed_client, isolated_mutation_portfolio):
    r = authed_client.put("/api/portfolio/actual/holdings/PTT/bucket", json={"bucket_id": "non_existent_bucket"})
    assert r.status_code == 422


def test_batch_assign_holding_buckets(authed_client, isolated_mutation_portfolio):
    authed_client.put("/api/portfolio/actual/allocations/targets", json={"targets": [{"bucket_id": "blue_chips", "name": "Blue Chips", "target_percent": 100.0, "color": None}]})
    r = authed_client.put("/api/portfolio/actual/holdings/batch-bucket", json={"symbols": ["PTT"], "bucket_id": "blue_chips"})
    assert r.status_code == 200
    data = r.json()
    ptt = next((h for h in data["holdings"] if h["symbol"] == "PTT"), None)
    assert ptt["bucket_id"] == "blue_chips"


def test_batch_remove_holdings(authed_client, isolated_mutation_portfolio):
    r = authed_client.post("/api/portfolio/actual/holdings/batch-delete", json={"symbols": ["PTT"]})
    assert r.status_code == 200
    data = r.json()
    assert not any(h["symbol"] == "PTT" for h in data["holdings"])


def test_reset_portfolio_clean_slate(authed_client, isolated_mutation_portfolio):
    r = authed_client.post("/api/portfolio/actual/reset")
    assert r.status_code == 200
    data = r.json()
    assert len(data["holdings"]) == 2
    assert all(h["symbol"] in ("CASH_THB", "CASH_USD") for h in data["holdings"])
    assert all(h["units"] == 0.0 for h in data["holdings"])
    assert data["summary"]["total_value_thb"] == 0.0


def test_execute_trade_endpoint(authed_client, isolated_mutation_portfolio):
    payload = {
        "symbol": "AAPL",
        "asset_type": "Stock",
        "action": "buy",
        "units": 10.0,
        "price": 180.0,
        "currency": "THB",
        "bucket_id": "tech_stocks"
    }
    r = authed_client.post("/api/portfolio/actual/trade", json=payload)
    assert r.status_code == 200
    data = r.json()
    aapl = next((h for h in data["holdings"] if h["symbol"] == "AAPL"), None)
    assert aapl is not None
    assert aapl["units"] == 10.0
    assert aapl["bucket_id"] == "tech_stocks"


def test_manage_cash_flow_endpoint(authed_client, isolated_mutation_portfolio):
    payload = {
        "amount": 50_000.0,
        "action": "deposit",
        "currency": "THB",
        "idempotency_key": "cash-flow-api-replay-1",
    }
    r = authed_client.post("/api/portfolio/actual/cashflow", json=payload)
    assert r.status_code == 200
    data = r.json()
    cash = next((h for h in data["holdings"] if h["symbol"] == "CASH_THB"), None)
    assert cash["units"] == 150_000.0

    replay = authed_client.post("/api/portfolio/actual/cashflow", json=payload)
    assert replay.status_code == 200
    replay_cash = next((h for h in replay.json()["holdings"] if h["symbol"] == "CASH_THB"), None)
    assert replay_cash["units"] == 150_000.0


def test_an_old_deposit_leaves_cash_alone(authed_client, isolated_mutation_portfolio):
    payload = {"amount": 50_000.0, "action": "deposit", "date": "2025-03-01", "history_only": True}
    r = authed_client.post("/api/portfolio/actual/cashflow", json=payload)
    assert r.status_code == 200
    assert next(h for h in r.json()["holdings"] if h["symbol"] == "CASH_THB")["units"] == 100_000.0


def test_record_income_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.post("/api/portfolio/actual/income", json={"income_type": "Dividend", "amount_thb": 2_500.0, "source_symbol": "PTT"})
    assert r.status_code == 200
    data = r.json()
    assert data["summary"]["passive_income_ytd"] == 2_500.0


def test_delete_income_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.post("/api/portfolio/actual/income", json={"income_type": "Interest", "amount_thb": 1_200.0})
    assert r.status_code == 200
    records = r.json()["income_records"]
    assert [rec["amount_thb"] for rec in records] == [1_200.0]
    cash_before = next(h for h in r.json()["holdings"] if h["symbol"] == "CASH_THB")["units"]

    e = authed_client.put(f"/api/portfolio/actual/income/{records[0]['income_id']}", json={"amount_thb": 1_500.0})
    assert e.status_code == 200
    assert e.json()["income_records"][0]["amount_thb"] == 1_500.0
    assert next(h for h in e.json()["holdings"] if h["symbol"] == "CASH_THB")["units"] == cash_before + 300.0
    assert authed_client.put(f"/api/portfolio/actual/income/{records[0]['income_id']}", json={"amount_thb": 0}).status_code == 422
    cash_before += 300.0

    d = authed_client.delete(f"/api/portfolio/actual/income/{records[0]['income_id']}")
    assert d.status_code == 200
    data = d.json()
    assert data["income_records"] == []
    assert data["summary"]["passive_income_ytd"] == 0.0
    assert next(h for h in data["holdings"] if h["symbol"] == "CASH_THB")["units"] == cash_before - 1_500.0


def test_confirm_dividend_endpoint(authed_client, isolated_mutation_portfolio, monkeypatch):
    from tools.portfolio.core import _load_or_init, _save

    monkeypatch.setattr("tools.portfolio.domain.calculations.DIVIDENDS_CONFIRMED_FROM", "2000-01-01")
    post, state = _load_or_init()
    dividend = {"symbol": "PTT", "dps": 1.0, "currency": "THB", "units_held": 100, "status": "upcoming", "tax_rate": 0.1,
                "gross_native": 100.0, "net_native": 90.0, "gross_thb": 100.0, "net_thb": 90.0, "fx_rate": 1.0}
    ptt = next(h for h in state.holdings if h.symbol == "PTT")
    ptt.dividend_rounds = [type(state).model_validate({
        "last_updated": "2026-01-01", "closed_dividend_rounds": [{**dividend, "ex_date": ex, "pay_date": pay}],
    }).closed_dividend_rounds[0] for ex, pay in (("2026-01-05", "2026-01-20"), ("2026-01-06", "2099-01-20"))]
    _save(post, state)
    url = "/api/portfolio/actual/dividends/confirm"

    done = authed_client.post(url, json={"symbol": "PTT", "ex_date": "2026-01-05", "amount": 89.5})
    assert done.status_code == 200
    assert next(h for h in done.json()["holdings"] if h["symbol"] == "CASH_THB")["units"] == 100_089.5
    [record] = done.json()["income_records"]
    assert (record["cash_currency"], record["cash_amount"], record["date"]) == ("THB", 89.5, "2026-01-20")

    again = authed_client.post(url, json={"symbol": "PTT", "ex_date": "2026-01-05"})
    early = authed_client.post(url, json={"symbol": "PTT", "ex_date": "2026-01-06"})
    zero = authed_client.post(url, json={"symbol": "PTT", "ex_date": "2026-01-06", "amount": 0})
    assert [r.status_code for r in (again, early, zero)] == [422, 422, 422]


def test_delete_income_endpoint_maps_errors(authed_client):
    """Unknown id -> 404, cash no longer covering the reversal -> 422."""
    # Use the error classes api.error_mapping holds (other fixtures reload tools.portfolio.*).
    import api.error_mapping as em
    from api.dependencies import get_portfolio_service
    from api.main import app

    svc = MagicMock()
    app.dependency_overrides[get_portfolio_service] = lambda: svc
    try:
        svc.delete_income.side_effect = em.IncomeRecordNotFoundError("ไม่พบรายการรายได้ 'x'")
        assert authed_client.delete("/api/portfolio/actual/income/x").status_code == 404
        svc.delete_income.side_effect = em.InsufficientCashError("เงินสด THB ไม่พอ")
        assert authed_client.delete("/api/portfolio/actual/income/x").status_code == 422
        svc.edit_income.side_effect = em.IncomeRecordNotFoundError("ไม่พบรายการรายได้ 'x'")
        assert authed_client.put("/api/portfolio/actual/income/x", json={"amount_thb": 5}).status_code == 404
    finally:
        app.dependency_overrides.pop(get_portfolio_service, None)


def test_edit_holding_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.put("/api/portfolio/actual/holdings/PTT/edit", json={"units": 200.0, "reason": "Stock split correction"})
    assert r.status_code == 200
    data = r.json()
    ptt = next((h for h in data["holdings"] if h["symbol"] == "PTT"), None)
    assert ptt["units"] == 200.0


def test_remove_holding_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.delete("/api/portfolio/actual/holdings/PTT")
    assert r.status_code == 200
    data = r.json()
    assert not any(h["symbol"] == "PTT" for h in data["holdings"])


def test_upsert_watchlist_item_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.put("/api/portfolio/actual/watchlist/MSFT", json={"asset_type": "Stock", "target_price": 420.0, "notes": "AI leader"})
    assert r.status_code == 200
    data = r.json()
    assert any(item["symbol"] == "MSFT" and item["target_price"] == 420.0 for item in data["items"])


def test_remove_watchlist_item_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.delete("/api/portfolio/actual/watchlist/TSLA")
    assert r.status_code == 200
    data = r.json()
    assert not any(item["symbol"] == "TSLA" for item in data["items"])


def test_upsert_goal_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.put("/api/portfolio/actual/goals/Dividend%20Target", json={"goal_type": "passive_income_ytd", "target_amount_thb": 100_000.0})
    assert r.status_code == 200
    data = r.json()
    assert any(g["name"] == "Dividend Target" and g["target_amount_thb"] == 100_000.0 for g in data["goals"])


def test_remove_goal_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.delete("/api/portfolio/actual/goals/Retirement%20Fund")
    assert r.status_code == 200
    data = r.json()
    assert not any(g["name"] == "Retirement Fund" for g in data["goals"])


def test_mutation_value_error_mapping(authed_client, isolated_mutation_portfolio):
    # Invalid trade units should raise ValueError and map to 400
    r = authed_client.post("/api/portfolio/actual/trade", json={
        "symbol": "AAPL", "asset_type": "Stock", "action": "buy", "units": -5.0, "price": 100.0
    })
    assert r.status_code == 422
    assert "units ต้องมากกว่า 0" in r.json()["detail"]


def test_mutation_timeout_error_mapping(authed_client, isolated_mutation_portfolio):
    from api.main import app
    from api.dependencies import get_portfolio_service

    fake_service = MagicMock()
    fake_service.structured_execute_trade.side_effect = Timeout("test lock")
    app.dependency_overrides[get_portfolio_service] = lambda: fake_service
    try:
        r = authed_client.post("/api/portfolio/actual/trade", json={
            "symbol": "AAPL", "asset_type": "Stock", "action": "buy", "units": 5.0, "price": 100.0
        })
        assert r.status_code == 503
        assert "timeout" in r.json()["detail"].lower()
    finally:
        app.dependency_overrides.pop(get_portfolio_service, None)


def test_append_journal_endpoint(authed_client, isolated_mutation_portfolio):
    r = authed_client.post("/api/portfolio/actual/journal", json={"entry": "Bought more PTT on dip."})
    assert r.status_code == 200
    data = r.json()
    assert any("Bought more PTT on dip." in e["content"] for e in data)


def test_rename_portfolio_endpoint(authed_client, isolated_mutation_portfolio):
    # 1. Create custom portfolio
    r_create = authed_client.post("/api/portfolio/create", json={"name": "พอร์ตเกษียณสุข"})
    assert r_create.status_code == 200
    port_id = r_create.json()["id"]

    # 2. Rename custom portfolio
    r_rename = authed_client.put(f"/api/portfolio/{port_id}/rename", json={"name": "พอร์ตอิสรภาพทางการเงิน"})
    assert r_rename.status_code == 200
    assert r_rename.json()["name"] == "พอร์ตอิสรภาพทางการเงิน"

    # 3. Verify in portfolio list
    r_list = authed_client.get("/api/portfolio/list")
    assert r_list.status_code == 200
    meta = next(p for p in r_list.json() if p["id"] == port_id)
    assert meta["name"] == "พอร์ตอิสรภาพทางการเงิน"


def test_rename_default_portfolio_endpoint(authed_client, isolated_mutation_portfolio):
    # Rename default portfolio
    r_rename = authed_client.put("/api/portfolio/default/rename", json={"name": "พอร์ตลงทุนหลัก (VIP)"})
    assert r_rename.status_code == 200
    assert r_rename.json()["name"] == "พอร์ตลงทุนหลัก (VIP)"

    # Verify default portfolio name updated in list
    r_list = authed_client.get("/api/portfolio/list")
    assert r_list.status_code == 200
    meta = next(p for p in r_list.json() if p["id"] == "default")
    assert meta["name"] == "พอร์ตลงทุนหลัก (VIP)"


def test_edit_and_delete_transaction_endpoints(authed_client, isolated_mutation_portfolio):
    # 1. Execute a trade
    r_trade = authed_client.post("/api/portfolio/actual/trade", json={
        "symbol": "NVDA", "asset_type": "Stock", "action": "buy", "units": 50.0, "price": 30.0, "currency": "THB"
    })
    assert r_trade.status_code == 200
    trade_data = r_trade.json()
    nvda_holding = next(h for h in trade_data["holdings"] if h["symbol"] == "NVDA")
    assert nvda_holding["units"] == 50.0

    # 2. Get transaction list to find tx_id
    r_txs = authed_client.get("/api/portfolio/actual/transactions")
    assert r_txs.status_code == 200
    txs = r_txs.json()["transactions"]
    assert len(txs) >= 1
    tx_id = txs[0]["transaction_id"]

    # 3. Edit transaction units and price
    r_edit = authed_client.put(f"/api/portfolio/actual/transactions/{tx_id}", json={
        "units": 60.0,
        "price": 32.0,
        "notes": "Edited note via API",
        "adjust_cash": True,
    })
    assert r_edit.status_code == 200
    edit_data = r_edit.json()
    nvda_holding_edited = next(h for h in edit_data["holdings"] if h["symbol"] == "NVDA")
    assert nvda_holding_edited["units"] == 60.0

    # 4. Delete transaction
    r_del = authed_client.delete(f"/api/portfolio/actual/transactions/{tx_id}?adjust_cash=true")
    assert r_del.status_code == 200
    del_data = r_del.json()
    assert not any(h["symbol"] == "NVDA" for h in del_data["holdings"])


def test_transaction_ledger_sell_summary_calculation(authed_client, isolated_mutation_portfolio):
    # 1. Deposit cash
    authed_client.post("/api/portfolio/actual/cash-flow", json={
        "action": "deposit", "amount": 2000.0, "currency": "THB"
    })

    # 2. Buy 100 units at 10 THB (Cost = 1,000 THB)
    r_buy = authed_client.post("/api/portfolio/actual/trade", json={
        "symbol": "TESTCO", "asset_type": "Stock", "action": "buy", "units": 100.0, "price": 10.0, "currency": "THB"
    })
    assert r_buy.status_code == 200

    # 3. Sell 50 units at 15 THB (Gross = 750 THB, Cost = 500 THB, Realized PnL = 250 THB)
    r_sell = authed_client.post("/api/portfolio/actual/trade", json={
        "symbol": "TESTCO", "asset_type": "Stock", "action": "sell", "units": 50.0, "price": 15.0, "currency": "THB"
    })
    assert r_sell.status_code == 200

    # 4. Fetch transactions and verify summary calculation (TXN-04 / TXN-05)
    r_tx = authed_client.get("/api/portfolio/actual/transactions")
    assert r_tx.status_code == 200
    summary = r_tx.json()["summary"]

    assert summary["total_buy_count"] == 1
    assert summary["total_buy_thb"] == 1000.0
    assert summary["total_sell_count"] == 1
    # total_sell_thb must be actual sale proceeds (750.0 THB), not merely the cost basis (500.0 THB)
    assert summary["total_sell_thb"] == 750.0
    assert summary["total_realized_pnl_thb"] == 250.0


@pytest.mark.parametrize("amount", ["NaN", "Infinity", "-Infinity"])
def test_amounts_that_are_no_numbers_are_refused(authed_client, isolated_mutation_portfolio, amount):
    trade = {"symbol": "DEMOA", "asset_type": "Stock", "action": "buy", "units": 1, "price": 1}
    for path, body in [
        ("trade", {**trade, "units": amount}),
        ("trade", {**trade, "price": amount}),
        ("cashflow", {"amount": amount, "action": "deposit"}),
        ("income", {"income_type": "Other", "amount_thb": amount}),
    ]:
        assert authed_client.post(f"/api/portfolio/actual/{path}", json=body).status_code == 422


def test_a_bare_nan_in_the_request_is_refused(authed_client, isolated_mutation_portfolio):
    r = authed_client.post(
        "/api/portfolio/actual/cashflow", content='{"amount": NaN, "action": "deposit"}', headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "amount"]


@pytest.mark.parametrize("symbol", ["../../X", "..", "A\\B", "C:X", "/X", "", "A\nB"])
def test_a_symbol_that_could_name_another_folder_is_refused(authed_client, isolated_mutation_portfolio, symbol):
    trade = {"symbol": symbol, "asset_type": "Stock", "action": "buy", "units": 1, "price": 1}
    assert authed_client.post("/api/portfolio/actual/trade", json=trade).status_code == 422


@pytest.mark.parametrize("symbol", ["BRK-B", "DEMO.BK", "DEMO&P500(E)", "GOLD-99.99", "0700.HK", "DEMO FUND", "สหกรณ์ตัวอย่าง"])
def test_usual_symbols_can_still_be_bought(authed_client, isolated_mutation_portfolio, symbol):
    trade = {"symbol": symbol, "asset_type": "Fund", "action": "buy", "units": 1, "price": 1}
    r = authed_client.post("/api/portfolio/actual/trade", json=trade)
    assert r.status_code == 200, r.text
