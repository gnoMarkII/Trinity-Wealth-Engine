"""GET /api/portfolio/actual/yearly and the profit added to the performance rows."""
from datetime import datetime
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from api.dependencies import get_portfolio_service, get_yearly_report_service
from api.main import app
from core.market_calendar import BANGKOK_TZ
from tools.portfolio.adapters.yearly_report_store_adapter import YearlyReportStoreAdapter
from tools.portfolio.domain.history_rebuild import PriceHistory
from tools.portfolio.services.yearly_report_service import YearlyReportService

TRADES = [
    {
        "Transaction_ID": "t1", "Timestamp": "2026-12-21T12:00:00", "Symbol": "AAA", "Action": "BUY", "Units": "100",
        "Price": "10", "Currency": "THB", "FX_Rate": "", "Net_Amount": "", "Realized_PnL_THB": "", "Notes": "",
    }
]
CLOSES = tuple((f"2026-12-{day}", D(price)) for day, price in ((21, "10"), (22, "11"), (23, "12"), (24, "15")))


@pytest.fixture
def closes():
    return {"AAA": PriceHistory("Stock", CLOSES), "SPY": PriceHistory("Stock", CLOSES)}


@pytest.fixture
def yearly(authed_client, tmp_path, closes):
    repo = SimpleNamespace(
        read_trade_log=lambda pid: list(TRADES) if pid == "default" else [],
        load_state=lambda pid: SimpleNamespace(
            holdings=[SimpleNamespace(symbol="AAA", units=100, asset_type="Stock", status="active")]
        ),
    )
    prices = SimpleNamespace(
        fetch_closes=lambda symbol, currency, start: closes[symbol],
        fetch_usd_thb=lambda start: (("2026-12-01", D("30")),),
    )
    service = YearlyReportService(
        repo, prices, YearlyReportStoreAdapter(tmp_path / "yearly"),
        clock=lambda: datetime(2026, 12, 25, 9, 0, tzinfo=BANGKOK_TZ), start=lambda work: work(),
    )
    app.dependency_overrides[get_yearly_report_service] = lambda: service
    return authed_client


def test_a_year_arrives_as_numbers(yearly):
    body = yearly.get("/api/portfolio/actual/yearly").json()
    assert (body["refreshing"], body["problem"], body["built_at"]) == (False, None, "2026-12-25T09:00:00+07:00")
    (year,) = body["years"]
    assert {k: year[k] for k in ("year", "last_day", "net_bought", "profit", "end_value", "portfolio_pct", "held_pct")} == {
        "year": 2026, "last_day": "2026-12-24", "net_bought": 1000.0, "profit": 500.0, "end_value": 1500.0,
        "portfolio_pct": 50.0, "held_pct": None,
    }
    assert year["assets"] == [{"symbol": "AAA", "profit": 500.0}]
    assert year["points"][-1] == {"day": "2026-12-24", "portfolio_pct": 50.0, "index_pct": 50.0, "held_pct": None}
    assert year["months"] == [{"month": "2026-12", "portfolio_pct": 50.0, "index_pct": 50.0}]


def test_a_portfolio_without_trades_says_so(yearly):
    body = yearly.get("/api/portfolio/actual/yearly", params={"portfolio_id": "empty"}).json()
    assert body == {
        "refreshing": False, "problem": {"reason": "no_trades", "symbols": []}, "built_at": None, "late_navs": [], "years": [],
    }


def test_a_refresh_brings_in_a_nav_that_came_out_late(yearly, closes):
    closes["AAA"] = PriceHistory("Fund", CLOSES[:-1])
    first = yearly.get("/api/portfolio/actual/yearly").json()
    assert (first["late_navs"], first["years"][0]["profit"]) == ([{"symbol": "AAA", "day": "2026-12-23"}], 200)

    closes["AAA"] = PriceHistory("Fund", CLOSES)
    assert yearly.get("/api/portfolio/actual/yearly").json() == first
    response = yearly.post("/api/portfolio/actual/yearly/refresh")
    body = response.json()
    assert (response.status_code, body["late_navs"], body["years"][0]["profit"]) == (202, [], 500)


def test_an_id_that_is_a_path_is_refused(yearly):
    assert yearly.get("/api/portfolio/actual/yearly", params={"portfolio_id": "../x"}).status_code == 422
    assert yearly.post("/api/portfolio/actual/yearly/refresh", params={"portfolio_id": "../x"}).status_code == 422


def test_performance_rows_carry_the_profit_of_the_day(yearly):
    row = {"Date": "2026-12-25", "Total_NAV": "1500", "Total_Cost": "1000", "Unrealized_PnL": "480", "Cash_Balance": "0"}
    app.dependency_overrides[get_portfolio_service] = lambda: SimpleNamespace(
        get_structured_performance_history=lambda days, portfolio_id: [row]
    )
    try:
        yearly.get("/api/portfolio/actual/yearly")
        (sent,) = yearly.get("/api/portfolio/actual/performance").json()
    finally:
        app.dependency_overrides.pop(get_portfolio_service)
    assert (sent["Unrealized_PnL"], sent["Profit_Unrealized"], sent["Profit_Realized"], sent["Profit_Day"]) == (480, 500, 0, 300)


def test_needs_a_session(client):
    assert client.get("/api/portfolio/actual/yearly").status_code == 401
    assert client.post("/api/portfolio/actual/yearly/refresh").status_code == 401
