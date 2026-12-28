"""GET /api/net-worth. All data is made up."""
from datetime import date
from decimal import Decimal

from api.dependencies import get_net_worth_service
from api.main import app
from core.portfolio.net_worth import OwnedAsset, OwnedPortfolio, add_up


class _Service:
    def get(self):
        held = [OwnedAsset("CASH_THB", "Cash", Decimal("25.50")), OwnedAsset("AAA", "Stock", Decimal("74.50"), valued_on=date(2026, 12, 28))]
        return add_up([OwnedPortfolio("p1", "One", held)], date(2026, 12, 28), ["Two"])


def test_it_needs_a_session(client):
    assert client.get("/api/net-worth").status_code == 401


def test_the_total_is_served(authed_client):
    app.dependency_overrides[get_net_worth_service] = _Service
    try:
        body = authed_client.get("/api/net-worth").json()
    finally:
        app.dependency_overrides.pop(get_net_worth_service)
    assert (body["total_thb"], body["is_complete"], body["unreadable"]) == (100.0, False, ["Two"])
    assert body["portfolios"][0]["oldest_day"] == "2026-12-28"
    assert [(g["access"], g["share_pct"]) for g in body["access"]] == [("now", 25.5), ("days", 74.5), ("tied", 0.0)]
