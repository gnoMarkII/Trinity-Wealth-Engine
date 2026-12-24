"""GET /api/macro/economic-calendar and the same dates as Hermes reads them."""
from __future__ import annotations

from datetime import date, datetime, time, timezone
import json

from application.macro.economic_calendar_service import EconomicCalendarService
from core.macro.economic_calendar import EconomicRelease


class _Source:
    source_id = "fed"
    name = "Federal Reserve"
    is_yearly = False

    def fetch(self):
        return [EconomicRelease("fed_rate", date(2027, month, 27), time(14, 0)) for month in (1, 10)]


class _Store:
    def load(self, source_id):
        return None

    def save(self, source_id, fetched_at, releases):
        pass


def _service() -> EconomicCalendarService:
    return EconomicCalendarService([_Source()], _Store(), now=lambda: datetime(2026, 12, 24, 5, tzinfo=timezone.utc))


def test_route_returns_thai_dates_and_the_state_of_each_source(client, authed_client):
    from api.dependencies import get_economic_calendar_service

    app = authed_client.app
    app.dependency_overrides[get_economic_calendar_service] = _service
    try:
        response = authed_client.get("/api/macro/economic-calendar")
    finally:
        app.dependency_overrides.pop(get_economic_calendar_service)
    assert response.status_code == 200
    data = response.json()
    assert [(e["event_date"], e["event_time"]) for e in data["events"]] == [("2027-01-28", "02:00"), ("2027-10-28", "01:00")]
    assert data["sources"][0]["status"] == "current"


def test_hermes_gets_the_next_economic_and_stock_dates(monkeypatch):
    import api.dependencies as deps
    from tools.hermes_bridge.trinity_mcp_server import get_upcoming_economic_events

    deps.get_manager_chat_service()

    class Stocks:
        def get_calendar(self, portfolio_id):
            return {"events": [{"ticker": "MSFT", "days_until": 3}, {"ticker": "V", "days_until": -3}], "tickers_failed": ["PYPL"]}

    monkeypatch.setattr(deps, "get_portfolio_calendar_service", Stocks)
    monkeypatch.setattr(deps, "get_economic_calendar_service", _service)
    answer = json.loads(get_upcoming_economic_events.invoke({}))
    assert [e["event_date"] for e in answer["economic_events_next_60_days"]] == ["2027-01-28"]
    assert [e["ticker"] for e in answer["stock_events"]] == ["MSFT"]
    assert answer["stocks_not_read"] == ["PYPL"] and answer["economic_sources_not_up_to_date"] == []
