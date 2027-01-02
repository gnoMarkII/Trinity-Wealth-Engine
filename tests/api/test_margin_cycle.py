from fastapi.testclient import TestClient

from api.auth import require_session
from api.dependencies import get_margin_cycle_service
from api.main import app
from application.equity.margin_cycle_service import MarginCycleUnavailableError

FOUND = {
    "ticker": "T01", "status": "ok", "basis": "operating", "beats_pct": "98.6", "is_cyclical": False, "missing": [], "checked_at": "2027-01-04T00:00:00+00:00", "is_old": False,
    "margins": [{"end": "2026-12-28", "pct": "-32.7", "after_gap": True}], "prices": [{"month": "2026-12", "close": "10.5"}],
    "falls": [{"high_end": "2022-03-28", "high_pct": "50.0", "known_on": None, "low_end": "2022-09-28", "low_pct": "20.0", "is_over": True, "price_after_year_pct": None, "price_lowest_pct": "-4.5"}],
    "earnings": {"pe_now": None, "pe_at_average_profit": "20.0", "pe_at_usual_margin": "21.5"}, "form": 1,
    "book_value": {"now": "0.61", "usual": "1.16", "lowest": "0.55", "highest": "3.62", "beats_pct": "3.1", "since": "2010-05-31"},
    "debt": {"net_debt": "-5900000", "years_now": None, "years_at_average": "-2.2", "weakest_profit": "-7"}, "ask_again_at": "x",
}


class Service:
    def get(self, ticker):
        if ticker == "BAD":
            raise ValueError("Invalid ticker format")
        if ticker == "DOWN":
            raise MarginCycleUnavailableError(ticker)
        return FOUND


def test_margin_cycle_route():
    client = TestClient(app)
    assert client.get("/api/equity/T01/margin-cycle").status_code == 401
    app.dependency_overrides[get_margin_cycle_service] = Service
    app.dependency_overrides[require_session] = lambda: {"user_id": "test_user"}
    try:
        body = client.get("/api/equity/T01/margin-cycle").json()
        assert client.get("/api/equity/BAD/margin-cycle").status_code == 400
        assert client.get("/api/equity/DOWN/margin-cycle").status_code == 503
    finally:
        app.dependency_overrides.pop(get_margin_cycle_service)
        app.dependency_overrides.pop(require_session)
    assert body["margins"] == [{"end": "2026-12-28", "pct": -32.7, "after_gap": True}]
    assert (body["falls"][0]["price_lowest_pct"], body["earnings"]["pe_at_usual_margin"], body["beats_pct"]) == (-4.5, 21.5, 98.6)
    assert (body["basis"], body["book_value"]["now"], body["debt"]["net_debt"]) == ("operating", 0.61, -5900000)
    assert "form" not in body and "ask_again_at" not in body
