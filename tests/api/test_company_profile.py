from fastapi.testclient import TestClient

from api.auth import require_session
from api.dependencies import get_company_profile_service
from api.main import app

FOUND = {
    "ticker": "T01", "industry": "Tools", "summary_th": "ขาย", "business": "Sells.", "summary_of": "x", "revenue_year": "", "missing": [],
    "revenue_parts": [{"kind": "place", "name": None, "percent": "12.5"}], "checked_at": "2027-01-04T00:00:00+00:00",
    "income_flow": {
        "currency": "USD", "year_end": "2026-12-31", "revenue": "1000", "revenue_change_pct": None, "split_fits": True,
        "stages": [{"kind": "net", "amount": "100.5", "change_pct": "2.5", "margin_pct": "10.1", "items": [{"kind": None, "label": "Freight", "amount": "-899.5", "change_pct": None}]}],
    },
    "advantage": {
        "level": "some", "high_pct": "15", "high_years": 5, "high_years_without_goodwill": 6, "is_estimate": True, "is_falling": True, "years": [{"end": "2027-01-31", "fiscal_year": 2026, "return_pct": "-4.5"}],
        "margin_middle_pct": None, "margin_lowest_pct": None, "sector_percentile": 91.5, "opinion": {"of": "x", "origins": ["cost"], "reason_th": "ถูกกว่า"},
    },
    "ask_again_at": "x",
}


class Service:
    def get(self, ticker):
        if ticker == "BAD":
            raise ValueError("Invalid ticker format")
        return FOUND


def test_company_profile_route():
    app.dependency_overrides[get_company_profile_service] = Service
    app.dependency_overrides[require_session] = lambda: {"user_id": "test_user"}
    try:
        client = TestClient(app)
        body = client.get("/api/equity/T01/company-profile").json()
        assert client.get("/api/equity/BAD/company-profile").status_code == 400
    finally:
        app.dependency_overrides.pop(get_company_profile_service)
        app.dependency_overrides.pop(require_session)
    assert body["revenue_parts"] == [{"kind": "place", "name": None, "percent": 12.5}]
    assert body["income_flow"]["stages"][0]["items"] == [{"kind": None, "label": "Freight", "amount": -899.5, "change_pct": None}]
    assert body["income_flow"]["stages"][0]["margin_pct"] == 10.1
    assert (body["advantage"]["years"][0]["return_pct"], body["advantage"]["high_pct"], body["advantage"]["years"][0]["fiscal_year"]) == (-4.5, 15, 2026)
    assert body["advantage"]["opinion"] == {"origins": ["cost"], "reason_th": "ถูกกว่า"}
    assert body["revenue_year"] is None and "summary_of" not in body
