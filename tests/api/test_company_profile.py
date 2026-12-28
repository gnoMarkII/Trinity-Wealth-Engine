from fastapi.testclient import TestClient

from api.auth import require_session
from api.dependencies import get_company_profile_service
from api.main import app

FOUND = {
    "ticker": "T01", "industry": "Tools", "summary_th": "ขาย", "business": "Sells.", "summary_of": "x", "revenue_year": "", "missing": [],
    "revenue_parts": [{"kind": "place", "name": None, "percent": "12.5"}], "checked_at": "2027-01-04T00:00:00+00:00", "ask_again_at": "x",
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
    assert body["revenue_year"] is None and "summary_of" not in body
