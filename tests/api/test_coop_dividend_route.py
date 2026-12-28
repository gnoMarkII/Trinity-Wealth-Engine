"""PUT and DELETE of the dividend rate of one accounting year of cooperative shares. All data is made up."""
from types import SimpleNamespace

import pytest

from api.dependencies import get_portfolio_application
from api.main import app
from tests.unit.portfolio.test_coop_shares import COOP, Desk

URL = "/api/portfolio/actual/holdings/coop_demo/coop-dividends/2026-12-31"


@pytest.fixture
def desk(tmp_path, monkeypatch):
    desk = Desk(tmp_path, monkeypatch)
    desk.trade(units=1200, date="2025-12-01")
    app.dependency_overrides[get_portfolio_application] = lambda: SimpleNamespace(cash_flow_service=desk.cash_flows)
    yield desk
    app.dependency_overrides.pop(get_portfolio_application)


def _rounds(response):
    assert response.status_code == 200, response.text
    return next(h for h in response.json()["holdings"] if h["symbol"] == COOP)["dividend_rounds"]


def test_a_rate_is_entered_and_taken_back(authed_client, desk):
    (rnd,) = _rounds(authed_client.put(URL, json={"rate_percent": 5, "pay_date": "2027-02-15"}))
    assert (rnd["status"], rnd["net_thb"], rnd["tax_rate"]) == ("upcoming", 600.0, 0.0)
    assert rnd["coop_year"] == {"year_end": "2026-12-31", "rate_percent": 5.0, "pay_date": "2027-02-15"}
    assert _rounds(authed_client.delete(URL)) == []


def test_what_cannot_be_estimated_is_refused(authed_client, desk):
    assert authed_client.put(URL, json={"rate_percent": 0, "pay_date": "2027-02-15"}).status_code == 422
    assert authed_client.put(URL, json={"rate_percent": 5, "pay_date": "2026-12-30"}).status_code == 422
    assert authed_client.delete(URL).status_code == 422
