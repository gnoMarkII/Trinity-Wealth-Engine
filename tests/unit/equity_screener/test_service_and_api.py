"""Background building, failure handling and the HTTP contract of the screener."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from api.auth import require_session
from api.dependencies import get_equity_screener_service
from api.routers.screener_router import router
from application.equity.screener_ports import ScreenerDataError
from application.equity.screener_service import EquityScreenerService, ScreenerUnavailableError
from tests.unit.equity_screener.test_ranking import history, market, member


class Clock:
    now = datetime(2026, 12, 22, 9, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


class Store:
    def __init__(self):
        self.saved = []

    def load_latest(self):
        return self.saved[-1] if self.saved else None

    def save(self, snapshot):
        self.saved.append(snapshot)


class World:
    """A screener whose providers and background thread are under test control."""

    def __init__(self, symbols=("A", "B", "C")):
        self.symbols = list(symbols)
        self.error = None
        self.asked_elsewhere = []
        self.jobs = []
        self.clock = Clock()
        self.store = Store()
        self.members = {}
        self.rates = {"TWD": Decimal("0.03")}
        self.dividend_record = None  # symbols with a record of dividend growth; all when None
        self.service = self.new_service()

    def new_service(self):
        return EquityScreenerService(self, SecAccounts(self), OtherAccounts(self), Rates(self), self.store, clock=self.clock, start=self.jobs.append)

    def fetch_market_data(self):
        if self.error:
            raise self.error
        members = [self.members.get(s) or member(s) for s in self.symbols]
        if self.dividend_record is None:
            return market(members)
        return market(members, growers=self.dividend_record, dividend_growth_years=self.dividend_record)

    def run(self):
        while self.jobs:
            self.jobs.pop(0)()


class SecAccounts:
    def __init__(self, world):
        self.world = world

    def fetch_histories(self, symbols, as_of: date):
        return {s: history((200 - i,) * 5) for i, s in enumerate(symbols) if not s.startswith("F")}


class OtherAccounts(SecAccounts):
    def fetch_histories(self, symbols, as_of: date):
        self.world.asked_elsewhere = list(symbols)
        return {s: history(source="yahoo") for s in symbols}


class Rates:
    def __init__(self, world):
        self.world = world

    def fetch_usd_rates(self, currencies):
        return {c: self.world.rates[c] for c in currencies if c in self.world.rates}


@pytest.fixture
def world():
    return World()


@pytest.fixture
def client(world):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_session] = lambda: None
    app.dependency_overrides[get_equity_screener_service] = lambda: world.service
    return TestClient(app)


def test_first_view_builds_once_then_shows_the_ranking(world, client):
    assert client.get("/api/screener/us").status_code == 202
    assert client.get("/api/screener/us").json()["status"] == "building"
    assert len(world.jobs) == 1
    world.run()
    body = client.get("/api/screener/us", params={"recipe": "quality", "limit": 1})
    assert body.status_code == 200
    data = body.json()
    assert data["as_of"] == "2026-12-22" and data["returns_proven"] is False
    assert data["ranked_count"] == 2 and data["not_ranked"] == {"too_expensive": 1}
    stock = data["stocks"][0]
    assert (stock["symbol"], stock["rank"], stock["is_member"]) == ("A", 1, True)
    assert sum(f["weight"] for f in stock["factors"]) == 100
    assert not world.jobs


def test_old_ranking_is_shown_while_a_new_one_is_built(world):
    world.service.get_ranking("quality")
    world.run()
    world.clock.now += timedelta(hours=24)
    ranking = world.service.get_ranking("quality")
    assert ranking["status"] == "ready" and ranking["refreshing"] is True
    assert ranking["as_of"] == "2026-12-22" and len(world.jobs) == 1


def test_failure_keeps_the_old_ranking_and_waits_before_retrying(world):
    world.service.get_ranking("quality")
    world.run()
    world.clock.now += timedelta(hours=25)
    world.error = ScreenerDataError("Yahoo down")
    world.service.get_ranking("quality")
    world.run()
    ranking = world.service.get_ranking("quality")
    assert ranking["as_of"] == "2026-12-22" and ranking["refresh_error"] == "Yahoo down"
    assert len(world.store.saved) == 1 and not world.jobs
    world.clock.now += timedelta(minutes=10)
    world.error = None
    world.service.get_ranking("quality")
    world.run()
    assert world.service.get_ranking("quality")["refresh_error"] is None


def test_failure_without_any_ranking_is_503(world, client):
    world.error = RuntimeError("secret detail")
    client.get("/api/screener/us")
    world.run()
    answer = client.get("/api/screener/us")
    assert answer.status_code == 503 and "secret" not in answer.text
    with pytest.raises(ScreenerUnavailableError):
        world.service.get_ranking("quality")
    assert client.post("/api/screener/us/refresh").json() == {"started": True}
    assert client.post("/api/screener/us/refresh").json() == {"started": False}
    assert client.get("/api/screener/us").status_code == 202  # trying again, so no longer an error


def test_bad_questions_are_422(world, client):
    world.service.get_ranking("quality")
    world.run()
    for params in ({"recipe": "magic"}, {"limit": 51}, {"sector": "Nowhere"}):
        assert client.get("/api/screener/us", params=params).status_code == 422
    assert client.get("/api/screener/us", params={"sector": "Technology"}).status_code == 200


def test_result_that_lost_many_stocks_does_not_replace_a_good_one():
    world = World([f"S{i}" for i in range(20)])
    world.service.start_refresh()
    world.run()
    world.symbols = world.symbols[:17]
    world.service.start_refresh()
    world.run()
    assert len(world.store.saved) == 1
    assert "only 17 stocks" in world.service.get_ranking("quality")["refresh_error"]


def test_membership_survives_a_restart(world):
    world.service.start_refresh()
    world.run()
    world.clock.now += timedelta(days=1)
    restarted = world.new_service()
    restarted.start_refresh()
    world.run()
    assert restarted.get_ranking("quality")["stocks"][0]["member_since"] == "2026-12-22"


def test_only_companies_without_sec_accounts_are_asked_elsewhere():
    world = World(["A", "FOREIGN"])
    world.members["FOREIGN"] = member("FOREIGN", reporting_currency="TWD", price_to_book=66)
    world.service.start_refresh()
    world.run()
    assert world.asked_elsewhere == ["FOREIGN"]
    stock = next(s for s in world.store.saved[0]["stocks"] if s["symbol"] == "FOREIGN")
    assert stock["price_to_book"] is None and stock["fundamentals_source"] == "yahoo"
    assert stock["metrics"]["earnings_yield_5y"] is not None


def test_ranking_is_refused_when_exchange_rates_are_missing():
    world = World(["A", "FOREIGN"])
    world.members["FOREIGN"] = member("FOREIGN", reporting_currency="TWD")
    world.rates = {}
    world.service.start_refresh()
    world.run()
    assert not world.store.saved
    with pytest.raises(ScreenerUnavailableError, match="no exchange rate for 1 of 1"):
        world.service.get_ranking("quality")


def test_map_scores_equal_the_recipe_scores_and_cover_stocks_a_rule_keeps_out(world):
    world.service.start_refresh()
    world.run()
    snapshot = world.store.saved[-1]
    stock = snapshot["stocks"][0]
    factors = ("operating_profitability_5y", "gross_profitability_5y", "profit_stability", "low_liabilities", "cash_backed_profit",
               "earnings_yield_5y", "ev_ebitda", "pe", "pb")
    stock["percentiles"] = {name: 40.0 for name in factors}
    listed = {"score": 71.5, "sector_percentile": 90.0, "rank": 1, "is_member": True, "member_since": None, "factors_used_pct": 100.0}
    stock["recipes"], stock["not_ranked"] = {"value": listed}, {"quality": "too_expensive"}

    row = world.service.get_ranking("value")["stocks"][0]
    assert row["cheapness_score"] == row["score"] == 71.5
    assert row["quality_score"] == 40.0

    del stock["percentiles"]["profit_stability"], stock["percentiles"]["low_liabilities"]
    assert world.service.get_ranking("value")["stocks"][0]["quality_score"] is None


def refresh_later(world, days):
    world.clock.now += timedelta(days=days)
    world.service.start_refresh()
    world.run()
    return world.service.get_ranking("dividend")


def test_lost_dividend_growth_record_is_replaced_by_the_last_complete_one():
    world = World([f"S{i}" for i in range(10)])
    first = refresh_later(world, 0)
    assert first["ranked_count"] > 1 and first["dividend_growth_as_of"] == first["as_of"] == "2026-12-22"

    world.dividend_record = ["S9"]
    world.members["S0"] = member("S0", price=Decimal(111))
    for day in ("2026-12-23", "2026-12-24"):  # the saved record lasts more than one refresh
        kept = refresh_later(world, 1)
        assert kept["refresh_error"] is None and kept["as_of"] == day
        assert kept["dividend_growth_as_of"] == "2026-12-22"
        assert [s["symbol"] for s in kept["stocks"]] == [s["symbol"] for s in first["stocks"]]
    assert next(s for s in world.service.stocks() if s["symbol"] == "S0")["price"] == 111

    world.dividend_record = None
    assert refresh_later(world, 1)["dividend_growth_as_of"] == "2026-12-25"


def test_dividend_growth_record_that_is_too_old_is_not_used():
    world = World([f"S{i}" for i in range(10)])
    refresh_later(world, 0)
    world.dividend_record = ["S9"]
    assert "dividend_growth_years covers 1" in refresh_later(world, 91)["refresh_error"]
    assert len(world.store.saved) == 1
