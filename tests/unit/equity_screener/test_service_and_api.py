"""Background building, failure handling and the HTTP contract of the screener."""
from dataclasses import replace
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
from core.equity_screener.models import AnnualHistory, DividendHistory
from tests.unit.equity_screener.test_ranking import RISING, history, market, member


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
        self.paid = {}  # symbol -> day its payments were read, None when unknown; today for the rest
        self.sec = {}  # symbol -> history that SEC gives instead of a complete one
        self.elsewhere = {}
        self.service = self.new_service()

    def pay_no_dividends(self):
        """Accounts of companies that pay are read from both sources."""
        self.members = {s: member(s, dividend_yield_pct=None) for s in self.symbols}

    def new_service(self):
        return EquityScreenerService(self, SecAccounts(self), OtherAccounts(self), Dividends(self), Rates(self), self.store, clock=self.clock, start=self.jobs.append)

    def fetch_market_data(self):
        if self.error:
            raise self.error
        members = [self.members.get(s) or member(s) for s in self.symbols]
        return market(members)

    def run(self):
        while self.jobs:
            self.jobs.pop(0)()


class SecAccounts:
    def __init__(self, world):
        self.world = world

    def fetch_histories(self, symbols, as_of: date):
        found = {s: history((200 - i,) * 5) for i, s in enumerate(symbols) if not s.startswith("F")}
        return {**found, **self.world.sec}


class OtherAccounts(SecAccounts):
    def fetch_histories(self, symbols, as_of: date):
        self.world.asked_elsewhere = list(symbols)
        return {s: self.world.elsewhere.get(s) or history(source="yahoo") for s in symbols}


class Dividends:
    def __init__(self, world):
        self.world = world

    def fetch_payments(self, symbols, as_of: date):
        days = {s: self.world.paid.get(s, as_of) for s in symbols}
        return {s: DividendHistory(RISING.payments, day) for s, day in days.items() if day is not None}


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
    world.pay_no_dividends()
    world.members["FOREIGN"] = member("FOREIGN", reporting_currency="TWD")
    world.service.start_refresh()
    world.run()
    assert world.asked_elsewhere == ["FOREIGN"]
    stock = next(s for s in world.store.saved[0]["stocks"] if s["symbol"] == "FOREIGN")
    assert stock["fundamentals_source"] == "yahoo"
    assert stock["metrics"]["earnings_yield_5y"] is not None
    assert stock["metrics"]["latest_year_pb"] == pytest.approx(stock["market_cap"] / (600 * 0.03))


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


def test_sector_rank_is_known_for_companies_but_not_for_banks(world):
    assert world.service.sector_rank("A") is None  # nothing built yet
    world.service.start_refresh()
    world.run()
    first, second = world.store.saved[-1]["stocks"][:2]
    first["percentiles"]["operating_profitability_5y"] = second["percentiles"]["operating_profitability_5y"] = 91.5
    second["is_financial"] = True
    assert world.service.sector_rank(first["symbol"]) == 91.5
    assert world.service.sector_rank(second["symbol"]) is None and world.service.sector_rank("OTHER") is None


def refresh_later(world, days):
    world.clock.now += timedelta(days=days)
    world.service.start_refresh()
    world.run()
    return world.service.get_ranking("dividend")


def test_saved_payments_stand_in_and_their_day_is_shown():
    world = World([f"S{i}" for i in range(10)])
    world.paid = {"S1": date(2026, 12, 20), "S2": date(2026, 12, 18)}
    shown = refresh_later(world, 0)
    assert shown["ranked_count"] > 1
    assert shown["dividend_growth_as_of"] == "2026-12-18" and shown["as_of"] == "2026-12-22"
    world.paid = {}
    assert refresh_later(world, 1)["dividend_growth_as_of"] == "2026-12-23"


def test_lost_payments_pause_only_the_dividend_list():
    world = World([f"S{i}" for i in range(10)])
    world.members["S0"] = member("S0", dividend_yield_pct=Decimal(5))
    refresh_later(world, 0)
    members = world.store.saved[-1]["membership"]["dividend"]["members"]
    assert members == {"S0": "2026-12-22"}
    world.paid = {f"S{i}": None for i in range(3)}
    world.members["S0"] = member("S0", price=Decimal(111), dividend_yield_pct=Decimal(5))
    paused = refresh_later(world, 1)
    assert paused["refresh_error"] is None and paused["as_of"] == "2026-12-23"
    assert paused["ranked_count"] == 0 and paused["dividend_growth_as_of"] is None
    assert world.service.get_ranking("growth")["ranked_count"] == 10
    assert world.store.saved[-1]["membership"]["dividend"]["members"] == members
    assert next(s for s in world.service.stocks() if s["symbol"] == "S0")["price"] == 111
    world.paid = {}
    assert refresh_later(world, 1)["ranked_count"] > 0
    assert world.store.saved[-1]["membership"]["dividend"]["members"] == members


def test_accounts_with_gaps_are_read_elsewhere_and_never_mixed():
    whole = history()
    no_sales = AnnualHistory(tuple(replace(r, revenue=None) for r in whole.rows), "sec")
    world = World(["GOOD", "LOSTYEAR", "NOSALES", "BIOTECH", "YOUNG"])
    world.pay_no_dividends()
    world.sec = {
        "LOSTYEAR": AnnualHistory(tuple(r for r in whole.rows if r.fiscal_end.year != 2023), "sec"),  # as Lam Research
        "NOSALES": no_sales,
        "BIOTECH": no_sales,
        "YOUNG": AnnualHistory(whole.rows[-2:], "sec"),
    }
    world.elsewhere = {
        "BIOTECH": AnnualHistory(no_sales.rows, "yahoo"),
        "YOUNG": AnnualHistory(whole.rows[-3:], "yahoo"),
    }
    world.service.start_refresh()
    world.run()
    assert world.asked_elsewhere == ["BIOTECH", "LOSTYEAR", "NOSALES", "YOUNG"]
    found = {s["symbol"]: s for s in world.store.saved[0]["stocks"]}
    assert {s: x["fundamentals_source"] for s, x in found.items()} == {
        "GOOD": "sec", "LOSTYEAR": "yahoo", "NOSALES": "yahoo", "BIOTECH": "sec", "YOUNG": None,
    }
    assert found["BIOTECH"]["not_ranked"]["growth"] == "revenue_unknown"
    assert found["YOUNG"]["not_ranked"]["growth"] == "history_too_short"


def test_accounts_of_the_company_before_a_merger_are_not_used():
    """Supernus, December 2026: SEC had three years of the merged company, Yahoo four of the old one."""
    whole = history()
    world = World(["GOOD", "MERGED", "RESTATED"])
    short = whole.rows[-3:]
    bigger = tuple(replace(r, assets=r.assets * Decimal("1.2")) for r in whole.rows)
    old_year_differs = (replace(short[0], assets=short[0].assets * 2), *short[1:])
    world.sec = {"MERGED": AnnualHistory(short, "sec"), "RESTATED": AnnualHistory(old_year_differs, "sec")}
    world.elsewhere = {"MERGED": AnnualHistory(bigger, "yahoo")}
    world.service.start_refresh()
    world.run()
    found = {s["symbol"]: s for s in world.store.saved[0]["stocks"]}
    assert found["MERGED"]["fundamentals_source"] is None
    assert found["MERGED"]["not_ranked"]["quality"] == "history_too_short"
    assert found["RESTATED"]["fundamentals_source"] == "yahoo"


def test_a_new_sec_id_is_checked_against_its_latest_total_assets():
    """Pinnacle Financial after Synovus: SEC had only quarters under the new id, Yahoo the smaller old bank."""
    world = World(["SAME", "MERGED", "LISTED", "REFUSED"])
    assets = history().rows[-1].assets

    def quarters(ratio, is_new_filer=True):
        return AnnualHistory((), "sec", "USD", latest_assets=assets * Decimal(ratio), is_new_filer=is_new_filer)

    world.sec = {"SAME": quarters("1.1"), "MERGED": quarters("2.3"), "LISTED": quarters("5"), "REFUSED": quarters("2.3", False)}
    world.members["LISTED"] = member("LISTED", first_trade=date(2026, 5, 14))
    world.service.start_refresh()
    world.run()
    found = {s["symbol"]: s for s in world.store.saved[0]["stocks"]}
    assert {s: x["fundamentals_source"] for s, x in found.items()} == {
        "SAME": "yahoo", "MERGED": None, "LISTED": "yahoo", "REFUSED": "yahoo",
    }
    assert [s for s, x in found.items() if "size_changed" in x["flags"]] == ["LISTED", "REFUSED"]


def test_gross_profit_from_a_cost_line_needs_a_second_source():
    """UnitedHealth names a small part of its costs as cost of sales; most companies name all of them."""
    whole = history()
    derived = replace(whole, gross_is_derived=True)
    partial = replace(derived, rows=tuple(replace(r, gross_profit=r.gross_profit * 2) for r in whole.rows))
    world = World(["STATED", "AGREES", "PARTIAL", "NOANSWER"])
    world.pay_no_dividends()
    world.sec = {"STATED": whole, "AGREES": derived, "PARTIAL": partial, "NOANSWER": derived}
    world.elsewhere = {"NOANSWER": AnnualHistory(tuple(replace(r, gross_profit=None) for r in whole.rows), "yahoo")}
    world.service.start_refresh()
    world.run()
    assert world.asked_elsewhere == ["AGREES", "NOANSWER", "PARTIAL"]
    found = {s["symbol"]: s for s in world.store.saved[0]["stocks"]}
    assert {x["fundamentals_source"] for x in found.values()} == {"sec"}
    assert [s for s, x in found.items() if "gross_profitability_5y" in x["metrics"]] == ["AGREES", "STATED"]


def test_dividend_cover_uses_the_second_source_when_sec_lacks_or_understates_a_line():
    """Johnson & Johnson has no dividend line at SEC; Comcast's investment line there leaves out software."""
    whole = history()
    cash = [r.operating_cash_flow for r in whole.rows][0]

    def with_lines(source="sec", **changes):
        return AnnualHistory(tuple(replace(r, **changes) for r in whole.rows), source)

    world = World(["AGREES", "NOLINE", "PARTIAL", "NEITHER", "LOWYIELD"])
    world.members = {s: member(s, dividend_yield_pct=Decimal(3)) for s in world.symbols[:4]}
    world.members["LOWYIELD"] = member("LOWYIELD", dividend_yield_pct=Decimal(1))
    no_line = with_lines(dividends_paid=None)
    world.sec = {"AGREES": whole, "NOLINE": no_line, "PARTIAL": whole, "NEITHER": no_line, "LOWYIELD": no_line}
    world.elsewhere = {"PARTIAL": with_lines("yahoo", capex=Decimal(60)), "NEITHER": with_lines("yahoo", dividends_paid=None)}
    world.service.start_refresh()
    world.run()
    assert world.asked_elsewhere == ["AGREES", "NEITHER", "NOLINE", "PARTIAL"]
    found = {s["symbol"]: s for s in world.store.saved[0]["stocks"]}
    assert {x["fundamentals_source"] for x in found.values()} == {"sec"}
    full, partial = float((cash - 20) / 40), float((cash - 60) / 40)
    assert {s: x["metrics"].get("dividend_cover_5y") for s, x in found.items()} == {
        "AGREES": full, "NOLINE": full, "PARTIAL": partial, "NEITHER": None, "LOWYIELD": None,
    }
    assert [s for s, x in found.items() if "cover_from_yahoo" in x["flags"]] == ["NOLINE", "PARTIAL"]


def test_companies_without_operating_profit_at_sec_get_it_from_the_second_source():
    """Johnson & Johnson's interest line at SEC stops in 2023, so its profit cannot be worked out there."""
    whole, bare = history(), history(operating_income=None)
    other = replace(whole, source="yahoo")
    merged = replace(other, rows=tuple(replace(r, assets=r.assets * 2) for r in whole.rows))
    world = World(["JNJ", "ADJUSTED", "MERGED", "HASIT", "BANK"])
    world.pay_no_dividends()
    world.members["BANK"] = member("BANK", "Financial Services", dividend_yield_pct=None)
    world.sec = {"JNJ": bare, "ADJUSTED": bare, "MERGED": bare, "HASIT": whole, "BANK": bare}
    world.elsewhere = {"JNJ": other, "ADJUSTED": replace(other, operating_is_adjusted=True), "MERGED": merged}
    world.service.start_refresh()
    world.run()
    assert world.asked_elsewhere == ["ADJUSTED", "JNJ", "MERGED"]
    found = {s["symbol"]: s for s in world.store.saved[0]["stocks"]}
    assert [s for s, x in found.items() if "profit_from_yahoo" in x["flags"]] == ["JNJ"]
    assert [s for s in ("ADJUSTED", "JNJ", "MERGED") if "operating_profitability_5y" in found[s]["metrics"]] == ["JNJ"]
