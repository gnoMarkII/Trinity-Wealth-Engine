"""Stocks people talk about: what is counted, and what is shown when a source fails."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from api.auth import require_session
from api.dependencies import get_stock_buzz_service
from api.routers.screener_router import router
from application.equity.screener_ports import ScreenerDataError
from application.equity.stock_buzz_service import BuzzUnavailableError, StockBuzzService
from core.equity_screener.buzz import LIST_SIZE, ListedNow, Mentions, rank_buzz
from tools.market.adapters.stock_buzz_adapter import StockBuzzAdapter


def listed(*symbols, **names):
    return {s: ListedNow(names.get(s, f"{s} Inc."), True, Decimal(10), Decimal("1.5")) for s in symbols}


def test_funds_and_unknown_tickers_are_left_out():
    quotes = {**listed("NVDA"), "SPY": ListedNow("SPDR S&P 500", False)}
    ranked, doubtful = rank_buzz([Mentions("SPY", 268, 276), Mentions("GPS", 3, 4), Mentions("NVDA", 306, 287)], quotes, ())
    assert [s.symbol for s in ranked] == ["NVDA"] and doubtful == []


def test_share_classes_count_as_one_company():
    quotes = listed("GOOGL", "GOOG", GOOGL="Alphabet Inc.", GOOG="Alphabet Inc.")
    ranked, _ = rank_buzz([Mentions("GOOG", 28, 25), Mentions("GOOGL", 37, None)], quotes, {"GOOG"})
    assert [(s.symbol, s.mentions, s.day_before, s.is_trending) for s in ranked] == [("GOOGL", 65, 25, True)]


def test_a_ticker_that_is_a_word_counts_only_when_yahoo_shows_it_too():
    """Traders write DTE for "days to expiry"."""
    mentions = [Mentions("DTE", 50, 60), Mentions("NOW", 9, 8), Mentions("UP", 4, 1)]
    ranked, doubtful = rank_buzz(mentions, listed("DTE", "NOW", "UP"), {"NOW"})
    assert [s.symbol for s in ranked] == ["NOW"]
    assert [s.symbol for s in doubtful] == ["DTE"]


@pytest.mark.parametrize(("now", "before", "rising"), [(75, 21, True), (16, None, True), (9, 1, False), (19, 10, False), (20, 10, True)])
def test_rising_needs_enough_mentions_and_twice_the_day_before(now, before, rising):
    ranked, _ = rank_buzz([Mentions("AMZN", now, before)], listed("AMZN"), ())
    assert ranked[0].is_rising is rising


def test_fifty_are_listed():
    symbols = [f"S{i}" for i in range(60)]
    ranked, _ = rank_buzz([Mentions(s, 100 - i, 1) for i, s in enumerate(symbols)], listed(*symbols), ())
    assert [s.symbol for s in ranked] == symbols[:LIST_SIZE] and LIST_SIZE == 50


class World:
    def __init__(self):
        self.now = datetime(2026, 12, 24, 11, tzinfo=timezone.utc)
        self.reads, self.error, self.trending = 0, None, {"NVDA"}
        self.mentions = [Mentions("NVDA", 306, 287), Mentions("GPRO", 16, 1)]
        self.service = StockBuzzService(self, self, clock=lambda: self.now)

    def fetch_mentions(self):
        self.reads += 1
        if self.error:
            raise self.error
        return self.mentions

    def fetch_listed(self, symbols):
        return listed(*symbols)

    def fetch_trending(self):
        return self.trending

    def find(self, symbols):
        return {"NVDA": {"recipes": {"quality": {"is_member": True}, "value": {"is_member": False}}}}


@pytest.fixture
def world():
    return World()


def test_the_answer_is_kept_for_an_hour(world):
    first = world.service.current()
    assert first["stocks"][0]["on_lists"] == ["quality"] and first["stocks"][0]["in_screener"]
    assert not first["stocks"][1]["in_screener"] and first["stocks"][1]["is_rising"]
    world.now += timedelta(minutes=59)
    world.service.current()
    assert world.reads == 1
    world.now += timedelta(minutes=1)
    assert world.service.current()["updated_at"] == world.now.isoformat() and world.reads == 2


@pytest.mark.parametrize("empty", [False, True])
def test_an_earlier_answer_stands_in_and_the_source_gets_a_rest(world, empty):
    first = world.service.current()
    world.error, world.mentions = (None, []) if empty else (ScreenerDataError("down"), world.mentions)
    world.now += timedelta(hours=1)
    assert world.service.current() == {**first, "is_old": True}
    world.service.current()
    assert world.reads == 2
    world.error, world.mentions = None, [Mentions("MU", 119, 94)]
    world.now += timedelta(minutes=5)
    assert world.service.current()["is_old"] is False and world.reads == 3


def test_yahoos_list_may_be_missing(world):
    world.trending = None
    answer = world.service.current()
    assert answer["trending_known"] is False and not any(s["is_trending"] for s in answer["stocks"])


def test_http_contract(world):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_session] = lambda: None
    app.dependency_overrides[get_stock_buzz_service] = lambda: world.service
    client = TestClient(app)
    world.error = ScreenerDataError("down")
    assert client.get("/api/screener/us/buzz").status_code == 503
    with pytest.raises(BuzzUnavailableError):
        world.service.current()
    world.error = None
    world.now += timedelta(minutes=5)
    body = client.get("/api/screener/us/buzz").json()
    assert [(s["rank"], s["symbol"], s["mentions"], s["change_pct"]) for s in body["stocks"]] == [(1, "NVDA", 306, 1.5), (2, "GPRO", 16, 1.5)]


def test_adapter_reads_both_sources():
    pages = {
        "1": [{"ticker": "BRK.B", "mentions": 7, "mentions_24h_ago": None}],
        "2": [{"ticker": "SPY", "mentions": "5", "mentions_24h_ago": "6"}],
    }

    def yahoo(url, params):
        if "trending" in url:
            return {"finance": {"result": [{"quotes": [{"symbol": "GPRO"}]}]}}
        assert params == {"symbols": "BRK-B,SPY"}
        return {"quoteResponse": {"result": [
            {"symbol": "BRK-B", "longName": "Berkshire Hathaway Inc.", "quoteType": "EQUITY", "regularMarketPrice": 500.5},
            {"symbol": "SPY", "shortName": "SPDR", "quoteType": "ETF"},
        ]}}

    adapter = StockBuzzAdapter(lambda url: {"results": pages[url[-1]]}, yahoo)
    assert adapter.fetch_mentions() == [Mentions("BRK-B", 7, None), Mentions("SPY", 5, 6)]
    assert adapter.fetch_listed(["BRK-B", "SPY"]) == {
        "BRK-B": ListedNow("Berkshire Hathaway Inc.", True, Decimal("500.5")), "SPY": ListedNow("SPDR", False),
    }
    assert adapter.fetch_trending() == {"GPRO"}


def test_adapter_turns_a_changed_answer_into_a_known_error():
    broken = StockBuzzAdapter(lambda url: {"data": []}, lambda url, params: {"finance": None})
    with pytest.raises(ScreenerDataError):
        broken.fetch_mentions()
    with pytest.raises(ScreenerDataError):
        broken.fetch_listed(["A"])
    assert broken.fetch_trending() is None
