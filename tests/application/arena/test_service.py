"""The league over a real (temporary) database, with made-up stocks and prices and a clock the test turns."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
import sqlite3

import pytest

from api.db.adapters import SqliteArenaStoreAdapter
from application.arena.ports import (
    ArenaError,
    PricesUnavailableError,
    SeasonConflictError,
    StockList,
    StockListUnavailableError,
)
from application.arena.service import ArenaService
from application.arena.stock_list import ScreenerStockList
from core.arena.models import CONTESTANTS, Bar, Rules, Stock
from core.market_calendar import BANGKOK_TZ, is_us_trading_day

RULES = Rules(random_books=20, pool_per_recipe=20)
STOCKS = [
    Stock(f"T{i:02}", f"Test {i}", f"Sector {i % 8}", {"quality": i + 1, "value": 60 - i},
          ("quality",) if i < 30 else ("value",))
    for i in range(60)
]
START = date(2027, 1, 4)  # the first session of January 2027


def thai(day, hour=12, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=BANGKOK_TZ)


class Prices:
    """Every stock opens at 100 and gains one a day, unless the test says otherwise."""

    def __init__(self, clock):
        self.clock = clock
        self.changes = {}  # (symbol, day) -> Bar, or None for no price
        self.asked = []
        self.down = False

    def fetch(self, symbols, since):
        if self.down:
            raise PricesUnavailableError("down")
        self.asked.append((tuple(symbols), since))
        today = self.clock().astimezone(timezone.utc).date()
        found = {}
        for symbol in symbols:
            day = since
            while day <= today:
                if is_us_trading_day(day):
                    n = (day - START).days
                    usual = Bar(D(100 + n), D(101 + n))
                    if (bar := self.changes.get((symbol, day), usual)) is not None:
                        found.setdefault(symbol, {})[day] = bar
                day += timedelta(days=1)
        return found


class Stocks:
    def __init__(self, clock):
        self.clock = clock
        self.built = thai(date(2027, 1, 2))
        self.fails = False
        self.refreshes = 0

    def latest(self):
        return StockList(self.built.date(), self.built, "us-test", STOCKS)

    def refresh(self):
        self.refreshes += 1
        if self.fails:
            raise StockListUnavailableError("no list")
        self.built = self.clock()
        return self.latest()


class League:
    def __init__(self, path):
        self.now = thai(date(2027, 1, 3))
        self.path = path
        self.store = SqliteArenaStoreAdapter(path)
        self.prices = Prices(lambda: self.now)
        self.stocks = Stocks(lambda: self.now)
        self.seeds = iter(range(1, 1000))
        self.service = self.make()

    def make(self, **more):
        settings = {"enabled": True, "rules": RULES, "clock": lambda: self.now, "new_seed": lambda: next(self.seeds), **more}
        return ArenaService(self.store, self.prices, self.stocks, **settings)

    def at(self, day, hour=12, minute=0):
        self.now = thai(day, hour, minute)
        return self.service.run()

    def dump(self):
        with sqlite3.connect(self.path) as conn:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'arena_%'")]
            return {t: conn.execute(f"SELECT * FROM {t}").fetchall() for t in tables if t != "arena_seasons"}


@pytest.fixture
def league(tmp_path):
    return League(str(tmp_path / "arena.sqlite"))


@pytest.fixture
def running(league):
    league.service.start_season(practice=False)
    assert league.at(START)["opened_round"] == 1
    return league


def test_nothing_happens_while_switched_off(league):
    off = league.make(enabled=False)
    assert off.run() == {"status": "disabled"}
    with pytest.raises(SeasonConflictError):
        off.start_season(practice=True)
    assert league.store.latest_season() is None


def test_round_opens_once_and_fills_that_evening(running):
    assert running.stocks.refreshes == 1
    opened = running.store.rounds(1)[0]
    assert (opened.month, opened.fill_on) == ("2027-01", START)
    before = running.dump()
    assert running.at(START, 13)["opened_round"] is None
    assert running.dump() == before
    assert len(running.store.decisions(1)) == len(CONTESTANTS)


def test_books_a_day_once_and_a_second_run_changes_nothing(running):
    assert running.at(date(2027, 1, 5), 8)["booked"] == ["2027-01-04"]
    before = running.dump()
    assert running.at(date(2027, 1, 5), 9) == {"status": "ok", "booked": [], "opened_round": None}
    assert running.dump() == before
    spy = running.store.values(1)["spy"][0]
    # 100000 / 1.001 buys 999.000999 at 100; at the close each is worth 101
    assert D("100898") < spy.value < D("100901")


def test_a_day_is_not_booked_before_it_has_ended(running):
    # 04:30 in Bangkok is 16:30 in New York: closed, but the closing prices may still change
    assert running.at(date(2027, 1, 5), 4, 30)["booked"] == []
    assert running.at(date(2027, 1, 5), 5, 0)["booked"] == ["2027-01-04"]


def test_catching_up_gives_the_same_books_as_running_every_day(running, tmp_path):
    late = League(str(tmp_path / "late.sqlite"))
    late.service.start_season(practice=False)
    late.at(START)
    for day in (5, 6, 7, 8, 9):
        running.at(date(2027, 1, day), 8)
    assert late.at(date(2027, 1, 9), 8)["booked"] == [f"2027-01-0{n}" for n in (4, 5, 6, 7, 8)]
    ours, theirs = running.dump(), late.dump()
    assert sorted(ours["arena_daily_values"]) == sorted(theirs["arena_daily_values"])
    assert ours["arena_random_values"] == theirs["arena_random_values"]


def test_missing_price_is_waited_for_then_booked_without_it_for_good(running):
    held = running.store.decisions(1)[0].picks[0].symbol
    running.prices.changes[held, START] = None
    assert running.at(date(2027, 1, 5), 8)["booked"] == []
    assert running.at(date(2027, 1, 5), 17)["booked"] == ["2027-01-04"]
    del running.prices.changes[held, START]  # the price turns up after the day was closed
    running.at(date(2027, 1, 6), 8)
    assert held not in running.store.sessions(1)[0].bars
    bought = [t.day for t in running.store.trades(1)["formula-quality"] if t.symbol == held]
    assert bought == [date(2027, 1, 5)]


def test_nothing_is_booked_when_the_source_fails(running):
    for stock in STOCKS:
        running.prices.changes[stock.symbol, START] = None
    result = running.at(date(2027, 1, 5), 20)
    assert (result["status"], result["booked"]) == ("problem", [])
    assert "ขาด" in running.store.latest_season().last_error
    running.prices.down = True
    assert running.at(date(2027, 1, 5), 21)["error"] == "down"
    running.prices.down, running.prices.changes = False, {}
    assert running.at(date(2027, 1, 5), 22)["booked"] == ["2027-01-04"]
    assert running.store.latest_season().last_error is None


def test_a_day_the_exchange_was_closed_without_notice_is_skipped(running):
    for symbol in ("SPY", *(s.symbol for s in STOCKS)):
        running.prices.changes[symbol, date(2027, 1, 5)] = None
    assert running.at(date(2027, 1, 6), 8)["booked"] == ["2027-01-04"]
    assert running.at(date(2027, 1, 7), 8)["booked"] == ["2027-01-06"]


def test_a_day_with_only_the_index_missing_is_not_taken_for_a_closed_one(running):
    running.prices.changes["SPY", START] = None
    result = running.at(date(2027, 1, 7), 8)
    assert (result["status"], result["booked"]) == ("problem", [])
    del running.prices.changes["SPY", START]
    assert running.at(date(2027, 1, 7), 9)["booked"] == ["2027-01-04", "2027-01-05", "2027-01-06"]


@pytest.mark.parametrize("bar, kind", [
    (Bar(D(51), D(52), split=D(2)), "split"), (Bar(D(101), D(102), dividend=D(1)), "dividend"),
])
def test_action_on_a_day_without_a_price_is_found_later(running, bar, kind):
    held, day = running.store.decisions(1)[0].picks[0].symbol, date(2027, 1, 5)
    running.at(day, 8)
    before = running.service.contestant("formula-quality")
    running.prices.changes[held, day] = None
    assert running.at(date(2027, 1, 6), 19)["booked"] == ["2027-01-05"]
    running.prices.changes[held, day] = bar
    running.at(date(2027, 1, 7), 19)
    assert [(c.symbol, c.ex_day, c.kind) for c in running.store.corrections(1)] == [(held, day, kind)]
    after = running.service.contestant("formula-quality")
    shares = {h["symbol"]: h["shares"] for h in before["holdings"]}[held]
    now = {h["symbol"]: h["shares"] for h in after["holdings"]}[held]
    assert (now, after["dividends"]) == ((shares * 2, 0) if kind == "split" else (shares, shares))


def test_season_ends_even_when_its_last_day_was_a_holiday_nobody_announced(tmp_path):
    league = League(str(tmp_path / "short.sqlite"))
    league.service = league.make(rules=Rules(random_books=5, pool_per_recipe=20, rounds=1))
    league.service.start_season(practice=False)
    league.at(START)
    league.at(date(2027, 1, 29), 8)
    for symbol in ("SPY", *(s.symbol for s in STOCKS)):
        league.prices.changes[symbol, date(2027, 1, 29)] = None
    league.at(date(2027, 2, 2), 8)
    assert league.store.latest_season().status == "finished"
    assert league.store.sessions(1)[-1].day == date(2027, 1, 28)


def test_dividend_published_late_is_booked_on_the_next_day(running):
    running.at(date(2027, 1, 7), 8)
    held = running.store.decisions(1)[0].picks[0].symbol
    day = date(2027, 1, 5)
    running.prices.changes[held, day] = Bar(D(101), D(102), dividend=D(1))
    before = running.dump()["arena_daily_values"]
    running.at(date(2027, 1, 8), 8)
    found = running.store.corrections(1)
    assert [(c.symbol, c.ex_day, c.booked_on) for c in found] == [(held, day, date(2027, 1, 7))]
    assert running.dump()["arena_daily_values"][: len(before)] == before
    assert running.service.contestant("formula-quality")["dividends"] > 80  # about 83 shares x 1
    running.at(date(2027, 1, 9), 8)
    assert running.store.corrections(1) == found


def test_missed_window_moves_the_round_to_the_next_trading_day(league):
    league.service.start_season(practice=False)
    assert league.at(START, 20, 30)["opened_round"] is None
    assert league.at(date(2027, 1, 5), 7)["opened_round"] == 1
    assert league.store.rounds(1)[0].fill_on == date(2027, 1, 5)


def test_old_list_is_used_only_in_the_evening_and_only_when_recent(league):
    league.service.start_season(practice=False)
    league.stocks.fails = True
    assert league.at(START, 17, 59)["status"] == "problem"
    assert league.store.rounds(1) == []
    league.stocks.built = thai(date(2026, 12, 28))  # four sessions before
    assert league.at(START, 18)["opened_round"] is None
    league.stocks.built = thai(date(2026, 12, 30))  # two sessions before
    assert league.at(START, 18, 30)["opened_round"] == 1
    assert league.store.rounds(1)[0].list_as_of == date(2026, 12, 30)


def test_season_runs_six_rounds_and_ends(league):
    league.service.start_season(practice=False)
    day = START
    while league.store.latest_season().status == "active" and day < date(2027, 8, 1):
        league.at(day, 8)
        # The computer is off for the rest of each month
        day = day + timedelta(days=1) if day.day < 6 else (day + timedelta(days=31)).replace(day=1)
    rounds = league.store.rounds(1)
    assert [r.month for r in rounds] == [f"2027-0{n}" for n in range(1, 7)]
    assert league.store.sessions(1)[-1].day == date(2027, 6, 30)
    shown = league.service.overview()
    assert (shown["season"]["status"], shown["season"]["rounds_finished"], shown["season"]["too_early"]) == ("finished", 6, False)
    assert len(shown["chart"]["days"]) == len(shown["chart"]["lines"]["spy"]) == len(shown["chart"]["random"]["low"])
    # The same prices for everyone: the index leads by what the others pay in costs
    assert all(r["excess_pct"] <= 0 for r in shown["standings"] if r["id"] != "spy")
    assert league.service.start_season(practice=True).id == 2


def test_every_book_starts_the_round_on_the_same_day(running):
    running.at(date(2027, 1, 5), 8)
    assert {t.day for trades in running.store.trades(1).values() for t in trades} == {START}


def test_overview_before_the_first_day_shows_the_orders(running):
    shown = running.service.overview()
    assert (shown["standings"], shown["chart"], len(shown["rounds"])) == ([], None, 1)
    monkey = running.service.contestant("monkey")
    assert monkey["holdings"] == [] and len(monkey["ordered"]) == 12
    assert all(p["reason"] for p in monkey["ordered"])


def test_contestant_shows_what_it_holds(running):
    running.at(date(2027, 1, 5), 8)
    shown = running.service.contestant("formula-value")
    assert len(shown["holdings"]) == 12 and shown["ordered"] == []
    assert shown["value"] == shown["cash"] + sum(h["value"] for h in shown["holdings"])
    row = next(r for r in running.service.overview()["standings"] if r["id"] == "formula-value")
    assert row["value"] == shown["value"] and row["place"] in (1, 2, 3)
    with pytest.raises(LookupError):
        running.service.contestant("nobody")


def test_stock_without_prices_waits_for_the_user(running):
    held = running.store.decisions(1)[0].picks[0].symbol
    running.at(date(2027, 1, 5), 8)
    for n in range(5, 31):
        running.prices.changes[held, date(2027, 1, n)] = None
    with pytest.raises(SeasonConflictError):
        running.service.settle(held, D(90), "made-up notice")
    for n in range(6, 13):
        running.at(date(2027, 1, n), 19)
    (stuck,) = running.service.overview()["halted"]
    assert (stuck["symbol"], stuck["last_price"], stuck["settling"]) == (held, D(101), False)
    # A stock known to be stuck no longer delays the others
    assert running.at(date(2027, 1, 13), 8)["booked"] == ["2027-01-12"]
    settled = running.service.settle(held, D(90), "made-up notice")
    assert settled.effective_on == date(2027, 1, 13)
    assert running.service.overview()["halted"][0]["settling"]
    with pytest.raises(SeasonConflictError):
        running.service.settle(held, D(95), "made-up notice")
    running.at(date(2027, 1, 14), 8)
    assert running.service.overview()["halted"] == []
    assert [t.reason for t in running.store.trades(1)["formula-quality"] if t.symbol == held] == ["rebalance", "settlement"]


def test_changed_history_stops_the_booking(running):
    running.at(date(2027, 1, 5), 8)
    with sqlite3.connect(running.path) as conn:
        conn.execute("DROP TRIGGER arena_prices_no_update")
        conn.execute("UPDATE arena_prices SET close = '500' WHERE symbol = 'SPY'")
    result = running.at(date(2027, 1, 6), 8)
    assert result["booked"] == [] and "ไม่ตรง" in result["error"]


@pytest.mark.parametrize("table", ["arena_decisions", "arena_trades", "arena_prices", "arena_daily_values"])
def test_history_cannot_be_rewritten(running, table):
    running.at(date(2027, 1, 5), 8)
    with sqlite3.connect(running.path) as conn:
        for change in (f"DELETE FROM {table}", f"UPDATE {table} SET season_id = 9"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute(change)


def test_two_runs_at_once_book_a_day_only_once(running):
    first = running.store.book

    def beaten(season_id, after, booking):
        assert first(season_id, after, booking)  # the other run saves while this one is still working
        return first(season_id, after, booking)

    running.store.book = beaten
    assert running.at(date(2027, 1, 5), 8)["booked"] == []
    assert len(running.store.sessions(1)) == 1


def test_only_one_season_at_a_time_and_stopping_is_final(running):
    with pytest.raises(SeasonConflictError):
        running.service.start_season(practice=True)
    running.service.stop_season()
    assert running.at(date(2027, 1, 5), 8) == {"status": "no_season"}
    with pytest.raises(SeasonConflictError):
        running.service.stop_season()


def test_practice_starts_on_the_next_trading_day(league):
    league.now = thai(date(2027, 1, 13), 21)
    league.service.start_season(practice=True)
    assert league.service.overview()["season"]["next_round_on"] == date(2027, 1, 14)
    assert league.at(date(2027, 1, 14), 8)["opened_round"] == 1
    assert league.service.overview()["season"]["next_round_on"] == date(2027, 2, 1)


def test_next_start_dates(league):
    league.now = thai(date(2027, 1, 4), 21)
    assert league.service.overview()["next_start"] == {"practice": date(2027, 1, 5), "season": date(2027, 2, 1)}


class Screener:
    def __init__(self, result):
        self.built, self.result, self.left = "2027-01-01T00:00:00+00:00", result, 0

    @property
    def refreshing(self):
        self.left -= 1
        if self.left == 0 and self.result:
            self.built = self.result
        return self.left > 0

    def start_refresh(self):
        self.left = 3
        return True

    def current(self):
        recipes = {"quality": {"rank": 1, "is_member": True}, "value": {"rank": 9, "is_member": False}}
        stock = {"symbol": "T01", "name": "Test", "sector": "Energy", "recipes": recipes}
        return {"as_of": self.built[:10], "built_at": self.built, "recipe_version": "x", "stocks": [stock]}


def test_stock_list_waits_for_a_newer_result():
    slept = []
    found = ScreenerStockList(Screener("2027-01-04T01:00:00+00:00"), slept.append).refresh()
    assert found.as_of == date(2027, 1, 4) and slept
    assert found.stocks == [Stock("T01", "Test", "Energy", {"quality": 1, "value": 9}, ("quality",))]
    with pytest.raises(ArenaError):
        ScreenerStockList(Screener(None), slept.append).refresh()
