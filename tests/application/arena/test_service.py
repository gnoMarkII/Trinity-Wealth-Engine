"""The league over a real (temporary) database, with made-up stocks and prices and a clock the test turns."""
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D
import sqlite3

import pytest

from application.arena.ports import ArenaError, SeasonConflictError, StockListUnavailableError
from application.arena.stock_list import ScreenerStockList
from core.arena.models import CONTESTANTS, Bar, Rules, Stock
from core.arena.our_formula import Facts
from tests.application.arena.league import START, STOCKS, League, thai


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
    assert running.at(date(2027, 1, 5), 9) == {"status": "ok", "booked": [], "opened_round": None, "events": []}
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
    bought = [t.day for t in running.store.trades(1)["formula-ours"] if t.symbol == held]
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
    before = running.service.contestant("formula-ours")
    running.prices.changes[held, day] = None
    assert running.at(date(2027, 1, 6), 19)["booked"] == ["2027-01-05"]
    running.prices.changes[held, day] = bar
    running.at(date(2027, 1, 7), 19)
    assert [(c.symbol, c.ex_day, c.kind) for c in running.store.corrections(1)] == [(held, day, kind)]
    after = running.service.contestant("formula-ours")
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
    assert running.service.contestant("formula-ours")["dividends"] > 80  # about 83 shares x 1
    running.at(date(2027, 1, 9), 8)
    assert running.store.corrections(1) == found


def test_a_missed_open_moves_the_round_to_the_next_trading_day(league):
    league.service.start_season(practice=False)
    assert league.at(START, 20, 30)["opened_round"] == 1
    assert league.store.rounds(1)[0].fill_on == date(2027, 1, 5)


def test_old_list_is_used_only_in_the_evening_and_only_when_recent(league):
    league.service.start_season(practice=False)
    league.stocks.fails = True
    assert league.at(START, 17, 59)["status"] == "preparing"  # the user may let it go on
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
    shown = running.service.contestant("formula-ours")
    assert len(shown["holdings"]) == 12 and shown["ordered"] == []
    assert shown["value"] == shown["cash"] + sum(h["value"] for h in shown["holdings"])
    row = next(r for r in running.service.overview()["standings"] if r["id"] == "formula-ours")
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
    assert [t.reason for t in running.store.trades(1)["formula-ours"] if t.symbol == held] == ["rebalance", "settlement"]


def test_changed_history_stops_the_booking(running):
    running.at(date(2027, 1, 5), 8)
    with sqlite3.connect(running.path) as conn:
        conn.execute("DROP TRIGGER arena_prices_no_update")
        conn.execute("UPDATE arena_prices SET close = '500' WHERE symbol = 'SPY'")
    result = running.at(date(2027, 1, 6), 8)
    assert result["booked"] == [] and "ไม่ตรง" in result["error"]


@pytest.mark.parametrize("table", ["arena_decisions", "arena_trades", "arena_prices", "arena_daily_values", "arena_predictions"])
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
    assert league.service.overview()["next_start"] == {
        "practice": date(2027, 1, 5), "season": date(2027, 1, 5), "press_before": thai(date(2027, 1, 5), 19),
    }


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


def test_profitability_is_compared_with_the_middle_of_the_sector():
    source = Screener(None)
    [stock] = source.current()["stocks"]
    of = lambda sector, *shares: [
        {**stock, "symbol": f"{sector}{i}", "sector": sector, "metrics": {} if s is None else {"operating_profitability_5y": s}} for i, s in enumerate(shares)
    ]
    source.current = lambda: {**Screener(None).current(), "stocks": [*of("A", 0.1, 0.2, 0.3, 0.4, 0.9, None), *of("B", 0.1, 0.5)]}
    rows = ScreenerStockList(source).latest().rows
    told = {s: row["values"]["profitability_5y_vs_sector_pts"] for s, row in rows.items()}
    assert (told["A4"], told["A0"], told["A5"], told["B1"]) == (60, -20, None, None)


def test_facts_for_the_house_formula_come_from_the_screener():
    source = Screener(None)
    raw = source.current()
    raw["stocks"][0].update(
        recipes={"quality": {"rank": 1, "sector_percentile": 88.5}}, not_ranked={"value": "low_quality"}, dividend_yield_pct=1.25,
        latest_net_income=-5.0, metrics={}, flags=["weak_price"],
    )
    source.current = lambda: raw
    found = lambda: ScreenerStockList(source).latest().facts["T01"]
    # Left out by a rule counts as the lowest; the history of dividends is not known
    assert found() == Facts(D("88.5"), D(0), D("1.25"), None, D(-5), ())
    raw["stocks"][0].update(not_ranked={"value": "history_too_short"}, flags=["weak_price", "peak_earnings"])
    assert (found().value, found().odd_profit) == (None, ("กำไรล่าสุดสูงกว่าปกติของบริษัท",))


def test_house_formula_trades_only_what_no_longer_qualifies(running):
    running.at(date(2027, 1, 5), 8)
    first = running.store.trades(1)["formula-ours"]
    assert [t.symbol for t in first] == [f"T{i:02}" for i in range(12)]
    # Prices part, so that equal weights would mean trading everything
    for n in range(25, 32):
        running.prices.changes["T00", date(2027, 1, n)] = Bar(D(200), D(200))
    running.prices.changes["T00", date(2027, 2, 1)] = Bar(D(200), D(200))
    running.stocks.facts["T05"] = replace(running.stocks.facts["T05"], quality=D(59))
    running.stocks.without = {"T07"}
    assert running.at(date(2027, 2, 1), 12)["opened_round"] == 2
    running.at(date(2027, 2, 2), 8)
    later = [t for t in running.store.trades(1)["formula-ours"] if t.day == date(2027, 2, 1)]
    # T00 grew to about 12% of the portfolio, above the limit of one stock
    assert sorted((t.symbol, t.side) for t in later) == [("T00", "sell"), ("T05", "sell"), ("T12", "buy")]
    shown = running.service.contestant("formula-ours")
    notes = {(t["symbol"], t["side"]): t["note"] for t in shown["trades"]}
    assert notes["T05", "sell"] == "Quality เหลือ 59 ต่ำกว่า 60"
    assert "ตามเพดานต่อหุ้น" in notes["T00", "sell"]
    assert {note for (_, side), note in notes.items() if side == "buy"} == {""}
    held = {h["symbol"]: h for h in shown["holdings"]}
    assert held["T07"]["reason"] == "ถือต่อ: รอบนี้ไม่มีข้อมูลใหม่" and "Quality 98" in held["T01"]["reason"]


def test_house_formula_buys_back_up_after_the_loss_limit(running):
    running.at(date(2027, 1, 5), 8)
    for n in range(6, 32):
        for s in STOCKS:
            running.prices.changes[s.symbol, date(2027, 1, n)] = Bar(D(80), D(80))
    for s in STOCKS:
        running.prices.changes[s.symbol, date(2027, 2, 1)] = Bar(D(80), D(80))
    running.at(date(2027, 1, 30), 8)
    halved = running.service.contestant("formula-ours")
    assert halved["stop_level_pct"] == 15 and halved["cash"] > halved["value"] * D("0.4")
    running.at(date(2027, 2, 1), 12)
    running.at(date(2027, 2, 2), 8)
    after = running.service.contestant("formula-ours")
    assert len(after["holdings"]) == 12 and after["cash"] < after["value"] * D("0.01")


def test_a_guess_is_open_until_the_round_starts_and_is_scored_after_it(league):
    league.service.start_season(practice=False)
    league.at(START, 12)
    assert league.service.overview()["guessing"]["round"]["number"] == 1
    league.now = thai(START, 19, 59)
    league.service.predict(1, "monkey", None)
    league.now = thai(START, 20)
    with pytest.raises(SeasonConflictError):
        league.service.predict(1, "monkey", None)
    before = league.service.overview()["guessing"]
    assert before["history"] == [] and before["round"]["number"] == 2

    league.at(date(2027, 2, 1), 12)
    league.at(date(2027, 2, 2), 8)
    shown = league.service.overview()
    assert {(g["number"], g["who"]) for g in shown["guessing"]["history"]} == {(1, "you"), (1, "monkey")}
    mine = next(g for g in shown["guessing"]["history"] if g["who"] == "you")
    assert mine["champion_right"] == (shown["rounds"][0]["champion"] == "monkey")
    assert [(r["ai"], r["won"] + r["lost"] + r["drawn"]) for r in shown["rivals"]] == [("ai-value", 1), ("ai-quality", 1)]


def test_guesses_never_reach_the_ai_or_change_a_result(league, tmp_path):
    other = League(str(tmp_path / "other.sqlite"))
    for one in (league, other):
        one.service.start_season(practice=False)
    league.service.predict(1, "ai-macro", "ai-value")
    for one in (league, other):
        one.at(START)
        one.at(date(2027, 1, 5), 8)
    assert [c[:3] for c in sorted(league.ai.calls, key=lambda c: c[:2])] == [c[:3] for c in sorted(other.ai.calls, key=lambda c: c[:2])]
    assert league.service.overview()["standings"] == other.service.overview()["standings"]
