"""The review of finished rounds and seasons, against the books it is made from."""
from datetime import date, timedelta
from decimal import Decimal as D

import pytest

from application.arena.books import SeasonBooks
from application.arena.season_view import SeasonReview
from core.arena.models import Bar
from core.market_calendar import is_us_trading_day
from tests.application.arena.league import START, League
from tests.application.arena.test_events import TUE, WED, held_by, only_held_by, report, sell

FEB = date(2027, 2, 1)


def sole_holders(league):
    """By contestant, a stock nobody else holds."""
    held = {c.id: held_by(league, c.id) for c in league.store.contestants(1) if not c.is_benchmark}
    return {
        name: alone[0] for name, mine in held.items()
        if (alone := [s for s in mine if not any(s in other for n, other in held.items() if n != name)])
    }


def lift(league, symbol, since, factor, until=date(2027, 8, 1)):
    """The stock trades at `factor` times its usual price from the open of that day on."""
    day = since
    while day < until:
        if is_us_trading_day(day):
            n = (day - START).days
            league.prices.changes[symbol, day] = Bar((100 + n) * D(factor), (101 + n) * D(factor))
        day += timedelta(days=1)


def review_of(league, finished=1):
    season = league.store.latest_season()
    return SeasonReview(league.store, season, finished, league.service._stocks(season))


@pytest.fixture
def holding(running):
    running.at(TUE, 8)
    return running


def to_february(league):
    """Books January and opens the second round, whose first day makes the first one finished."""
    assert league.at(date(2027, 1, 30), 8)["opened_round"] == 2
    league.at(date(2027, 2, 2), 8)
    return league.service.review()


def test_nothing_is_reviewed_before_a_round_is_over(league):
    nothing = {"rounds": [], "season": None, "replay": {"books": [], "events": []}, "hall": []}
    assert league.service.review() == nothing
    league.service.start_season(practice=False)
    league.at(START)
    assert league.service.review() == nothing
    league.at(TUE, 8)
    shown = league.service.review()
    assert (shown["rounds"], shown["season"], shown["hall"]) == ([], None, [])
    first = shown["replay"]["books"][0]
    assert first["fill_on"] == START
    assert {h["symbol"] for h in first["holdings"]["ai-value"]} == set(held_by(league, "ai-value"))


def test_a_round_is_told_by_the_numbers_of_the_books(holding):
    (best, star), (worst, flop) = [(n, s) for n, s in sole_holders(holding).items() if n.startswith("ai")][:2]
    lift(holding, star, date(2027, 1, 12), "1.5")
    lift(holding, flop, date(2027, 1, 12), "0.6")
    shown = to_february(holding)
    [told] = shown["rounds"]
    assert (told["month"], told["first_day"], told["last_day"]) == ("2027-01", START, date(2027, 1, 29))
    overview = holding.service.overview()
    assert told["champion"] == overview["rounds"][0]["champion"] == best
    results = {r["id"]: r for r in told["results"]}
    assert [r["place"] for r in told["results"]] == sorted(r["place"] for r in told["results"])
    assert told["results"][0]["id"] == best and told["results"][-1]["id"] == worst

    chart = overview["chart"]
    end = chart["days"].index(date(2027, 1, 29))
    for name, r in results.items():
        assert r["gain_pct"] == chart["lines"][name][end]
        assert r["excess_pct"] == r["gain_pct"] - told["index_gain_pct"]
        assert sum(r["origin"].values()) == pytest.approx(r["gain_pct"] - chart["lines"]["equal-weight"][end])
    assert told["beat_index"] == sum(r["excess_pct"] > 0 for r in told["results"])

    picks = {v["helped"]: v for v in told["decisions"] if v["kind"] == "pick"}
    assert (picks[True]["contestant"], picks[True]["symbol"]) == (best, star)
    assert (picks[False]["contestant"], picks[False]["symbol"]) == (worst, flop)
    assert picks[True]["why"] == f"เหตุผลของ {best[3:]}"
    favourites = {f["id"] for f in told["favourites"]}
    assert favourites == {"ai-value", "ai-growth", "ai-quality", "ai-macro"}


def test_the_points_of_the_picks_add_up_to_every_gain(holding):
    lift(holding, only_held_by(holding, "ai-value"), date(2027, 1, 12), "1.3")
    to_february(holding)
    review = review_of(holding)
    for c in review._players:
        points = sum(v.points for v in review._verdicts[0] if v.kind == "pick" and v.contestant == c.id)
        assert points == pytest.approx(review._gains[0][c.id])


def test_a_sale_before_a_fall_brings_the_medal_for_a_timely_turn(holding):
    symbol = only_held_by(holding, "ai-value")
    report(holding, symbol)
    holding.ai.replace["value", "event"] = [sell(symbol)]
    holding.at(WED, 8)
    lift(holding, symbol, date(2027, 1, 7), "0.7")
    [told] = to_february(holding)["rounds"]
    worth = SeasonBooks(holding.store, holding.store.latest_season()).worth_of(
        next(a for a in holding.store.event_answers(1) if a.status == "changed")
    )
    assert [m for m in told["medals"] if m["kind"] == "timely"] == [
        {"kind": "timely", "contestant": "ai-value", "points": worth, "cases": 1, "about": f"{symbol} ประกาศงบ"}
    ]
    best = next(v for v in told["decisions"] if v["kind"] == "answer" and v["helped"])
    assert (best["contestant"], best["symbol"], best["points"], best["why"]) == ("ai-value", symbol, worth, "ขายหลังงบ")


@pytest.mark.parametrize("factor, earned", [("1.05", True), ("1", False), ("0.9", False)])
def test_holding_on_is_steady_only_when_the_stock_beat_the_index(holding, factor, earned):
    symbol = only_held_by(holding, "ai-value")
    report(holding, symbol)
    holding.at(WED, 8)
    lift(holding, symbol, date(2027, 1, 7), factor)
    [told] = to_february(holding)["rounds"]
    steady = [(m["contestant"], m["about"]) for m in told["medals"] if m["kind"] == "steady"]
    assert steady == ([("ai-value", f"{symbol} ประกาศงบ")] if earned else [])


def test_the_stubborn_medal_needs_an_objection_and_a_stock_that_did_well(league):
    chosen = []

    def object_to_all(usual):
        chosen[:] = [c["symbol"] for c in usual["comments"]]
        return {"comments": [{**c, "stance": "against"} for c in usual["comments"]]}

    league.ai.replace["growth", "comment"] = [object_to_all]
    league.service.start_season(practice=False)
    league.at(START)
    league.at(TUE, 8)
    symbol = next(s for s in chosen if s in held_by(league, "ai-value"))
    lift(league, symbol, date(2027, 1, 12), "1.2")
    [told] = to_february(league)["rounds"]
    earned = {m["contestant"]: m for m in told["medals"] if m["kind"] == "stubborn"}
    assert "ai-value" in earned
    assert "ai-growth" not in earned  # its own objection does not count
    assert {m["about"] for m in earned.values() if m["cases"] == 1} <= {symbol}


def test_one_lucky_hold_does_not_make_up_for_the_others(holding):
    mine = held_by(holding, "ai-value")
    good, bad = [s for s in mine if s not in held_by(holding, "monkey")][:2]
    for symbol in (good, bad):
        report(holding, symbol)
    holding.at(WED, 8)
    lift(holding, good, date(2027, 1, 7), "1.05")
    lift(holding, bad, date(2027, 1, 7), "0.9")
    [told] = to_february(holding)["rounds"]
    assert not [m for m in told["medals"] if m["kind"] == "steady" and m["contestant"] == "ai-value"]


def test_losing_to_the_monkey_is_a_medal_too(holding):
    lift(holding, only_held_by(holding, "monkey"), date(2027, 1, 12), "2")
    [told] = to_february(holding)["rounds"]
    assert told["champion"] == "monkey"
    lost = [m for m in told["medals"] if m["kind"] == "monkey"]
    assert len(lost) == 5 and all(m["points"] < 0 for m in lost)


def play_to_the_end(league):
    day = START
    while league.store.latest_season().status == "active":
        league.at(day, 8)
        day = day + timedelta(days=1) if day.day < 6 else (day + timedelta(days=31)).replace(day=1)
        assert day < date(2027, 9, 1)


def test_a_finished_season_has_a_champion_and_a_page_in_the_hall(tmp_path):
    league = League(str(tmp_path / "whole.sqlite"))
    league.service.start_season(practice=False)
    league.at(START)
    league.at(TUE, 8)
    winner, star = next((n, s) for n, s in sole_holders(league).items() if n.startswith("ai"))
    lift(league, star, date(2027, 1, 12), "2")
    play_to_the_end(league)
    shown = league.service.review()
    assert [r["number"] for r in shown["rounds"]] == [6, 5, 4, 3, 2, 1]
    whole = shown["season"]
    overview = league.service.overview()
    leader = overview["standings"][0]
    assert whole["champion"] == leader["id"] == winner
    assert whole["rows"][0]["excess_pct"] == leader["excess_pct"]
    assert all(r["beta"] is not None for r in whole["rows"])
    assert whole["screens"]["ready"]
    top = next(v for v in whole["decisions"] if v["kind"] == "pick" and v["helped"])
    assert (top["contestant"], top["symbol"], top["month"]) == (winner, star, "2027-01")
    [page] = shown["hall"]
    assert (page["champion"], page["first_month"], page["last_month"], len(page["rounds"])) == (winner, "2027-01", "2027-06", 6)
    assert page["excess_pct"] == pytest.approx(leader["excess_pct"])

    # A practice season takes the page but not a place in the hall
    league.service.start_season(practice=True)
    later = league.service.review()
    assert (later["rounds"], later["season"], later["hall"]) == ([], None, [page])


def test_a_season_that_was_stopped_has_no_champion(holding):
    to_february(holding)
    holding.service.stop_season()
    shown = holding.service.review()
    assert shown["season"]["champion"] is None
    assert [(h["status"], h["champion"], len(h["rounds"])) for h in shown["hall"]] == [("stopped", None, 1)]


def test_a_practice_season_is_reviewed_and_never_enters_the_hall(league):
    league.service.start_season(practice=True)
    league.at(START)
    shown = to_february(league)
    assert (len(shown["rounds"]), shown["hall"]) == (1, [])
    assert not shown["season"]["screens"]["ready"] and shown["season"]["screens"]["rows"] == []


def test_the_replay_knows_the_storms(holding):
    n = (WED - START).days
    holding.prices.changes["SPY", WED] = Bar(D(100 + n), D(90))
    holding.at(date(2027, 1, 7), 8)
    events = holding.service.review()["replay"]["events"]
    assert [(e["day"], e["storm"]) for e in events if e["storm"]] == [(WED, True)]
