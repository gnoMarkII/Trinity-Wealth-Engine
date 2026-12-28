"""Rounds can be asked for at any time of any day, and never get a price that was known when they were chosen."""
from datetime import date, datetime, time, timedelta

import pytest

from core.market_calendar import NY_TZ
from tests.application.arena.fake_ai import SCHOOLS
from tests.application.arena.league import START, thai

SATURDAY = date(2027, 1, 9)
MONDAY = date(2027, 1, 11)
FEBRUARY = date(2027, 2, 1)  # a Monday


@pytest.mark.parametrize("day, hour, minute, fills", [
    (SATURDAY, 10, 0, MONDAY),
    (date(2027, 1, 10), 23, 30, MONDAY),
    (MONDAY, 3, 0, MONDAY),
    (MONDAY, 18, 59, MONDAY),
    (MONDAY, 19, 0, date(2027, 1, 12)),  # too late to be sure of being ready
    (MONDAY, 21, 0, date(2027, 1, 12)),
    (MONDAY, 23, 0, date(2027, 1, 12)),  # New York is trading
    (date(2027, 1, 16), 12, 0, date(2027, 1, 19)),  # Monday the 18th is a holiday
])
def test_a_start_opens_the_round_at_once_for_the_next_open(league, day, hour, minute, fills):
    league.now = thai(day, hour, minute)
    league.service.start_season(practice=True)
    assert league.service.overview()["season"]["opening_for"] == fills
    assert league.service.run()["opened_round"] == 1
    (opened,) = league.store.rounds(1)
    assert opened.fill_on == fills
    assert opened.submitted_at < datetime.combine(fills, time(9, 30), NY_TZ)
    shown = league.service.overview()["season"]
    assert (shown["opening_for"], shown["next_round_on"]) == (None, FEBRUARY)
    league.at(fills + timedelta(days=1), 8)
    assert {t.day for trades in league.store.trades(1).values() for t in trades} == {fills}


def test_a_real_season_can_begin_on_the_ninth(league):
    league.now = thai(SATURDAY, 10)
    assert league.service.overview()["next_start"] == {
        "practice": MONDAY, "season": MONDAY, "press_before": thai(MONDAY, 19),
    }
    assert league.service.start_season(practice=False).first_month == "2027-01"
    league.service.run()
    assert [(r.month, r.fill_on) for r in league.store.rounds(1)] == [("2027-01", MONDAY)]
    assert league.at(FEBRUARY, 12)["opened_round"] == 2


def test_a_real_season_waits_for_the_next_month_when_little_is_left_of_this_one(league):
    league.now = thai(date(2027, 1, 20), 12)
    assert league.service.overview()["next_start"]["season"] == FEBRUARY
    league.service.start_season(practice=False)
    assert league.service.run()["opened_round"] is None
    assert league.service.overview()["season"]["opening_for"] is None
    assert league.at(date(2027, 1, 29), 23)["opened_round"] == 1  # nothing to wait for before the first round
    assert league.store.rounds(1)[0].fill_on == FEBRUARY


def test_a_later_round_waits_for_the_last_session_and_then_opens_on_the_weekend(running):
    friday = date(2027, 1, 29)
    assert running.at(friday, 23)["opened_round"] is None  # still trading
    assert running.at(date(2027, 1, 30), 4)["opened_round"] is None  # closed, prices not final
    done = running.at(date(2027, 1, 30), 8)
    assert (done["booked"][-1], done["opened_round"]) == (friday.isoformat(), 2)
    assert running.store.rounds(1)[1].fill_on == FEBRUARY
    running.at(date(2027, 2, 2), 8)
    assert running.service.overview()["season"]["rounds_finished"] == 1


def test_a_league_that_is_only_on_late_in_the_evening_still_plays_every_month(league):
    league.now = thai(date(2027, 1, 3), 22)
    league.service.start_season(practice=False)
    day = date(2027, 1, 3)
    while day < date(2027, 3, 5):
        league.at(day, 22)
        day += timedelta(days=1)
    assert [(r.month, r.fill_on) for r in league.store.rounds(1)] == [
        ("2027-01", START), ("2027-02", FEBRUARY), ("2027-03", date(2027, 3, 1)),
    ]


def test_news_late_in_the_evening_is_answered_for_the_next_open(running):
    running.at(date(2027, 1, 5), 8)
    running.service.announce("ข่าวใหญ่ของโลก", "", "")
    running.at(date(2027, 1, 5), 22)
    found = {a.contestant_id: a.status for a in running.store.event_answers(1)}
    assert {found[f"ai-{name}"] for name in SCHOOLS} == {"kept"}


def test_what_was_begun_in_time_is_finished_for_the_same_open(league):
    league.now = thai(START, 18, 50)
    league.service.start_season(practice=False)
    league.ai.down = {"value"}
    assert league.service.run()["opened_round"] is None
    league.ai.down = set()
    assert league.at(START, 19, 10)["opened_round"] == 1
    assert league.store.rounds(1)[0].fill_on == START


def marks(league, month, name):
    return [d["day"].day for d in league.service.calendar(month)["days"] if d[name]]


def test_the_calendar_before_a_season_shows_whole_rounds(league):
    league.now = thai(date(2027, 1, 9), 12)
    january = league.service.calendar(None)
    assert (january["month"], january["today"], january["round_number"]) == ("2027-01", SATURDAY, None)
    assert january["is_plan"]
    assert marks(league, "2027-01", "starts_round") == [11] and marks(league, "2027-01", "ends_round") == [29]
    assert marks(league, "2027-01", "keep_on") == [9, 10, 11, 30, 31]
    assert marks(league, "2027-02", "starts_round") == [1] and marks(league, "2027-02", "ends_round") == [26]
    assert marks(league, "2027-02", "keep_on") == [1, 27, 28]
    league.now = thai(date(2027, 1, 20), 12)  # too late for January
    assert marks(league, "2027-01", "starts_round") == [] and marks(league, "2027-01", "keep_on") == [30, 31]
    assert not any(d["market_open"] for d in january["days"] if d["day"].day in (1, 2, 3, 9, 10, 18))


def test_the_calendar_says_what_the_league_then_does(running):
    running.now = thai(date(2027, 1, 20), 12)
    assert marks(running, "2027-01", "starts_round") == [4] and marks(running, "2027-01", "ends_round") == [29]
    assert marks(running, "2027-01", "keep_on") == [30, 31]
    planned = [marks(running, f"2027-{n:02}", "starts_round") for n in range(2, 8)]
    assert planned == [[1], [1], [1], [3], [1], []]  # six rounds, so none in July
    assert running.service.calendar("2027-06")["round_number"] == 6
    assert marks(running, "2027-06", "keep_on") == [1]  # and nothing to be ready for after the last
    running.at(date(2027, 1, 30), 8)
    running.at(date(2027, 2, 2), 8)
    past = running.service.calendar("2027-01")
    assert past["champion"] == running.service.overview()["rounds"][0]["champion"]
    assert not past["is_plan"] and marks(running, "2027-01", "keep_on") == []


def test_the_calendar_moves_a_round_that_is_late(running):
    running.now = thai(date(2027, 2, 3), 21)  # nobody was here on the first
    assert marks(running, "2027-02", "starts_round") == [4]
    assert marks(running, "2027-02", "keep_on")[:2] == [3, 4]


def test_a_stopped_season_plans_nothing(running):
    running.now = thai(date(2027, 1, 20), 12)
    running.service.stop_season()
    assert marks(running, "2027-01", "starts_round") == [4] and marks(running, "2027-01", "ends_round") == []
    assert running.service.calendar("2027-02")["round_number"] is None


def test_a_later_round_waits_until_the_last_session_is_booked(running):
    running.at(date(2027, 1, 29), 8)
    running.prices.down = True
    assert running.at(date(2027, 1, 30), 8)["opened_round"] is None
    running.prices.down = False
    assert running.at(date(2027, 1, 30), 9)["opened_round"] == 2


def test_guessing_stays_open_until_the_orders_close(league):
    league.now = thai(MONDAY, 19)  # the round is for Tuesday
    league.service.start_season(practice=True)
    league.service.run()
    guess = league.service.overview()["guessing"]["round"]
    assert (guess["number"], guess["closes_at"]) == (1, thai(date(2027, 1, 12), 20))
