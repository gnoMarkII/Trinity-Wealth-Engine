"""What the user is told outside the page, and that nothing is told over and over."""
from datetime import date, timedelta

import pytest

from application.arena.notices import START_ON, StartReminder
from tests.application.arena.fake_ai import SCHOOLS
from tests.application.arena.league import START, thai


@pytest.fixture
def started(league):
    league.service.start_season(practice=False)
    return league


def told(league, what):
    return [text for title, text in league.notices if what in title]


def test_an_opened_round_is_told_once_with_its_day(started):
    started.at(START)
    started.at(START, 13)
    (text,) = told(started, "เปิดรอบที่ 1 แล้ว")
    assert f"{START.day}/{START.month}/{START.year}" in text and "ใช้พอร์ตเดิม" not in text
    assert not told(started, "ติดขัด")


def test_contestants_that_do_not_answer_are_told_once_a_day(started):
    started.ai.down = {"value"}
    assert started.at(START, 8)["status"] == "preparing"
    started.ai.down = {"value", "growth"}  # others do not make it another trouble
    started.at(START, 9)
    (text,) = told(started, "ติดขัด")
    assert "ยังไม่ตอบ" in text
    started.ai.down = set()
    assert started.at(START, 10)["opened_round"] == 1
    assert len(told(started, "ติดขัด")) == 1


def test_a_failure_is_told_again_on_the_next_day_only(started, monkeypatch):
    def broken(*args):
        raise RuntimeError("no disk")

    monkeypatch.setattr(started.service, "_open_round", broken)
    for hour in (8, 9, 10):
        assert started.at(START, hour)["status"] == "problem"
    assert len(told(started, "ติดขัด")) == 1 and "เปิดรอบไม่สำเร็จ" in told(started, "ติดขัด")[0]
    started.at(START + timedelta(days=1), 8)
    assert len(told(started, "ติดขัด")) == 2


def test_work_that_only_goes_on_later_is_no_trouble(started):
    usual = started.research.fetch

    def slow(symbols):
        started.now += timedelta(minutes=30)
        return usual(symbols)

    started.research.fetch = slow
    assert started.at(START, 8)["status"] == "preparing"
    assert not told(started, "ติดขัด")


def test_nobody_answering_an_event_is_told(running):
    running.ai.down = set(SCHOOLS)
    running.at(START + timedelta(days=1))
    running.service.announce("Rates are cut", "The bank cut its rate today.", "")
    for minutes in (30, 60):
        running.now += timedelta(minutes=minutes)
        assert running.service.run()["status"] == "preparing"
    assert len(told(running, "ติดขัด")) == 1


def test_a_notice_that_cannot_be_sent_stops_nothing(league):
    def broken(title, text):
        raise OSError("no screen")

    league.service = league.make(notify=broken)
    league.service.start_season(practice=False)
    assert league.at(START)["opened_round"] == 1


class TestStartReminder:
    @pytest.fixture
    def told(self):
        return []

    @pytest.fixture
    def remind(self, league, told):
        reminder = StartReminder(league.store, lambda title, text: told.append(title), lambda: league.now)

        def at(day: date, hour: int) -> int:
            league.now = thai(day, hour)
            reminder()
            return len(told)
        return at

    def test_once_a_day_from_the_chosen_day(self, remind):
        assert remind(START_ON - timedelta(days=1), 12) == 0
        assert remind(START_ON, 8) == 0
        assert [remind(START_ON, hour) for hour in (9, 10, 20)] == [1, 1, 1]
        assert remind(START_ON + timedelta(days=1), 9) == 2
        assert remind(START_ON + timedelta(days=3), 9) == 2

    def test_a_practice_round_does_not_count_as_started(self, league, remind):
        league.now = thai(START_ON, 8)
        league.service.start_season(practice=True)
        assert remind(START_ON, 9) == 1
        league.service.stop_season()
        league.service.start_season(practice=False)
        assert remind(START_ON + timedelta(days=1), 9) == 1
