from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import time

import pytest

from application.company_data import service
from application.company_data.ports import CompanyDataUnavailableError
from application.company_data.service import CompanyDataService
from core.company_data.models import CompanyAnswer, Fetched, Part
from core.data_health import Outcome

START = datetime(2026, 5, 4, 9, tzinfo=timezone.utc)


class Source:
    name = "test"

    def __init__(self):
        self.asked, self.answer = [], lambda count: Fetched({"count": count}, True)

    def fetch(self, symbol, part):
        self.asked.append((symbol, part))
        return self.answer(len(self.asked))


class Store:
    def __init__(self):
        self.saved = []

    def latest(self, symbol, part):
        return next((a for a in reversed(self.saved) if (a.symbol, a.part) == (symbol, part) and a.is_whole), None)

    def save(self, answer):
        self.saved.append(answer)


class Clock:
    def __init__(self):
        self.now = START

    def __call__(self):
        return self.now

    def go(self, **time_passed):
        self.now += timedelta(**time_passed)


@pytest.fixture
def parts():
    return Source(), Store(), Clock()


@pytest.fixture
def told(monkeypatch):
    """What the status page gets to know."""
    reports = []
    monkeypatch.setattr(service, "report", lambda dataset, outcome, item="", reason="": reports.append((dataset, outcome, reason)))
    return reports


def down(count):
    raise ConnectionError("down")


@pytest.mark.parametrize("part, hours", [(Part.PROFILE, 6), (Part.STATEMENTS, 12), (Part.TRAILING, 12)])
def test_an_answer_is_used_until_it_is_too_old(parts, part, hours):
    source, _, clock = parts
    data = CompanyDataService(*parts)
    first = data.get("AAA", part)
    clock.go(hours=hours, seconds=-1)
    assert data.get("AAA", part) == first and len(source.asked) == 1
    clock.go(seconds=1)
    assert data.get("AAA", part).fetched_at == clock.now and source.asked[-1] == ("AAA", part)


def test_accounts_with_the_newest_quarter_are_asked_for_again_only_when_the_company_files(parts):
    source, _, clock = parts
    filed, answers = {"quarter": 1}, []
    source.answer = lambda count: Fetched(dict(filed), True)
    data = CompanyDataService(*parts, has_the_newest_quarter=lambda accounts, profile: accounts.content == profile.content)

    def asked_after(**time_passed):
        clock.go(**time_passed)
        answers.append(data.get("AAA", Part.STATEMENTS))
        return sum(part is Part.STATEMENTS for _, part in source.asked)

    assert [asked_after(), asked_after(days=2), asked_after(days=2)] == [1, 1, 1] and not answers[-1].is_old
    filed["quarter"] = 2
    assert asked_after(hours=13) == 2 and answers[-1].content == {"quarter": 2}
    assert asked_after(days=7) == 3  # the source can correct a figure later


@pytest.mark.parametrize("profile", ["down", "old"])
def test_accounts_are_asked_for_again_when_nobody_can_say_whether_there_are_new_ones(parts, profile):
    source, store, clock = parts
    data = CompanyDataService(*parts, has_the_newest_quarter=lambda accounts, _: True)
    data.get("AAA", Part.STATEMENTS)
    if profile == "old":
        store.save(CompanyAnswer("AAA", Part.PROFILE, "test", START, True, {}))
    clock.go(hours=13)
    whole = source.answer
    source.answer = lambda count: down(count) if source.asked[-1][1] is Part.PROFILE else whole(count)
    assert data.get("AAA", Part.STATEMENTS).fetched_at == clock.now


def test_a_part_of_another_source(parts, told):
    other = Source()
    other.name = "other"
    data = CompanyDataService(*parts, others={Part.FILED: other})
    assert [data.get("AAA", part).source for part in (Part.FILED, Part.PROFILE)] == ["other", "test"]
    assert told[0] == ("equity.accounts_sec", Outcome.OK, "")


def test_a_name_that_nobody_knows_is_not_asked_for_again_at_once(parts):
    source, _, clock = parts
    source.answer = lambda count: Fetched({}, is_whole=False, is_known=False)
    data = CompanyDataService(*parts)
    assert [data.get("NONE", Part.PROFILE).content for _ in range(3)] == [{}] * 3 and len(source.asked) == 1
    clock.go(seconds=60)
    data.get("NONE", Part.PROFILE)
    assert len(source.asked) == 2


def test_after_a_restart_the_kept_answer_is_used(parts):
    first = CompanyDataService(*parts).get("AAA", Part.PROFILE)
    again = CompanyDataService(*parts).get("AAA", Part.PROFILE)
    assert again.id == first.id and len(parts[0].asked) == 1


def test_what_another_process_fetched_later_is_used(parts):
    source, store, clock = parts
    data = CompanyDataService(*parts)
    data.get("AAA", Part.PROFILE)
    clock.go(hours=7)
    store.save(CompanyAnswer("AAA", Part.PROFILE, "test", clock.now, True, {"count": 99}))
    assert data.get("AAA", Part.PROFILE).content == {"count": 99} and len(source.asked) == 1


def test_only_what_the_source_says_from_now_on(parts):
    source, _, clock = parts
    CompanyDataService(*parts).get("AAA", Part.PROFILE)
    clock.go(minutes=1)
    data = CompanyDataService(*parts)
    data.accept_only_from_now_on()
    assert [data.get("AAA", Part.PROFILE).content for _ in range(2)] == [{"count": 2}] * 2
    assert len(source.asked) == 2


def test_half_an_answer_is_kept_for_the_record_but_asked_for_again(parts):
    source, store, _ = parts
    source.answer = lambda count: Fetched({"count": count}, count > 1)
    data = CompanyDataService(*parts)
    assert [data.get("AAA", Part.PROFILE).content["count"] for _ in range(3)] == [1, 2, 2]
    assert [a.is_whole for a in store.saved] == [False, True]


def test_a_failure_is_told_once_and_not_repeated_at_once(parts):
    source, _, clock = parts
    source.answer = down
    data = CompanyDataService(*parts)
    with pytest.raises(ConnectionError):
        data.get("AAA", Part.PROFILE)
    with pytest.raises(CompanyDataUnavailableError):
        data.get("AAA", Part.PROFILE)
    assert len(source.asked) == 1
    clock.go(seconds=60)
    source.answer = lambda count: Fetched({}, True)
    assert data.get("AAA", Part.PROFILE).content == {}


def test_the_last_answer_with_its_day_stands_in_for_a_source_that_is_down(parts, told):
    source, _, clock = parts
    CompanyDataService(*parts).get("AAA", Part.PROFILE)
    clock.go(days=30)
    source.answer = down
    data = CompanyDataService(*parts)
    for _ in range(2):  # the second time without asking again at once
        found = data.get("AAA", Part.PROFILE)
        assert (found.content, found.is_old, found.day) == ({"count": 1}, True, "2026-05-04")
    assert len(source.asked) == 2
    clock.go(seconds=60)
    source.answer = lambda count: Fetched({"count": count}, True)
    assert data.get("AAA", Part.PROFILE) == CompanyAnswer("AAA", Part.PROFILE, "test", clock.now, True, {"count": 3})
    assert told == [("equity.quotes", *said) for said in ((Outcome.OK, ""), (Outcome.SAVED, "ConnectionError"), (Outcome.OK, ""))]


def test_a_reader_that_wants_only_new_answers_gets_no_old_one(parts):
    source, _, clock = parts
    CompanyDataService(*parts).get("AAA", Part.PROFILE)
    clock.go(minutes=1)
    source.answer = down
    data = CompanyDataService(*parts)
    data.accept_only_from_now_on()
    with pytest.raises(ConnectionError):
        data.get("AAA", Part.PROFILE)


@pytest.mark.parametrize("days, content, is_old", [(1, {"count": 1}, True), (8, {"count": 2}, False)])
def test_a_whole_answer_beats_a_newer_half_while_it_may_judge(parts, told, days, content, is_old):
    source, _, clock = parts
    source.answer = lambda count: Fetched({"count": count}, count == 1)
    data = CompanyDataService(*parts)
    data.get("AAA", Part.STATEMENTS)
    clock.go(days=days)
    found = data.get("AAA", Part.STATEMENTS)
    assert (found.content, found.is_old) == (content, is_old)
    assert told[-1] == ("equity.accounts_yahoo", Outcome.HALF, "")


def test_a_name_that_nobody_knows_says_nothing_about_the_source(parts, told):
    def unknown(count):
        raise type("NotFound", (Exception,), {"response": type("R", (), {"status_code": 404})})()

    source = parts[0]
    source.answer = lambda count: Fetched({}, False, is_known=False)
    CompanyDataService(*parts).get("TYPO", Part.PROFILE)
    source.answer = unknown
    with pytest.raises(Exception):
        CompanyDataService(*parts).get("TYPO2", Part.PROFILE)
    assert told == []


@pytest.mark.parametrize("part, fetched, now, may", [
    (Part.PROFILE, "2026-05-01T15:00", "2026-05-04T15:00", True),  # Friday to Monday is one trading day
    (Part.PROFILE, "2026-05-01T15:00", "2026-05-05T15:00", False),
    (Part.PROFILE, "2026-05-04T23:00", "2026-05-06T03:00", True),  # Monday to Tuesday in New York
    (Part.STATEMENTS, "2026-05-01T15:00", "2026-05-08T15:00", True),
    (Part.STATEMENTS, "2026-05-01T15:00", "2026-05-08T15:01", False),
])
def test_how_long_a_figure_may_say_whether_a_stock_is_cheap(part, fetched, now, may):
    at, now = (datetime.fromisoformat(text).replace(tzinfo=timezone.utc) for text in (fetched, now))
    assert CompanyAnswer("AAA", part, "test", at, True, {}).may_judge_price(now) is may


def test_readers_at_the_same_time_ask_once(parts):
    source = parts[0]

    def slowly(count):
        time.sleep(0.05)
        return Fetched({"count": count}, True)

    source.answer = slowly
    data = CompanyDataService(*parts)
    with ThreadPoolExecutor(6) as pool:
        answers = list(pool.map(lambda _: data.get("AAA", Part.STATEMENTS).content, range(6)))
    assert answers == [{"count": 1}] * 6 and len(source.asked) == 1


def test_the_number_names_the_content_not_the_time():
    def number(symbol="AAA", part=Part.PROFILE, at=START, **content):
        return CompanyAnswer(symbol, part, "test", at, True, content).id

    same = number(a=1, b=2.5)
    assert same == number(b=2.5, a=1, at=START + timedelta(days=1))
    assert len({same, number(a=1, b=2.6), number("BBB", a=1, b=2.5), number(part=Part.TRAILING, a=1, b=2.5)}) == 4
