"""Data that is not complete: the round waits for the user, who has it fetched again or lets the round go on."""
from datetime import date, timedelta
from decimal import Decimal as D

import pytest

from application.arena.ports import ResearchUnavailableError, SeasonConflictError
from core.arena.stock_card import CARD_VALUES, Research
from tests.application.arena.league import START, thai

SATURDAY = date(2027, 1, 2)


@pytest.fixture
def started(league):
    league.service.start_season(practice=False)
    return league


def ready(league):
    return league.service.overview()["readiness"]


def states(league):
    return {i["what"]: i["state"] for i in ready(league)["items"]}


def later(league, **by):
    league.now += timedelta(**by)
    return league.service.run()


def no_report(league):
    league.research.written_on = lambda: date(2026, 12, 30)
    league.research.on_refresh = lambda: (_ for _ in ()).throw(ResearchUnavailableError("no report"))


def test_complete_data_holds_nothing_up(started):
    assert started.at(START)["opened_round"] == 1
    kept = started.store.parts_named(1, START, "ready-")
    assert list(kept) == ["ready-check-start-1", "ready-check-stocks-1"] and not any(p["holds"] for p in kept.values())
    assert ready(started) is None and [t for t, _ in started.notices] == ["สนามแข่งพอร์ต: เปิดรอบที่ 1 แล้ว"]


def test_the_round_waits_before_anybody_is_asked_and_says_so_once(started):
    started.research.macro_without = {"events": [], "sectors": None}
    assert started.at(START, 8)["status"] == "preparing"
    later(started, minutes=30)
    assert started.ai.count() == 0 and [t for t, _ in started.notices] == ["สนามแข่งพอร์ต: ข้อมูลยังไม่ครบ"]
    shown = ready(started)
    assert (shown["step"], shown["waiting"], shown["can_go_on"], shown["asked"]) == ("start", True, True, False)
    assert shown["waits_until"] == thai(START, 18)
    assert started.service.overview()["season"]["last_error"] is None  # told by the panel alone
    assert {what for what, state in states(started).items() if state != "ready"} == {"sectors", "calendar"}
    assert len(started.store.parts_named(1, START, "ready-")) == 1  # nothing new to keep


def test_what_comes_by_itself_lets_the_round_go_on(started):
    started.research.macro_without = {"events": []}
    started.at(START, 8)
    started.research.macro_without = {}
    assert later(started, minutes=30)["opened_round"] == 1


def test_the_user_lets_it_go_on_with_what_there_is(started):
    started.research.macro_without = {"events": []}
    started.at(START, 8)
    started.now += timedelta(minutes=5)
    started.service.see_to_data("start", None)
    assert (ready(started)["waiting"], ready(started)["asked"]) == (False, True)
    assert later(started, seconds=1)["opened_round"] == 1
    assert [i["what"] for i in started.service.decision_trail(1, 1, "ai-value")["lacking"]] == ["calendar"]


def test_without_the_user_it_goes_on_in_the_evening(started):
    started.research.macro_without = {"events": []}
    assert started.at(START, 17, 59)["opened_round"] is None
    assert started.at(START, 18)["opened_round"] == 1


def test_the_report_is_made_again_on_request_even_after_the_usual_tries(started):
    no_report(started)
    started.at(START, 8)
    later(started, minutes=30)
    later(started, minutes=30)
    assert started.research.refreshes == 2 and states(started)["economy"] == "old"
    started.now += timedelta(minutes=1)
    started.service.see_to_data("start", "economy")
    assert ready(started)["asked"]
    later(started, seconds=1)
    assert started.research.refreshes == 3
    assert (ready(started)["waiting"], ready(started)["asked"]) == (True, False)  # failed again: the user can choose anew
    later(started, minutes=30)
    assert started.research.refreshes == 3  # one request, one try
    started.research.on_refresh = lambda: setattr(started.research, "written_on", None)
    started.service.see_to_data("start", "economy")
    assert later(started, seconds=1)["opened_round"] == 1


def test_sectors_are_made_again_although_the_report_is_of_today(started):
    started.research.macro_without = {"sectors": None}
    started.at(START, 8)
    assert started.research.refreshes == 0
    started.research.on_refresh = lambda: setattr(started.research, "macro_without", {})
    started.service.see_to_data("start", "sectors")
    assert later(started, seconds=1)["opened_round"] == 1 and started.research.refreshes == 1


def test_a_round_held_over_the_weekend_gets_the_report_of_each_day(league):
    league.now = thai(SATURDAY, 10)
    league.service.start_season(practice=False)
    no_report(league)
    league.service.run()
    later(league, minutes=30)
    later(league, minutes=30)
    assert league.research.refreshes == 2
    later(league, days=1)
    assert league.research.refreshes == 3


def test_a_missing_stock_holds_the_portfolios_and_only_it_is_fetched_again(started):
    started.research.missing = {"T05"}
    assert started.at(START, 8)["status"] == "preparing"
    (stocks,) = [i for i in ready(started)["items"] if i["what"] == "stocks"]
    assert (stocks["state"], stocks["names"], stocks["have"], stocks["of"]) == ("partial", ["T05"], 39, 40)
    assert started.ai.count("shortlist") == 4 and started.ai.count("notes") == 0
    asked = len(started.research.asked)
    with pytest.raises(SeasonConflictError):  # an answer to the look before
        started.service.see_to_data("start", None)
    started.research.missing = set()
    started.service.see_to_data("stocks", "stocks")
    assert later(started, seconds=1)["opened_round"] == 1
    assert started.research.asked[asked:] == ["T05"]
    research = started.store.preparation(1, START, "research")["research"]
    assert len(research) == 40 and all(r["values"]["roic_pct"] == D(10) for r in research.values())


def test_a_source_that_is_down_can_be_gone_without(started):
    started.research.down = True
    started.at(START, 8)
    assert states(started)["stocks"] == "missing"
    started.service.see_to_data("stocks", None)
    later(started, seconds=1)
    assert started.ai.count("notes") == 16 and not ready(started)["waiting"]
    assert started.store.preparation(1, START, "research")["research"] == {}


def test_gaps_are_fetched_once_more_and_then_only_told(started):
    usual, asked = started.research.fetch, []

    def fetch(symbols):
        asked.append(list(symbols))
        thin = Research({**dict.fromkeys(CARD_VALUES), "roic_pct": D(10), "beta": D("1.1"), "pe": D(9)}, topics={"valuation": {"base_target_usd": D(123)}}, business="x")
        full = Research({**dict.fromkeys(CARD_VALUES, D(2)), "roic_pct": D(10), "beta": None}, business="x")
        found = {**usual(symbols), **{s: thin for s in symbols if s in {"T05", "T06"}}}
        return {**found, "T05": full} if symbols == ["T05", "T06"] else found

    started.research.fetch = fetch
    assert started.at(START)["opened_round"] == 1  # nobody has to press anything
    assert asked[-1] == ["T05", "T06"]
    check = started.store.parts_named(1, START, "ready-check-stocks")["ready-check-stocks-1"]
    assert (check["items"][0]["state"], check["items"][0]["thin"]) == ("ready", ["T06"])
    kept = started.store.preparation(1, START, "research")["research"]["T05"]["values"]
    assert (kept["pe"], kept["beta"]) == (D(2), D("1.1"))  # the fuller answer counts, its gaps come from the other


def test_without_a_usable_list_there_is_no_going_on(started):
    started.stocks.fails = True
    started.stocks.built = thai(date(2026, 12, 20))
    started.at(START, 8)
    assert states(started) == {"list": "missing"} and not ready(started)["can_go_on"]
    with pytest.raises(SeasonConflictError, match="รายชื่อหุ้น"):
        started.service.see_to_data("start", None)
    started.stocks.fails = False
    assert later(started, minutes=30)["opened_round"] == 1


def test_a_recent_list_can_be_used_before_the_evening(started):
    started.stocks.fails = True
    started.at(START, 8)
    assert states(started)["list"] == "old"
    started.service.see_to_data("start", None)
    assert later(started, seconds=1)["opened_round"] == 1


def test_books_that_are_behind_hold_the_next_round(running):
    running.at(date(2027, 1, 5), 8)
    running.prices.down = True
    february = date(2027, 2, 1)
    assert running.at(february, 12)["opened_round"] is None
    assert states(running)["books"] == "old"
    running.prices.down = False
    assert later(running, minutes=30)["opened_round"] == 2


def test_nothing_to_see_to(running):
    with pytest.raises(SeasonConflictError, match="ไม่มีรอบ"):
        running.service.see_to_data("start", None)
