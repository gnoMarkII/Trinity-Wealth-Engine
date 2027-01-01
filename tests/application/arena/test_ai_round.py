"""The AI contestants: what they are asked, what is accepted, and what happens when they fail."""
from datetime import date, timedelta
from decimal import Decimal as D
from dataclasses import replace
import json
import sqlite3

import pytest

from application.arena.ports import AiUnavailableError, ResearchUnavailableError
from application.arena.stock_list import FLAGS
from core.arena.debate import borrowed_stocks, draft_lists
from core.arena.models import CONTESTANTS, Bar, Pick
from core.arena.stock_card import NO_DATA
from core.arena.rules import cut_to_limits, violations
from tests.application.arena.fake_ai import SCHOOLS
from tests.application.arena.league import RULES, START, STOCKS, League

AI = [c.id for c in CONTESTANTS if c.kind == "ai"]
FEBRUARY = date(2027, 2, 1)


def statuses(league, number=1):
    return {d.contestant_id: d.status for d in league.store.decisions(1) if d.round_number == number and d.contestant_id in AI}


def picks_of(league, name, number=1):
    return next(d.picks for d in league.store.decisions(1) if (d.contestant_id, d.round_number) == (name, number))


def lists_of(league, day=START):
    return {name: set(own) for name, own in league.store.preparation(1, day)["lists"].items()}


def shown(league, school, task):
    """What it was given the last time."""
    return json.loads(next(c[2] for c in reversed(league.ai.calls) if c[:2] == (school, task)))


def test_momentum_comes_from_real_prices_and_is_the_same_in_the_table_and_on_the_card(league):
    def bars(symbol, since):
        # doubles until a month ago, pays 2 along the way, is split in two and then falls by half
        return {
            START - timedelta(days=370): Bar(D(100), D(100)), START - timedelta(days=200): Bar(D(148), D(148), D(2)),
            START - timedelta(days=100): Bar(D(75), D(75), D(0), D(2)), START - timedelta(days=35): Bar(D(100), D(100)),
            START - timedelta(days=4): Bar(D(50), D(50)),
        }

    usual = league.prices.fetch
    league.prices.fetch = lambda symbols, since: {**usual(symbols, since), "T00": bars("T00", since), "T01": {START - timedelta(days=9): Bar(D(5), D(5))}}
    league.service.start_season(practice=False)
    league.at(START)
    table = shown(league, "value", "shortlist")["table"]
    at = table["columns"].index("momentum_12_1_pct")
    found = {row[0]: row[at] for row in table["rows"]}
    assert found["T00"] == pytest.approx(102.7)  # 1.5 x 150/148 x 100/75 - 1
    assert found["T01"] is None  # too young, and the list of this test has no estimate
    card = next(c for _, task, sent, _ in league.ai.calls if task == "notes" for c in json.loads(sent)["cards"] if c["symbol"] == "T00")
    assert card["values"]["momentum_12_1_pct"] == found["T00"]


@pytest.fixture
def started(league):
    league.service.start_season(practice=False)
    return league


def test_everybody_goes_through_every_step_once(running):
    assert statuses(running) == dict.fromkeys(AI, "debated")
    for school in SCHOOLS:
        assert [running.ai.count(t, school) for t in ("shortlist", "notes", "draft", "comment", "final")] == [1, 4, 1, 1, 1]
    assert all(len(picks_of(running, name)) == 12 for name in AI)
    assert len(running.research.asked) == len(set(running.research.asked)) == 40


def test_models_and_instructions_stay_as_they_were_when_the_season_began(started):
    season = started.store.latest_season()
    assert season.ai == started.ai.setup() and season.ai.prompts["value.md"] == "about value"
    started.ai.setup = lambda: pytest.fail("the season has its own")
    started.at(START)
    assert {a.model for a in started.store.answers(1, START)} == {"model-a-001"}


@pytest.mark.parametrize("task", ["shortlist", "notes", "draft", "comment", "final"])
def test_a_run_that_breaks_off_is_carried_on_without_asking_twice(started, tmp_path, task):
    whole = League(str(tmp_path / "whole.sqlite"))
    whole.service.start_season(practice=False)
    whole.at(START)

    started.ai.replace["growth", task] = [AiUnavailableError("busy")]
    first = started.at(START, 8)
    assert (first["status"], first["opened_round"]) == ("preparing", None)
    assert "AI Growth" in started.store.latest_season().last_error
    assert started.at(START, 9)["opened_round"] == 1
    assert started.store.latest_season().last_error is None
    assert started.ai.count() == whole.ai.count() + 1  # only the one that got no answer
    assert started.stocks.refreshes == 1 and len(started.research.asked) == 40
    assert [d.picks for d in started.store.decisions(1)] == [d.picks for d in whole.store.decisions(1)]


def test_the_first_round_waits_for_everybody_to_the_next_session(started):
    """Nobody has anything to keep yet, so opening without an AI would leave it in cash for a month."""
    started.ai.down = {"value"}
    for hour in (12, 18, 19):
        assert started.at(START, hour)["opened_round"] is None
    assert started.service.overview()["season"]["last_error"] == "AI Value ยังไม่ตอบ จะถามใหม่ · ตรวจงบ AI"
    started.ai.down = set()
    assert started.at(START, 19, 20)["opened_round"] == 1  # still in time


def test_the_first_round_opens_a_day_later_when_an_ai_never_came(started):
    started.ai.down = {"value"}
    started.at(START, 19)
    started.at(START, 19, 55)
    started.ai.down = set()
    assert started.at(START, 21)["opened_round"] == 1
    assert statuses(started) == dict.fromkeys(AI, "debated")
    assert [r.fill_on for r in started.store.rounds(1)] == [date(2027, 1, 5)]


def test_an_ai_that_fails_later_keeps_what_it_holds(running):
    running.at(date(2027, 1, 5), 8)
    before = running.service.contestant("ai-value")
    running.ai.down = {"value"}
    running.at(FEBRUARY, 18)
    running.at(FEBRUARY, 19)
    running.at(date(2027, 2, 2), 8)
    assert statuses(running, 2) == {**dict.fromkeys(AI, "debated"), "ai-value": "kept"}
    after = running.service.contestant("ai-value")
    assert [(h["symbol"], h["shares"]) for h in after["holdings"]] == [(h["symbol"], h["shares"]) for h in before["holdings"]]
    assert len(after["trades"]) == len(before["trades"])


def test_nobody_is_asked_right_before_the_close(started):
    started.ai.down = set(SCHOOLS)
    assert started.at(START, 18, 50)["opened_round"] is None
    started.ai.down, started.ai.calls = set(), []
    assert started.at(START, 19, 55)["opened_round"] is None
    assert started.ai.calls == []


def test_failing_in_the_debate_leaves_the_draft(started):
    started.ai.replace["macro", "comment"] = [{}] * 4
    started.at(START)
    assert statuses(started)["ai-macro"] == "undebated"
    assert started.ai.count("final", "macro") == 0
    draft = next(a for a in started.store.answers(1, START) if (a.contestant_id, a.step) == ("ai-macro", "draft"))
    assert [p.symbol for p in picks_of(started, "ai-macro")] == [p["symbol"] for p in draft.content["picks"]]


def test_one_correction_then_the_answer_is_used(started):
    too_heavy = lambda usual: {**usual, "picks": [{**p, "weight_pct": 20} for p in usual["picks"]]}
    started.ai.replace["value", "draft"] = [too_heavy]
    started.at(START)
    assert statuses(started)["ai-value"] == "debated"
    first, second = [c[3] for c in started.ai.calls if c[:2] == ("value", "draft")]
    assert first is None and any("limit of one stock" in p for p in second.problems)


@pytest.mark.parametrize("spoil, said", [
    (lambda p: {**p, "cites": [{"name": "roic_pct", "value": 11}, {"name": "beta", "value": 1.1}]}, "roic_pct is 10, not 11"),
    (lambda p: {**p, "cites": p["cites"][:1]}, "at least 2"),
    (lambda p: {**p, "symbol": "T59" if p["symbol"] != "T59" else "T58"}, "same stock twice"),
    (lambda p: {**p, "symbol": "NOPE" + p["symbol"]}, "not on the list"),
    (lambda p: {**p, "reason": " "}, "no reason"),
])
def test_a_portfolio_that_keeps_breaking_a_rule_never_reaches_the_books(started, spoil, said):
    broken = lambda usual: {**usual, "picks": [spoil(p) for p in usual["picks"]]}
    started.ai.replace["value", "draft"] = [broken] * 4
    assert started.at(START)["opened_round"] is None
    assert started.service.overview()["season"]["last_error"] == "AI Value ยังเลือกหุ้นไม่ได้ จะเปิดรอบแรกในวันทำการถัดไป"
    answers = [a for a in started.store.answers(1, START) if (a.contestant_id, a.step) == ("ai-value", "draft")]
    assert [a.status for a in answers] == ["rejected"] * 4
    assert any(said in p for p in answers[0].problems)


def test_a_rejected_answer_counts_even_when_the_run_breaks_off(started):
    empty = lambda usual: {**usual, "picks": []}
    started.ai.replace["value", "draft"] = [empty, AiUnavailableError("busy"), empty, empty, empty]
    started.at(START, 8)
    started.at(START, 9)
    assert started.ai.count("draft", "value") == 5
    assert started.store.rounds(1) == []  # the first one was not forgotten


def test_shortlist_over_the_limit_is_cut_by_the_rules(started):
    crowded = lambda usual: {"symbols": [s.symbol for s in STOCKS if s.sector in ("Sector 1", "Sector 2")]}
    started.ai.replace["growth", "shortlist"] = [crowded] * 4
    started.at(START)
    assert statuses(started)["ai-growth"] == "debated"
    assert started.ai.count("shortlist", "growth") == 4
    # Eight are left, too few for a portfolio, so everybody's stocks are open to it
    assert len(shown(started, "growth", "draft")["table"]["rows"]) > 15
    assert len(shown(started, "value", "draft")["table"]["rows"]) == 15


def test_a_moat_must_rest_on_the_card_or_it_is_taken_out(started):
    def judged(**changes):
        return lambda usual: {**usual, "notes": [{**n, **changes} for n in usual["notes"]]}

    invented = judged(moat_why="ขายดีใน 77 ประเทศ")
    started.ai.replace["quality", "notes"] = [invented] * 8
    started.at(START)
    of = [a for a in started.store.answers(1, started.store.rounds(1)[0].fill_on) if a.contestant_id == "ai-quality" and a.step.startswith("notes-")]
    first, last = [a for a in of if a.attempt == 1], [a for a in of if a.attempt == 2]
    assert all("77 in the text is not a value" in a.problems[0] for a in first)
    assert {a.status for a in last} == {"ok"}
    assert {(n["moat"], n["for"]) for a in last for n in a.content["notes"]} == {("unclear", "good")}
    card = json.loads(next(c[2] for c in started.ai.calls if c[1] == "notes"))["cards"][0]
    assert card["industry"] == "Test Makers" and "40 kinds" in card["business"]
    assert card["revenue_parts"] == {"year_until": "2026-12-31", "segment_pct.Test shops": 70, "segment_pct.other or not split": 30}


def test_a_short_shortlist_is_added_to_instead_of_named_again(started):
    of = lambda *names: [s.symbol for s in STOCKS if s.sector in names]
    crowded, more = of("Sector 1", "Sector 2"), of("Sector 3", "Sector 4", "Sector 5")
    started.ai.replace["growth", "shortlist"] = [{"symbols": crowded}, {"symbols": [*more, "GONE", more[0]]}]
    started.at(START)
    first, second = [a for a in started.store.answers(1, started.store.rounds(1)[0].fill_on) if (a.contestant_id, a.step) == ("ai-growth", "shortlist")]
    assert "Missing: at least 7" in first.problems[-1]
    assert "no more of Sector 1, Sector 2." in first.problems[-1] and "Sector 3 up to 4" in first.problems[-1]
    assert second.status == "ok"
    named = second.content["symbols"]
    assert len(set(named)) == len(named) and "GONE" not in named and set(named) <= {*crowded, *more}
    assert set(named) & set(crowded) and set(named) & set(more)


def test_a_change_of_mind_must_name_the_comment_behind_it(started):
    def changed(school):
        def answer(usual):
            data = json.loads(next(c[2] for c in reversed(started.ai.calls) if c[:2] == ("quality", "final")))
            book = started.ai._book("quality", data, weight=7)
            said = data["comments"][0]
            return {"replies": [], "keep_draft": False, **book, "changes": [{"school": school or said["school"], "symbol": said["symbol"], "why": "x"}]}
        return answer
    started.ai.replace["quality", "final"] = [changed("quality"), changed(None)]
    started.at(START)
    assert statuses(started)["ai-quality"] == "debated"
    assert {p.weight for p in picks_of(started, "ai-quality")} == {D("0.07")}
    assert started.ai.count("final", "quality") == 2


def objecting(league, picks=lambda book, symbol: None, **reply):
    """Macro speaks against all; value answers the first objection to its draft with `reply`, the others as usual."""
    league.ai.replace["macro", "comment"] = [
        lambda usual: {"comments": [{**c, "stance": "against", "text": "ค่า 10 แย่"} for c in usual["comments"]]}
    ]

    def answer(usual):
        first, *rest = usual["replies"]
        data = json.loads(next(c[2] for c in reversed(league.ai.calls) if c[:2] == ("value", "final")))
        changed = picks(league.ai._book("value", data)["picks"], first["symbol"])
        book = {"keep_draft": False, "picks": changed, "favourite": changed[-1]["symbol"]} if changed else {}
        return {**usual, **book, "replies": [{**first, **reply}, *rest]}
    return answer


def lighter(book, symbol):
    return [{**p, "weight_pct": 5 if p["symbol"] == symbol else p["weight_pct"]} for p in book]


def finals(league):
    return [a for a in league.store.answers(1, START) if (a.contestant_id, a.step) == ("ai-value", "final")]


def test_holders_answer_everybody_who_spoke_against_their_stock(started):
    started.ai.replace["value", "final"] = [objecting(started, text="ค่า 10 ยังพอ และถือ 8% เท่าเดิม")]
    started.at(START)
    data = shown(started, "value", "final")
    drafted = {p["symbol"] for p in data["your_draft"]}
    against = [(c["symbol"], c["school"]) for c in data["comments"] if c["stance"] == "against" and c["symbol"] in drafted]
    assert against and [(a["symbol"], a["school"]) for a in data["must_answer"]] == against
    assert shown(started, "macro", "final")["must_answer"] == []
    [answer] = finals(started)
    assert answer.status == "ok" and answer.content["keep_draft"]
    talker = started.service.talk(1)["players"][0]
    assert talker["moves"] == [] and [(r["symbol"], r["contestant"]) for r in talker["replies"]] == [(s, "ai-macro") for s, _ in against]


def test_who_is_convinced_holds_less_of_the_stock(started):
    started.ai.replace["value", "final"] = [objecting(started, lighter, convinced=True)]
    started.at(START)
    assert [a.status for a in finals(started)] == ["ok"]
    [move] = started.service.talk(1)["players"][0]["moves"]
    assert (move["from_pct"], move["to_pct"]) == (8, 5)


@pytest.mark.parametrize("reply, said", [
    ({"school": "growth"}, "replies must answer each of must_answer once: macro on "),
    ({"convinced": True}, "convinced by macro, so it must weigh less than the 8% of the draft"),
    ({"cites": []}, "quote at least 1 different values"),
    ({"text": "โต 77%"}, "77 in the text is not a value of this stock"),
    ({"text": " "}, "no reason"),
])
def test_a_reply_that_says_nothing_or_is_not_followed_is_refused(started, reply, said):
    started.ai.replace["value", "final"] = [objecting(started, **reply)]
    started.at(START)
    refused, second = finals(started)
    assert (refused.status, second.status) == ("rejected", "ok")
    assert any(said in p for p in refused.problems)


def test_a_draft_is_made_from_the_own_list_only(started):
    foreign = lambda usual: {**usual, "picks": [{**usual["picks"][0], "symbol": "T20"}, *usual["picks"][1:]]}
    started.ai.replace["value", "draft"] = [foreign]
    started.at(START)
    data, own = shown(started, "value", "draft"), lists_of(started)["ai-value"]
    assert {r[0] for r in data["table"]["rows"]} == {n["symbol"] for n in data["your_notes"]} == own
    assert data["opened"] and set(data["opened"]) <= own
    rejected = next(a for a in started.store.answers(1, START) if (a.contestant_id, a.step, a.status) == ("ai-value", "draft", "rejected"))
    assert any(p.startswith("T20: not on the list") for p in rejected.problems)


def borrowing(league, school, count, explain):
    """Puts the first `count` stocks on offer in the place of the first of the draft."""
    def answer(usual):
        data = json.loads(next(c[2] for c in reversed(league.ai.calls) if c[:2] == (school, "final")))
        taken = [s for s in data["may_borrow"]["stocks"]][:count]
        book = league.ai._book(school, data)
        picks = [{**p, "symbol": s} for p, s in zip(book["picks"], taken)] + book["picks"][len(taken):]
        said = {c["symbol"]: c["school"] for c in data["comments"]}
        named = taken if explain else [next(s for s in said if s not in taken)]
        return {
            "replies": [], "keep_draft": False, "picks": picks, "favourite": picks[-1]["symbol"],
            "changes": [{"symbol": s, "school": said[s], "why": "เห็นด้วย"} for s in named],
        }
    return answer


def test_a_stock_of_another_is_borrowed_after_the_debate_and_really_bought(started):
    started.ai.replace["value", "final"] = [borrowing(started, "value", 1, True)]
    started.at(START)
    offered = shown(started, "value", "final")["may_borrow"]
    assert offered["most"] == 3 and offered["already"] == [] and not lists_of(started)["ai-value"] & set(offered["stocks"])
    borrowed = offered["stocks"][0]
    assert started.ai.count("final", "value") == 1
    assert [p.hold for p in picks_of(started, "ai-value") if p.symbol == borrowed] == [False]
    started.at(date(2027, 1, 5), 8)
    assert borrowed in {h["symbol"] for h in started.service.contestant("ai-value")["holdings"]}
    # What it holds is its own next month
    started.at(FEBRUARY)
    assert borrowed in {r[0] for r in shown(started, "value", "draft")["table"]["rows"]}
    assert shown(started, "value", "final")["may_borrow"]["already"] == [borrowed]


@pytest.mark.parametrize("count, explain, most, said", [(1, True, 0, "at most 0"), (1, False, 3, "without naming in changes")])
def test_borrowing_too_much_or_without_a_comment_is_refused(league, count, explain, most, said):
    league.service = league.make(rules=replace(RULES, max_borrowed=most))
    league.service.start_season(practice=False)
    league.ai.replace["value", "final"] = [borrowing(league, "value", count, explain)] * 4
    league.at(START)
    assert statuses(league)["ai-value"] == "undebated"
    refused = [a for a in league.store.answers(1, START) if (a.contestant_id, a.step) == ("ai-value", "final")]
    assert any(said in p for p in refused[0].problems)


def test_lists_are_drafted_in_turns_and_share_only_a_few_names():
    everything = [f"S{i:02}" for i in range(60)]
    sectors = {s: f"sector {i % 10}" for i, s in enumerate(everything)}
    named = {"a": everything[:30], "b": everything[:30], "c": ["GONE", *everything[1:30]], "d": everything[30:]}
    lists = draft_lists(named, sectors, 5, RULES)
    assert lists == draft_lists(named, sectors, 5, RULES)
    for one, mine in lists.items():
        assert len(set(mine)) == len(mine) <= 15 and set(mine) <= set(named[one])
        assert max(sum(sectors[s] == x for s in mine) for x in sectors.values()) <= 4
        assert all(len(set(mine) & set(other)) <= 3 for name, other in lists.items() if name != one)
    assert lists["d"] == everything[30:45] and sum(map(len, lists.values())) >= 45


def test_borrowed_stocks_stay_borrowed_until_proposed():
    # B is taken over now, H was held all along, O was borrowed earlier, P too but is now on the own list
    assert borrowed_stocks({"O", "P"}, ["A", "B", "H", "O", "P"], own=["A", "P"], held=["H", "O", "P"]) == {"B", "O"}


def test_weights_above_a_limit_are_cut_and_nothing_else():
    book = [Pick("A", D("0.12"), ""), Pick("B", D("0.1"), ""), Pick("C", D("0.1"), ""), Pick("D", D("0.08"), ""), Pick("OLD", D("0.07"), "")]
    sectors = {"A": "x", "B": "x", "C": "x", "D": "x", "OLD": "y"}
    held = {"OLD": D("0.05")}
    cut = cut_to_limits(book, sectors, {"A", "B", "C", "D"}, RULES, held)
    assert violations(cut, sectors, {"A", "B", "C", "D"}, RULES, held) == []
    assert [p.symbol for p in cut] == [p.symbol for p in book] and cut[-1].weight == D("0.05")
    assert D("0.299") < sum(p.weight for p in cut[:4]) <= D("0.3")


def test_a_portfolio_wrong_only_in_its_weights_is_cut_after_the_last_try(started):
    too_heavy = lambda usual: {**usual, "picks": [{**p, "weight_pct": 20} for p in usual["picks"]]}
    started.ai.replace["value", "draft"] = [too_heavy] * 4
    started.at(START)
    assert statuses(started)["ai-value"] == "debated" and started.ai.count("draft", "value") == 4
    assert {p.weight for p in picks_of(started, "ai-value")} <= {D("0.0833"), D("0.1")}


def of_yesterday(league):
    league.research.written_on = lambda: date(2027, 1, 3)


def test_the_economy_is_brought_up_to_date_before_anybody_decides(started):
    of_yesterday(started)
    seen = []
    started.research.on_refresh = lambda: (seen.append(started.ai.count()), setattr(started.research, "written_on", None))
    assert started.at(START)["opened_round"] == 1
    assert (started.research.refreshes, seen) == (1, [0])
    started.at(date(2027, 1, 5), 8)
    assert started.research.refreshes == 1


def test_a_report_that_fails_is_tried_twice_then_the_round_goes_on_in_the_evening(started):
    of_yesterday(started)
    started.research.on_refresh = lambda: (_ for _ in ()).throw(ResearchUnavailableError("no report"))
    first = started.at(START, 8)
    assert (first["status"], started.ai.count()) == ("preparing", 0) and "เศรษฐกิจ" in first["waiting_for"]
    assert "รอคุณ" in started.at(START, 9)["waiting_for"] and started.ai.count() == 0
    assert started.at(START, 18)["opened_round"] == 1
    assert started.research.refreshes == 2


def test_after_a_long_refresh_the_next_run_goes_on(started):
    of_yesterday(started)
    def slow():
        started.now += timedelta(minutes=9)
        started.research.written_on = None
    started.research.on_refresh = slow
    assert started.at(START, 8)["status"] == "preparing"
    assert started.at(START, 8, 30)["opened_round"] == 1
    assert started.research.refreshes == 1


def test_answers_and_what_was_shown_can_never_be_changed(running):
    with sqlite3.connect(running.path) as conn:
        for table in ("arena_ai_answers", "arena_preparations"):
            for sql in (f"UPDATE {table} SET day = 'x'", f"DELETE FROM {table}"):
                with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                    conn.execute(sql)


def test_drafts_are_made_without_seeing_the_others(running):
    for school, task, sent, _ in running.ai.calls:
        if task in ("shortlist", "notes", "draft"):
            assert not any(f"เหตุผลของ {other}" in sent for other in SCHOOLS)
        if task == "final":
            assert all(f"ความเห็นของ {other}" in sent for other in SCHOOLS)


def test_the_same_facts_for_everybody_and_nothing_about_the_race(running):
    running.at(date(2027, 1, 5), 8)
    running.at(FEBRUARY)
    everything = "".join(c[2] for c in running.ai.calls)
    secrets = ("แซวจาก", "ลิง", "formula", "standings", '"place"', "gain_pct", "champion", "monkey", "ai-value")
    assert [word for word in secrets if word in everything] == []
    first = [json.loads(sent) for _, task, sent, _ in running.ai.calls if task == "shortlist"][:4]
    assert all(d["table"] == first[0]["table"] and d["economy"] == first[0]["economy"] for d in first)
    notes = {s: [sent for school, task, sent, _ in running.ai.calls[:20] if (school, task) == (s, "notes")] for s in SCHOOLS}
    facts = {s: sorted(json.dumps({**json.loads(n), "your_list": None}) for n in notes[s]) for s in SCHOOLS}
    assert all(facts[s] == facts["value"] for s in SCHOOLS)


def test_a_stock_that_left_the_list_may_be_held_but_not_bought_and_stays_private(running):
    running.at(date(2027, 1, 5), 8)
    gone = picks_of(running, "ai-value")[0].symbol
    running.stocks.without = {gone}
    keep = lambda usual: {**usual, "picks": [{**usual["picks"][0], "symbol": gone, "weight_pct": 5}, *usual["picks"][1:]], "favourite": gone}
    running.ai.replace["value", "draft"] = [keep]
    calls = len(running.ai.calls)
    running.at(FEBRUARY)
    pick = next(p for p in picks_of(running, "ai-value", 2) if p.symbol == gone)
    assert (pick.weight, pick.hold) == (D("0.05"), True)
    others_hold = {name for name in AI if gone in {p.symbol for p in picks_of(running, name)}}
    for school, task, sent, _ in running.ai.calls[calls:]:
        if f"ai-{school}" not in others_hold:
            seen = f'"{gone}"' in sent
            assert not seen, (school, task)
    assert gone in running.store.packets(1)[2].outside_pool[0].symbol
    running.at(date(2027, 2, 2), 8)
    assert [t for t in running.store.trades(1)["ai-value"] if t.symbol == gone and t.day == FEBRUARY][0].side == "sell"


def test_month_two_brings_back_why_a_stock_was_bought_and_what_it_did_since(running):
    running.at(date(2027, 1, 5), 8)
    old = {p.symbol: p.reason for p in picks_of(running, "ai-value")}
    symbol = next(iter(old))
    quoting = lambda usual: {**usual, "picks": [
        {**usual["picks"][0], "symbol": symbol, "reason": "ขึ้นมาแล้ว 26%", "cites": [
            {"name": "change_since_pct", "value": 26}, {"name": "beta", "value": 1.1},
        ]},
        *[p for p in usual["picks"][1:] if p["symbol"] != symbol],
    ], "favourite": symbol}
    running.ai.replace["value", "draft"] = [quoting]
    calls = len(running.ai.calls)
    running.at(FEBRUARY)
    for task in ("shortlist", "draft", "final"):
        told = {p["symbol"]: p for p in shown(running, "value", task)["your_portfolio"]}
        assert told.keys() == old.keys()
        # From the open of 4 January, 100, to the close of 29 January, 126
        assert all((p["bought_because"], p["decided_on"], p["change_since_pct"]) == (old[s], "2027-01-04", 26) for s, p in told.items())
    assert running.store.decisions(1) and running.ai.replace["value", "draft"] == []
    assert next(p for p in picks_of(running, "ai-value", 2) if p.symbol == symbol).reason == "ขึ้นมาแล้ว 26%"
    asked = [sent for school, task, sent, _ in running.ai.calls[calls:] if (school, task) == ("growth", "draft")]
    assert not any("เหตุผลของ value" in sent for sent in asked)


def test_results_to_come_and_headlines_stand_on_the_cards(started):
    ahead = {s.symbol for i, s in enumerate(STOCKS) if i % 2}
    started.stocks.earnings = {s.symbol: "2027-01-28" if s.symbol in ahead else "2027-01-02" for s in STOCKS}
    started.research.missing = {"T05"}
    started.at(START, 18)
    cards = {}
    for _, task, sent, _ in started.ai.calls:
        if task == "notes":
            cards.update({c["symbol"]: c for c in json.loads(sent)["cards"]})
    assert ahead & cards.keys() and cards.keys() - ahead and "T05" in cards
    assert all(c["next_earnings"] == ("2027-01-28" if s in ahead else NO_DATA) for s, c in cards.items())
    assert all(c["headlines"] == ([{"date": "2026-12-30", "title": f"{s} buys a maker of test goods"}] if s != "T05" else NO_DATA) for s, c in cards.items())
    table = shown(started, "value", "draft")["table"]
    assert table["columns"][-1] == "next_earnings" and all(row[-1] in ("2027-01-28", NO_DATA) for row in table["rows"])


def test_only_one_run_prepares_at_a_time(started):
    inner = {}
    def second_run(school, task):
        started.ai.on_call = lambda *_: None
        inner.update(started.make().run())
    started.ai.on_call = second_run
    assert started.at(START)["opened_round"] == 1
    assert (inner["status"], inner["opened_round"]) == ("preparing", None)
    assert started.ai.count() == 32


def test_data_source_that_fails_is_waited_for(started):
    started.research.down = True
    assert started.at(START, 8)["status"] == "preparing"
    assert started.ai.count("notes") == 0
    started.research.down = False
    started.research.missing = {"T05"}
    started.at(START, 18)
    card = next(c for _, t, sent, _ in started.ai.calls if t == "notes" for c in json.loads(sent)["cards"] if c["symbol"] == "T05")
    assert card["values"]["roic_pct"] == "ไม่มีข้อมูล" and "Screener" in card["warnings"][-1]


def test_an_answer_of_yesterday_is_not_used_today(started):
    started.ai.replace["growth", "draft"] = [AiUnavailableError("busy")]
    started.at(START, 8)
    asked = started.ai.count("shortlist")
    assert started.at(date(2027, 1, 5), 8)["opened_round"] == 1
    assert started.ai.count("shortlist") == asked + 4
    assert started.store.rounds(1)[0].fill_on == date(2027, 1, 5)


def test_a_note_that_passes_over_the_headlines_is_asked_for_again(started):
    silent = lambda usual: {**usual, "notes": [{**n, "news": " "} for n in usual["notes"]]}
    started.ai.replace["value", "notes"] = [silent]
    started.at(START)
    [wrong] = [a for a in started.store.answers(1, START) if a.status == "rejected"]
    assert wrong.step.startswith("notes") and all("no news" in p for p in wrong.problems)
    assert {n["news"] for n in shown(started, "value", "draft")["your_notes"]} == {"ซื้อกิจการเพิ่ม"}


def through_results(usual):
    return {**usual, "picks": [{**p, "reason": "ถือข้ามวันประกาศงบเพราะกำไรมั่นคง"} for p in usual["picks"]]}


def test_a_stock_held_through_its_results_needs_a_word_about_them(started):
    started.stocks.earnings = {s.symbol: "2027-01-28" for s in STOCKS[::2]} | {s.symbol: "2027-02-01" for s in STOCKS[1::2]}
    started.ai.replace = {(school, "draft"): [lambda usual: usual, through_results] for school in SCHOOLS}
    started.at(START)
    ahead = shown(started, "value", "draft")["results_before_held_until"]
    assert ahead and set(ahead.values()) == {"2027-01-28"}  # on 1 February it is sold at the open
    tries = [a for a in started.store.answers(1, START) if (a.contestant_id, a.step) == ("ai-value", "draft")]
    assert [a.status for a in tries] == ["rejected", "ok"]
    assert {p.split(":")[0] for p in tries[0].problems} == ahead.keys() & {p["symbol"] for p in tries[0].content["picks"]}


def test_a_stock_with_warnings_needs_a_word_about_them(started):
    chosen = [s.symbol for s in STOCKS[:20]]
    odd, near = chosen[::2], chosen[1::2]
    started.stocks.flags = {s: ("กำไรลดลง",) for s in odd} | {s: (FLAGS["earnings_soon"],) for s in near}
    told = lambda usual: {**usual, "picks": [{**p, "reason": "รับคำเตือนเรื่องกำไรได้เพราะเป็นรอบของสินค้า"} for p in usual["picks"]]}
    started.ai.replace = {(school, "draft"): [lambda usual: usual, told] for school in SCHOOLS}
    started.at(START)
    warned = shown(started, "value", "draft")["warnings"]
    assert warned and all("กำไรลดลง" in warned[s] for s in warned.keys() & set(odd))
    tries = [a for a in started.store.answers(1, START) if (a.contestant_id, a.step) == ("ai-value", "draft")]
    assert [a.status for a in tries] == ["rejected", "ok"]
    assert {p.split(":")[0] for p in tries[0].problems} == set(odd) & {p["symbol"] for p in tries[0].content["picks"]} != set()


def test_a_portfolio_is_not_lost_over_a_missing_word(started):
    started.stocks.earnings = {s.symbol: "2027-01-28" for s in STOCKS}
    broken = lambda usual: {**usual, "favourite": "NONE"}
    started.ai.replace["growth", "draft"] = [lambda usual: usual, broken, broken, broken]
    started.at(START)
    drafts = {c: [a for a in started.store.answers(1, START) if (a.contestant_id, a.step) == (c, "draft")] for c in AI}
    assert all([a.status for a in tries] == ["rejected"] * 3 + ["ok"] for tries in drafts.values())
    assert drafts["ai-growth"][-1].content == drafts["ai-growth"][0].content
    assert set(statuses(started).values()) == {"debated"}
