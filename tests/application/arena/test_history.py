"""Looking back at decisions: what was seen, thought, rejected, traded and gained at the time."""
from collections import Counter
from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import json

import pytest

from application.arena.ports import Report
from core.arena.our_formula import Facts
from tests.application.arena.fake_ai import cites
from tests.application.arena.league import FACTS, RULES, START

TUE, WED, THU = (date(2027, 1, d) for d in (5, 6, 7))
FEBRUARY = date(2027, 2, 1)


def trail(league, contestant="ai-value", number=1, season=1):
    return league.service.decision_trail(season, number, contestant)


def stock(league, symbol, contestant="ai-value"):
    return league.service.stock_trail(1, contestant, symbol)["rounds"]


def symbols(rows):
    return [r["symbol"] for r in rows]


def test_a_round_is_told_from_the_list_to_the_portfolio(running):
    told = trail(running)
    assert (told["status"], told["held"], told["result"], told["trades"], told["rejected"]) == ("debated", [], None, [], [])
    assert [(n["name"], n["value"]) for n in told["economy"]["numbers"]][-1] == ("gold_usd_oz", D("17.4")) and told["lacking"] == []
    assert len(told["proposed"]) == 25 and symbols(told["listed"]) == running.store.preparation(1, START, "lists")["lists"]["ai-value"]
    assert {n["symbol"] for n in told["notes"] if n["listed"]} == set(symbols(told["listed"]))
    assert {(n["good"], n["bad"], n["view"]) for n in told["notes"]} == {("good", "bad", "maybe")}
    assert {(n["moat"]["size"], n["moat"]["sources"][0]) for n in told["notes"]} == {("narrow", "brand")}
    assert symbols(told["picks"]) == symbols(told["draft"]["picks"])
    assert all(p["reason"] == "เหตุผลของ value" and [(c["name"], float(c["value"])) for c in p["cites"]] == [("roic_pct", 10), ("beta", 1.1)] for p in told["picks"])
    assert {c["contestant"] for c in told["debate"]["said"]} == {"ai-value"}
    assert {c["contestant"] for c in told["debate"]["heard"]} == {"ai-growth", "ai-quality", "ai-macro"}


def test_only_the_data_that_was_really_opened_counts_as_seen(running):
    opened = [n["symbol"] for n in trail(running)["notes"] if n["opened"]]
    asked = next(s for school, task, s, _ in running.ai.calls if (school, task) == ("value", "draft"))
    assert len(opened) == running.service._rules.topics  # it asked for all of them
    assert {s for s in opened if s in asked} and all(
        (f'"{s}": {{"valuation.base_target_usd"' in asked) == (s in opened)
        for s in symbols(trail(running)["listed"])
    )
    for symbol in symbols(trail(running)["notes"]):
        [seen] = stock(running, symbol)
        assert seen["data"]["full"] and {v["name"]: v["value"] for v in seen["data"]["values"]}["roic_pct"] == 10
        assert bool(seen["data"]["topics"]) == (symbol in opened)


def test_answers_that_did_not_count_are_kept_with_their_faults(league):
    def heavy(usual):
        return {**usual, "picks": [{**p, "weight_pct": 20} for p in usual["picks"]]}

    league.ai.replace["value", "draft"] = [heavy]
    league.service.start_season(practice=False)
    league.at(START)
    [wrong] = trail(league)["rejected"]
    assert (wrong["step"], wrong["attempt"], wrong["gave_up"]) == ("draft", 1, False)
    assert wrong["problems"] and wrong["lines"][0].endswith("20%: เหตุผลของ value")
    assert trail(league, "ai-growth")["rejected"] == []


def test_a_stock_of_the_table_that_nobody_proposed(league):
    league.service = league.make(rules=replace(RULES, shortlist=11, pool_per_recipe=30))
    league.service.start_season(practice=False)
    league.at(START)
    noted = {*symbols(trail(league)["notes"])}
    pool = {s.symbol for s in league.store.packets(1)[1].pool}
    [seen] = stock(league, min(pool - noted))
    assert (seen["data"]["full"], seen["proposed"], seen["note"], seen["pick"]) == (False, False, None, None)


def test_what_the_debate_changed_is_told_for_the_stock(league):
    def swap(usual):
        [gone, *rest] = league.last
        return {"replies": [], "keep_draft": False, "picks": rest, "favourite": rest[0]["symbol"],
                "changes": [{"school": "growth", "symbol": gone["symbol"], "why": "หนี้สูงกว่าที่คิด"}]}

    real = league.ai._draft
    def draft(school, data):
        answer = real(school, data)
        if school == "value":
            # The favourite is debated for sure, so growth has said something about it
            league.last = sorted(answer["picks"], key=lambda p: p["symbol"] != answer["favourite"])
        return answer
    league.ai._draft = draft
    league.ai.replace["value", "final"] = [swap]
    league.service.start_season(practice=False)
    league.at(START)
    gone = league.last[0]["symbol"]
    [seen] = stock(league, gone)
    assert (seen["draft"]["weight_pct"], seen["pick"]) == (8, None)
    assert (seen["move"]["from_pct"], seen["move"]["to_pct"]) == (8, 0)
    assert [(b["contestant"], b["why"]) for b in seen["because"]] == [("ai-growth", "หนี้สูงกว่าที่คิด")]
    assert len(seen["comments"]) == 4


def test_a_sale_after_an_event_and_the_next_round(running):
    running.at(TUE, 8)
    symbol = trail(running)["picks"][0]["symbol"]
    running.research.published[symbol] = [Report(TUE, D("1.10"), D("1.00"))]
    sale = {"changes": [{"symbol": symbol, "to_weight_pct": 0, "why": "เหตุผลที่ซื้อหมดไปแล้ว", "cites": cites()}], "why": "ขายหลังงบ"}
    wrong = {**sale, "changes": [{**sale["changes"][0], "to_weight_pct": 90}]}
    running.ai.replace["value", "event"] = [wrong, sale]
    other = next(s for s in symbols(trail(running, "monkey")["picks"]) if s not in symbols(trail(running)["picks"]))
    running.research.published[other] = [Report(TUE, D("1.10"), D("1.00"))]
    running.at(WED, 8)
    running.at(THU, 8)
    [event] = trail(running)["events"]
    seen = event["seen"]
    asked = next(json.loads(s) for school, task, s, _ in running.ai.calls if (school, task) == ("value", "event"))
    assert_seen_as_sent(seen, asked)
    [about, *others] = seen["stocks"]
    assert about["symbol"] == symbol and about["data"]["full"] and about["headlines"] == [{"day": "2027-01-05", "title": f"{symbol} in the news"}]
    assert about["weight_pct"] == event["answer"]["changes"][0]["from_pct"] and seen["economy"] is None
    assert others and all((s["data"], s["headlines"]) == (None, []) for s in others)
    assert [s["symbol"] for e in stock(running, symbol)[0]["events"] for s in e["seen"]["stocks"]] == [symbol]
    assert (event["answer"]["status"], event["answer"]["why"]) == ("changed", "ขายหลังงบ")
    assert symbols(event["happenings"]) == [symbol]
    assert [r["step"] for r in event["rejected"]] == ["event-1"] and trail(running)["rejected"] == []
    assert trail(running)["result"]["finished"] is False and trail(running)["result"]["events_pts"] is not None

    assert running.at(FEBRUARY)["opened_round"] == 2
    running.at(date(2027, 2, 2), 8)
    first, second = trail(running), trail(running, number=2)
    assert first["result"]["finished"] and second["events"] == []
    assert symbol not in symbols(second["held"]) and len(second["held"]) == len(first["picks"]) - 1
    january, february = stock(running, symbol)
    assert [(t["side"], t["why"]) for t in january["trades"]] == [("buy", "rebalance"), ("sell", "event")]
    assert len(january["events"]) == 1 and february["events"] == [] and february["held_pct"] is None


def assert_seen_as_sent(seen, sent):
    """What is shown against the very words the AI got."""
    held = {s["symbol"]: (float(s["weight_pct"]), float(s["since_round_pct"])) for s in seen["stocks"] if s["weight_pct"] is not None}
    assert held == {p["symbol"]: (p["weight_pct"], p["change_since_round_pct"]) for p in sent["your_portfolio"]}
    rules = sent["rules"]
    assert (seen["cash_pct"], seen["may_change_pct"], seen["answers_left"]) == (
        pytest.approx(D(str(rules["cash_pct"])), abs=D("0.01")), rules["most_change_pct"], rules["answers_left_with_this_one"],
    )


def test_news_for_everybody_shows_the_economy_and_a_line_of_every_stock(running):
    running.at(TUE, 8)
    running.service.announce("ธนาคารใหญ่ล้ม", "รายละเอียดสมมติ", "")
    first = trail(running)["picks"][0]["symbol"]
    running.ai.replace["value", "event"] = [
        {"changes": [{"symbol": first, "to_weight_pct": 2, "why": "ลดความเสี่ยง", "cites": cites()}], "why": "ระวังตัว"},
    ]
    running.at(WED, 8)
    running.service.announce("ข่าวที่สองของเดือน", "รายละเอียดสมมติ", "")
    running.at(THU, 8)
    running.at(date(2027, 1, 14), 8)
    events = trail(running)["events"]
    sent = [json.loads(s) for school, task, s, _ in running.ai.calls if (school, task) == ("value", "event")]
    assert len(events) == len(sent) == 2
    for event, asked in zip(events, sent):
        seen = event["seen"]
        assert_seen_as_sent(seen, asked)
        assert "vix" in [n["name"] for n in seen["economy"]["numbers"]]
        columns, rows = asked["your_list"]["columns"], asked["your_list"]["rows"]
        lines = {s["symbol"]: {v["name"]: v["value"] or v["note"] for v in s["data"]["values"]} for s in seen["stocks"]}
        assert lines.keys() == {row[0] for row in rows} and not any(s["data"]["full"] for s in seen["stocks"])
        for row in rows:
            line = dict(zip(columns, row))
            assert line["roic_pct"] == float(lines[row[0]]["roic_pct"]) and lines[row[0]].keys() < line.keys()


def test_the_instructions_are_those_of_the_season(running):
    told = trail(running)["instructions"]
    assert told["model"] == "model-a"
    assert [(p["name"], p["text"]) for p in told["parts"]] == [
        ("common", "about common"), ("school", "about value"), ("draft", "about draft"), ("event", "about event"),
    ]
    assert trail(running, "ai-growth")["instructions"]["parts"][1]["text"] == "about growth"
    assert trail(running, "monkey")["instructions"] is None


def test_the_past_does_not_change_with_the_data(running):
    before = trail(running), stock(running, "T05"), trail(running, "formula-ours")
    running.stocks.facts = {s: Facts(D(1), D(1), D(0), D(0), D(-1), ("ขาดทุน",)) for s in FACTS}
    running.stocks.refresh()
    running.research.roic = D(-50)
    assert (trail(running), stock(running, "T05"), trail(running, "formula-ours")) == before


def test_the_formula_shows_every_bar_and_why_it_sold(running):
    told = trail(running, "formula-ours")["formula"]
    by = {s["symbol"]: s for s in told["stocks"]}
    picks = set(symbols(trail(running, "formula-ours")["picks"]))
    assert told["looked_at"] == len(by) and {s for s, row in by.items() if row["outcome"] == "bought"} == picks
    for row in by.values():
        passed = all(c["passed"] for c in row["checks"])
        assert passed == (row["outcome"] != "failed")
    assert Counter(r["outcome"] for r in by.values())["no_room"] > 0

    gone = sorted(picks)[0]
    running.stocks.facts[gone] = Facts(D(59), D(80), D(2), D(10), D(1), ())
    running.at(TUE, 8)
    running.at(FEBRUARY)
    january, february = stock(running, gone, "formula-ours")
    assert (january["formula"]["outcome"], february["formula"]["outcome"]) == ("bought", "sold")
    assert february["formula"]["why_sold"] == "Quality เหลือ 59 ต่ำกว่า 60"
    assert february["data"] is None


def test_the_monkey_has_a_seed_and_nothing_else(running):
    told = trail(running, "monkey")
    assert told["seed"] is not None and len(told["picks"]) == 12
    assert (told["economy"], told["notes"], told["draft"], told["debate"], told["formula"]) == (None, [], None, None, None)


def test_a_silent_ai_keeps_what_it_held(running):
    running.at(TUE, 8)
    running.at(date(2027, 1, 29), 8)
    running.ai.down = {"value"}
    for hour, minute in ((8, 0), (19, 0), (19, 30), (19, 50)):
        running.at(FEBRUARY, hour, minute)
    told = trail(running, number=2)
    assert (told["status"], told["picks"], told["draft"], told["debate"]) == ("kept", [], None, None)
    assert told["held"] and told["rejected"] and all(r["gave_up"] for r in told["rejected"])


def test_older_seasons_stay_open_and_what_is_not_there_is_not_found(running):
    running.service.stop_season()
    running.service.start_season(practice=True)
    seasons = running.service.history()["seasons"]
    assert [(s["id"], s["practice"], len(s["rounds"])) for s in seasons] == [(2, True, 0), (1, False, 1)]
    assert [c["id"] for c in seasons[1]["contestants"]][-1] == "monkey"
    assert trail(running)["season_id"] == 1 and trail(running)["picks"]
    for missing in ({"season": 3}, {"number": 2}, {"contestant": "spy"}, {"contestant": "nobody"}, {"season": 2}):
        with pytest.raises(LookupError):
            trail(running, **missing)
    with pytest.raises(LookupError):
        running.service.stock_trail(1, "ai-value", "NOPE")
