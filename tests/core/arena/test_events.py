"""What counts as an event, and what an answer may do. Prices and stocks are made up."""
from datetime import date
from decimal import Decimal as D

import pytest

from core.arena.events import (
    EARNINGS,
    MARKET,
    MOVE,
    Happening,
    Standing,
    broken_rules,
    is_known,
    market_event,
    monkey_answer,
    shrunk,
    turnover,
    unusual_move,
)
from core.arena.models import Bar, Change, Rules
from core.arena.rules import next_session

RULES = Rules()
DAYS = [date(2027, 1, 4)]
while len(DAYS) < 70:
    DAYS.append(next_session(DAYS[-1]))
LAST = DAYS[-1]


def prices(moves, start=100, splits=()):
    """Bars whose close follows the given returns; a split only changes how the price is written."""
    close, bars = D(start), {DAYS[0]: Bar(D(start), D(start))}
    for i, (day, move) in enumerate(zip(DAYS[1:], moves), 1):
        split = D(10) if i in splits else D(1)
        close = close * (1 + D(str(move))) / split
        bars[day] = Bar(close, close, split=split)
    return bars


FLAT = prices([0] * 69)


def wobble(last, size=0.01, **more):
    return prices([size if i % 2 else -size for i in range(68)] + [last], **more)


def test_a_move_counts_from_three_times_the_normal_distance():
    # Up and down 1% in turns is a normal distance of about 1%
    assert unusual_move("A", wobble(0.029), FLAT, LAST, RULES) is None
    found = unusual_move("A", wobble(-0.035), FLAT, LAST, RULES)
    assert (found.kind, found.symbol, found.day) == (MOVE, "A", LAST)
    assert round(found.facts["move_pct"], 2) == D("-3.5") and D("3.4") < found.facts["times_normal"] < D("3.6")


def test_a_move_together_with_the_index_is_none():
    assert unusual_move("A", wobble(-0.035), prices([0] * 68 + [-0.03]), LAST, RULES) is None


def test_a_split_and_a_dividend_are_no_moves():
    assert unusual_move("A", wobble(0.01, splits=(69,)), FLAT, LAST, RULES) is None
    bars = wobble(0)
    bars[LAST] = Bar(D(90), bars[DAYS[-2]].close - 10, dividend=D(10))
    assert unusual_move("A", bars, FLAT, LAST, RULES) is None


def test_a_stock_without_enough_history_or_with_a_gap_is_left_alone():
    bars = wobble(-0.2)
    assert unusual_move("A", {d: b for d, b in bars.items() if d >= DAYS[40]}, FLAT, LAST, RULES) is None
    assert unusual_move("A", {d: b for d, b in bars.items() if d != DAYS[-2]}, FLAT, LAST, RULES) is None


@pytest.mark.parametrize("index_move, before, now, expected", [
    (0.031, 20, 20, True), (-0.031, 20, 20, True), (0.03, 20, 20, False),
    (0, 29.9, 30, True), (0, 30, 45, False), (0, 45, 29, False),
])
def test_the_market_moves_hard_or_fear_crosses_its_line(index_move, before, now, expected):
    vix = {DAYS[-2]: Bar(None, D(str(before))), LAST: Bar(None, D(str(now)))}
    assert (market_event(prices([0] * 68 + [index_move]), vix, LAST, None, RULES) is not None) is expected


def test_one_storm_is_one_event():
    crash = prices([0] * 68 + [-0.05])
    assert market_event(crash, {}, LAST, DAYS[-10], RULES) is None  # 9 sessions after the last
    assert market_event(crash, {}, LAST, DAYS[-11], RULES) is not None


def test_a_report_and_the_jump_it_causes_are_one_event():
    report = Happening(EARNINGS, DAYS[10], "A")
    for day, known in ((9, False), (10, True), (11, True), (12, False)):
        move = Happening(MOVE, DAYS[day], "A")
        assert is_known(move, [report]) is known
        assert is_known(report, [move]) is known
    assert not is_known(Happening(MOVE, DAYS[11], "B"), [report])
    assert is_known(Happening(EARNINGS, DAYS[13], "A"), [report])  # the source moved the date
    assert not is_known(Happening(MARKET, DAYS[11]), [Happening(MARKET, DAYS[10])])


SECTORS = {"A": "Tech", "B": "Tech", "C": "Tech", "D": "Banks", "E": "Banks"}
NOW = Standing({"A": D("0.08"), "B": D("0.10"), "D": D("0.32")})  # half of it is cash


def change(symbol, to):
    return Change(symbol, NOW.weights.get(symbol, D(0)), D(str(to)))


def problems(*changes, now=NOW, left="0.25", buyable="ABCDE", allowed="ABCDE"):
    return broken_rules(changes, now, SECTORS, set(allowed), set(buyable), D(left), RULES)


def test_answers_within_the_rules_pass():
    assert problems() == problems(change("A", 0)) == problems(change("A", "0.10"), change("C", "0.05")) == []
    assert problems(change("D", "0.31")) == []  # still above the limit of a sector, but smaller than before


@pytest.mark.parametrize("changes, more, part", [
    ([("A", "0.11")], {}, "limit of one stock"),
    ([("E", "0.01")], {}, "Banks would be 33%"),
    ([("A", "0.09")], {"buyable": "B"}, "may only be reduced"),
    ([("C", "0.05")], {"allowed": "A"}, "not one of the stocks"),
    ([("A", "0.08")], {}, "leave it out"),
    ([("A", "0"), ("A", "0.01")], {}, "twice"),
    ([("D", "0.05")], {}, "at most 25%"),
    ([("A", "0.09")], {"now": Standing({"A": D("0.08"), "B": D("0.92")})}, "is free"),
    ([("A", "0.09")], {"now": Standing(NOW.weights, stopped=True)}, "is free"),
    ([("A", "0.09"), ("B", "0")], {"now": Standing(NOW.weights, stopped=True, sold_out=True)}, "is free"),
])
def test_answers_that_break_a_rule_say_which(changes, more, part):
    found = problems(*(change(s, to) for s, to in changes), **more)
    assert any(part in p for p in found), found


@pytest.mark.parametrize("changes, now, left", [
    ([("A", "0.5"), ("C", "0.4")], NOW, "0.25"),
    ([("D", "0"), ("C", "0.1")], NOW, "0.05"),
    ([("E", "0.1")], NOW, "0.25"),
    ([("A", "0.1"), ("B", "0.05"), ("C", "0.1")], Standing(NOW.weights, stopped=True), "0.25"),
])
def test_a_shrunk_answer_always_fits_and_keeps_its_direction(changes, now, left):
    changes = [change(s, to) for s, to in changes]
    fit = shrunk(changes, now, SECTORS, D(left), RULES)
    assert problems(*fit, now=now, left=left) == []
    asked = {c.symbol: c for c in changes}
    for c in fit:
        assert (c.to_weight > c.from_weight) == (asked[c.symbol].to_weight > c.from_weight)


def test_swapping_counts_once():
    assert turnover([change("B", 0), change("C", "0.1")]) == D("0.10")


def test_the_monkey_repeats_itself_with_the_same_seed_and_keeps_the_rules():
    done = set()
    for seed in range(300):
        for wide in (False, True):
            changes, why = monkey_answer(["A", "D"], wide, NOW, SECTORS, D("0.25"), seed, RULES)
            assert (changes, why) == monkey_answer(["A", "D"], wide, NOW, SECTORS, D("0.25"), seed, RULES)
            assert why and problems(*changes) == []
            assert wide or {c.symbol for c in changes} <= {"A", "D"}
            done.add((wide, tuple(c.to_weight > c.from_weight for c in changes)))
    assert {(True, ()), (True, (False, True)), (False, ()), (False, (True,)), (False, (False,))} <= done
