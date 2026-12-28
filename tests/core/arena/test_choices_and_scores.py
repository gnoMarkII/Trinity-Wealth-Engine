from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal as D

import pytest

from core.arena import scoring
from core.arena.models import CONTESTANTS, Pick, Rules, Stock
from core.arena.pickers import build_pool, choose, formula_picks, monkey_picks, random_books
from core.arena.rules import entry_day, fill_day, first_month, must_not_buy, round_day, sessions_between, violations
from core.market_calendar import BANGKOK_TZ

RULES = Rules(random_books=50)


def stocks(count=120, sectors=8):
    return [
        Stock(f"T{i:03}", f"Test {i}", f"Sector {i % sectors}", {"quality": i + 1, "value": count - i},
              tuple(r for r, ok in (("quality", i < 60), ("value", i >= 60)) if ok))
        for i in range(count)
    ]


def thai(*parts):
    return datetime(*parts, tzinfo=BANGKOK_TZ)


def test_rules_survive_being_stored():
    assert Rules.from_dict(Rules().to_dict()) == Rules()


def test_pool_is_the_best_forty_of_every_recipe():
    pool = build_pool(stocks(), RULES)
    assert len(pool) == 80
    assert {s.symbol for s in pool} == {f"T{i:03}" for i in (*range(40), *range(80, 120))}


def test_formula_takes_the_best_with_three_of_a_sector():
    crowded = [Stock(f"T{i:03}", "", "Same" if i < 10 else f"S{i % 5}", {"quality": i + 1}, ("quality",)) for i in range(40)]
    picks = formula_picks(crowded, "quality", RULES)
    assert [p.symbol for p in picks] == ["T000", "T001", "T002", *(f"T{i:03}" for i in range(10, 19))]


def test_formula_with_too_few_stocks_keeps_the_rest_in_cash():
    picks = formula_picks(stocks()[:5], "quality", RULES)
    assert [p.weight for p in picks] == [D("0.083333")] * 5


@pytest.mark.parametrize("contestant", [c for c in CONTESTANTS if c.kind in ("formula", "monkey")], ids=lambda c: c.id)
def test_every_contestant_keeps_the_rules(contestant):
    everything = stocks()
    pool = build_pool(everything, RULES)
    for seed in range(20):
        picks = choose(contestant, everything, pool, seed, RULES)
        assert len(picks) == 12 and all(p.reason for p in picks)
        assert violations(picks, {s.symbol: s.sector for s in everything}, [s.symbol for s in everything], RULES) == []


def test_benchmarks_hold_the_index_or_the_whole_list():
    pool = build_pool(stocks(), RULES)
    by_id = {c.id: choose(c, stocks(), pool, 1, RULES) for c in CONTESTANTS if c.is_benchmark}
    assert by_id["spy"] == (Pick("SPY", D(1)),)
    assert len(by_id["equal-weight"]) == 80 and sum(p.weight for p in by_id["equal-weight"]) <= 1


def test_draws_repeat_with_the_seed_whatever_the_order_of_the_list():
    everything = stocks()
    assert monkey_picks(everything, 7, RULES) == monkey_picks(everything[::-1], 7, RULES)
    assert monkey_picks(everything, 7, RULES) != monkey_picks(everything, 8, RULES)
    books = random_books(everything, 7, RULES)
    assert books == random_books(everything[::-1], 7, RULES)
    sector = {s.symbol: s.sector for s in everything}
    assert all(len(b) == 12 and max(Counter(sector[s] for s in b).values()) <= 3 for b in books)


def test_violations_name_what_is_wrong():
    picks = [Pick("A", D("0.2")), Pick("B", D("0.2")), Pick("X", D("0.7"))]
    found = " | ".join(violations(picks, {"A": "Tech", "B": "Tech"}, ["A", "B"], RULES))
    assert all(part in found for part in ("X: not on the list", "A: above the limit of one stock", "110.0%, more than"))
    crowded = [Pick(s, D("0.1")) for s in "ABCD"]
    assert "A: Tech adds up to 40.0%" in violations(crowded, dict.fromkeys("ABCD", "Tech"), "ABCD", RULES)[0]


def test_what_is_held_may_stay_above_a_limit_but_not_grow():
    held = {"A": D("0.13"), "OLD": D("0.05")}
    sectors = {"A": "Tech", "OLD": "Banks"}
    assert violations([Pick("A", D("0.13")), Pick("OLD", D("0.05"))], sectors, ["A"], RULES, held) == []
    assert len(violations([Pick("A", D("0.14")), Pick("OLD", D("0.06"))], sectors, ["A"], RULES, held)) == 2
    assert set(must_not_buy([Pick("A", D("0.13")), Pick("OLD", D("0.05"))], sectors, ["A"], RULES)) == {"A", "OLD"}


def test_only_benchmarks_get_the_whole_list_without_choosing():
    with pytest.raises(ValueError):
        choose(CONTESTANTS[0], stocks(), stocks(), 1, RULES)


def test_orders_fill_at_the_first_open_after_them():
    assert fill_day(thai(2027, 2, 1, 19, 59)) == date(2027, 2, 1)
    assert fill_day(thai(2027, 2, 1, 21, 30)) == date(2027, 2, 2)  # 09:30 in New York
    assert fill_day(thai(2027, 7, 1, 20, 29)) == date(2027, 7, 1)  # 09:29, summer time
    assert fill_day(thai(2027, 7, 1, 20, 30)) == date(2027, 7, 2)
    assert fill_day(thai(2027, 2, 6, 12, 0)) == date(2027, 2, 8)  # Saturday


def test_orders_can_be_made_at_any_time_and_fill_at_an_open_still_to_come():
    moment = thai(2026, 12, 20, 0, 0)
    while moment < thai(2027, 12, 20, 0, 0):
        assert entry_day(moment) >= fill_day(moment)
        assert round_day(moment) >= entry_day(moment)
        moment += timedelta(minutes=30)
    assert entry_day(thai(2027, 2, 1, 1, 0)) == entry_day(thai(2027, 2, 1, 19, 59)) == date(2027, 2, 1)
    assert entry_day(thai(2027, 2, 1, 20, 0)) == date(2027, 2, 2)
    assert entry_day(thai(2027, 1, 1, 12, 0)) == date(2027, 1, 4)  # New Year
    assert (round_day(thai(2027, 2, 1, 18, 59)), round_day(thai(2027, 2, 1, 19, 0))) == (date(2027, 2, 1), date(2027, 2, 2))


@pytest.mark.parametrize("now, practice, real", [
    ((2026, 12, 27, 12, 0), "2026-12", "2027-01"),
    ((2027, 1, 9, 12, 0), "2027-01", "2027-01"),  # 14 sessions from Monday on
    ((2027, 1, 15, 12, 0), "2027-01", "2027-01"),  # 10
    ((2027, 1, 15, 19, 0), "2027-01", "2027-02"),  # 9
])
def test_a_season_that_counts_does_not_begin_with_a_stump_of_a_month(now, practice, real):
    assert (first_month(thai(*now), True, RULES), first_month(thai(*now), False, RULES)) == (practice, real)


def test_sessions_between_skips_weekends_and_holidays():
    assert sessions_between(date(2026, 12, 24), date(2026, 12, 28)) == 1


def test_gains_of_each_round_start_from_the_close_before():
    days = [(date(2027, 1, 4), D(110)), (date(2027, 1, 29), D(120)), (date(2027, 2, 1), D(108)), (date(2027, 2, 2), D(132))]
    assert scoring.round_gains(days, [date(2027, 1, 4), date(2027, 2, 1), date(2027, 3, 1)], D(100)) == [D(20), D(10)]


def test_scores():
    assert scoring.worst_fall([D(110), D(88), D(120)], D(100)) == D(-20)
    assert scoring.worst_fall([D(101)], D(100)) == 0
    assert scoring.percentile(D(3), [D(1), D(2), D(3), D(4)]) == D(50)
    assert scoring.percentile(D(3), []) is None
    assert scoring.champion({"a": D(1), "b": D(2)}) == "b"
    assert scoring.champion({"a": D(2), "b": D(2)}) is None
    assert scoring.places({"a": D(1), "b": D(3), "c": D(3)}) == {"a": 3, "b": 1, "c": 1}


def test_rounds_against_a_rival_and_who_is_below_the_monkey():
    assert scoring.record([D(1), D(2), D(3)], [D(0), D(2), D(4)]) == (1, 1, 1)
    assert scoring.below({"monkey": D(1), "a": D(0), "b": D(1), "c": D(2)}, "monkey") == {"a"}
