"""The house formula: what it buys, keeps and sells. All stocks are made up."""
from dataclasses import replace
from decimal import Decimal as D

import pytest

from core.arena.models import Rules, Stock
from core.arena.our_formula import Facts, buy_checks, may_buy, our_picks, why_sell
from core.arena.rules import violations

RULES = Rules()
AT_THE_BAR = Facts(D(70), D(50), D("0.1"), D(5), D(1), ())
EVEN = D("0.083333")


def stock(symbol, sector):
    return Stock(symbol, "", sector, {}, ())


POOL = [stock(f"T{i:02}", f"S{i % 6}") for i in range(20)]
SECTORS = {s.symbol: s.sector for s in POOL} | {"OUT": "S9"}
FACTS = {s.symbol: replace(AT_THE_BAR, quality=D(99 - i)) for i, s in enumerate(POOL)}


def choose(facts=FACTS, held={}, pool=POOL, sectors=SECTORS, **more):
    picks = our_picks(pool, facts, held, sectors, RULES, **more)
    assert violations(picks, sectors, {s.symbol for s in pool}, RULES, held) == []
    return {p.symbol: p for p in picks}


@pytest.mark.parametrize("change", [
    {"quality": D("69.99")}, {"value": D("49.99")}, {"dividend_years": D(4)}, {"dividend_yield": D(0)}, {"net_income": D(0)},
    {"odd_profit": ("กำไรลดลง",)},
    *({name: None} for name in ("quality", "value", "dividend_years", "dividend_yield", "net_income")),
], ids=str)
def test_buys_only_what_is_known_to_pass_every_bar(change):
    assert may_buy(AT_THE_BAR, RULES)
    assert not may_buy(replace(AT_THE_BAR, **change), RULES)
    assert not may_buy(None, RULES)
    assert sum(not c.passed for c in buy_checks(replace(AT_THE_BAR, **change), RULES)) == 1


@pytest.mark.parametrize("change, sold", [
    ({"quality": D(60), "value": D(30), "dividend_years": D(1)}, False),  # may no longer be bought, but stays
    ({"quality": D("59.99")}, True), ({"value": D("29.99")}, True), ({"dividend_years": D(0)}, True),
    ({"dividend_yield": D(0)}, True), ({"net_income": D(-1)}, True), ({"odd_profit": ("กำไรลดลง",)}, True),
    *(({name: None}, False) for name in ("quality", "value", "dividend_years", "dividend_yield", "net_income")),
], ids=str)
def test_sells_only_what_is_known_to_have_failed(change, sold):
    assert bool(why_sell(replace(AT_THE_BAR, **change), RULES)) is sold
    assert why_sell(None, RULES) == []


def test_says_every_rule_that_was_broken_once():
    failed = Facts(D("59.99"), D(0), D(0), D(0), D(-1), ("ขาดทุน", "กำไรลดลง"))
    assert why_sell(failed, RULES) == [
        "Quality เหลือ 59.99 ต่ำกว่า 60", "Value เหลือ 0 ต่ำกว่า 30", "ไม่จ่ายปันผลแล้ว", "ขาดทุน", "งบมีป้ายเตือน: กำไรลดลง",
    ]
    assert why_sell(replace(AT_THE_BAR, dividend_years=D(0)), RULES) == ["ปันผลหยุดโต"]


def test_takes_the_best_twelve_with_three_of_a_sector():
    crowded = [stock(f"T{i:02}", "Same" if i < 8 else f"S{i % 4}") for i in range(20)]
    picks = choose(pool=crowded, sectors={s.symbol: s.sector for s in crowded})
    assert list(picks) == ["T00", "T01", "T02", *(f"T{i:02}" for i in range(8, 17))]
    assert {p.weight for p in picks.values()} == {EVEN}


def test_quality_and_value_count_the_same_and_ties_go_by_symbol():
    facts = {"T03": replace(AT_THE_BAR, quality=D(80), value=D(90)), "T02": replace(AT_THE_BAR, quality=D(90), value=D(80)),
             "T01": replace(AT_THE_BAR, quality=D(95), value=D(74))}
    assert list(choose(facts)) == ["T02", "T03", "T01"]


def test_too_few_that_qualify_leave_cash():
    picks = choose({s: FACTS[s] for s in ("T00", "T01", "T02")})
    assert [p.weight for p in picks.values()] == [EVEN] * 3
    assert choose({}) == {}


def test_what_is_held_stays_untouched_though_better_ones_exist():
    held = {f"T{i:02}": D("0.08") for i in range(8, 20)}
    picks = choose(held=held)
    assert picks.keys() == held.keys()
    assert all(p.untouched and p.hold and p.weight == D("0.08") for p in picks.values())


def test_money_of_what_was_sold_goes_to_the_best_that_is_not_held():
    held = {f"T{i:02}": D("0.09") for i in range(1, 12)} | {"T19": D("0.01")}
    picks = choose({**FACTS, "T19": replace(AT_THE_BAR, value=D(10))}, held)
    assert "T19" not in picks
    assert (picks["T00"].weight, picks["T00"].untouched) == (D("0.01"), False)  # 1 - 11 x 9%


def test_a_winner_is_cut_to_the_limit_of_one_stock():
    picks = choose(held={"T00": D("0.13"), "T01": D("0.10")})
    assert (picks["T00"].weight, picks["T00"].untouched, picks["T00"].hold) == (D("0.10"), False, True)
    assert picks["T01"].untouched


def test_a_held_stock_that_left_the_list_or_has_no_data_stays_but_is_never_bought():
    picks = choose(held={"OUT": D("0.05")}, refill=True)
    assert (picks["OUT"].weight, picks["OUT"].untouched) == (D("0.05"), True)
    assert "ไม่มีข้อมูลใหม่" in picks["OUT"].reason


def test_after_the_loss_limit_what_is_still_sound_is_bought_back_up():
    held = {f"T{i:02}": D("0.04") for i in range(12)}
    picks = choose(held=held, refill=True)
    assert picks.keys() == held.keys()
    assert all(p.weight == EVEN and not p.untouched and not p.hold for p in picks.values())


def test_a_sector_that_grew_by_a_change_of_sector_is_never_bought_above_its_limit():
    sectors = SECTORS | dict.fromkeys(("T00", "T01", "T02", "T03"), "Same")
    pool = [replace(s, sector=sectors[s.symbol]) for s in POOL]
    picks = choose(held=dict.fromkeys(("T00", "T01", "T02", "T03"), D("0.04")), pool=pool, sectors=sectors, refill=True)
    assert sum(p.weight for s, p in picks.items() if sectors[s] == "Same") <= D("0.30")


def test_facts_survive_being_stored():
    for facts in (AT_THE_BAR, Facts(None, D("1.5"), None, D(0), D("-2"), ("กำไรลดลง", "ขาดทุน"))):
        assert Facts.from_dict(facts.to_dict()) == facts
