"""Every expected figure here is worked out by hand in the comment beside it."""
from datetime import date, datetime, timezone
from decimal import Decimal as D

import pytest

from core.arena.ledger import halted, replay
from core.arena.models import Adjustment, Bar, Change, Correction, Pick, Rebalance, Rules, Session, Settlement

RULES = Rules(start_cash=D(1000), cost_rate=D("0.01"))
FREE = Rules(start_cash=D(1000), cost_rate=D(0))
DAYS = [date(2027, 3, d) for d in (1, 2, 3, 4, 5, 8, 9, 10, 11, 12)]


def bar(open_, close, dividend=0, split=1):
    return Bar(None if open_ is None else D(str(open_)), D(str(close)), D(str(dividend)), D(str(split)))


def sessions(*days):
    return [Session(day, bars) for day, bars in zip(DAYS, days)]


def order(day=0, **weights):
    return Rebalance(DAYS[day], tuple(Pick(s, D(str(w))) for s, w in weights.items()))


def run(orders, days, rules=FREE, drawdown_rule=True, **more):
    return replay(orders, sessions(*days), rules, drawdown_rule=drawdown_rule, **more)


def shares(book):
    return {h.symbol: h.shares for h in book.holdings}


def test_buys_at_the_open_and_is_valued_at_the_close():
    book = run([order(A=0.5)], [{"A": bar(10, 12)}])
    assert shares(book) == {"A": D(50)}  # 1000 x 50% / 10
    assert (book.cash, book.days[0].value) == (D(500), D(1100))  # 500 + 50 x 12


def test_costs_come_out_of_the_money_spent_and_cash_never_goes_below_zero():
    book = run([order(A=1)], [{"A": bar(10, 10)}], RULES)
    assert shares(book) == {"A": D("99.009900")}  # 1000 / 1.01 / 10, rounded down
    assert book.costs == D("9.9009900")
    assert D(0) <= book.cash < D("0.0001")


def test_a_new_round_pays_only_for_what_changes():
    days = [{"A": bar(10, 10), "B": bar(10, 10)}] * 2
    book = run([order(0, A=0.4, B=0.4), order(1, A=0.4, B=0.2)], days, RULES)
    # Day 1 buys 40 of each and pays 4 + 4. Day 2 is worth 992: A should be 396.8, B 198.4.
    second = [(t.symbol, t.side, t.shares, t.cost) for t in book.trades if t.day == DAYS[1]]
    assert second == [("A", "sell", D("0.32"), D("0.032")), ("B", "sell", D("20.16"), D("2.016"))]


def test_a_stock_left_out_of_the_new_round_is_sold_whole():
    days = [{"A": bar(3, 3), "B": bar(10, 10)}, {"A": bar(3, 3), "B": bar(10, 10)}]
    book = run([order(0, A=0.5), order(1, B=0.5)], days)
    assert set(shares(book)) == {"B"}


def test_dividend_is_paid_in_cash_to_overnight_shares_only():
    book = run([order(A=0.5)], [{"A": bar(10, 10, dividend=1)}, {"A": bar(9, 9, dividend=1)}])
    assert book.dividends == D(50)  # nothing on the day it was bought, then 50 shares x 1
    assert (book.cash, book.days[1].value) == (D(550), D(1000))  # 550 + 50 x 9


def test_split_changes_the_shares_and_not_the_value():
    book = run([order(A=0.5)], [{"A": bar(100, 100)}, {"A": bar(10, 10, split=10)}])
    assert shares(book) == {"A": D(50)}
    assert [d.value for d in book.days] == [D(1000), D(1000)]


def test_split_and_dividend_on_one_day_pays_the_new_shares():
    book = run([order(A=0.5)], [{"A": bar(100, 100)}, {"A": bar(49, 49, dividend=1, split=2)}])
    assert shares(book) == {"A": D(10)}
    assert (book.dividends, book.days[1].value) == (D(10), D(1000))  # 500 + 10 + 10 x 49


def test_reverse_split_keeps_the_value():
    book = run([order(A=0.5)], [{"A": bar(1, 1)}, {"A": bar(10, 10, split="0.1")}])
    assert shares(book) == {"A": D(50)}
    assert book.days[1].value == D(1000)


def test_late_dividend_goes_to_the_shares_held_on_its_day():
    days = [{"A": bar(10, 10), "B": bar(10, 10)}] * 3
    late = Correction("A", DAYS[1], "dividend", D(1), booked_on=DAYS[2])
    book = run([order(0, A=0.5), order(2, B=0.5)], days, corrections=[late])
    assert [d.value for d in book.days] == [D(1000), D(1000), D(1050)]


def test_late_split_multiplies_the_shares_held_on_its_day():
    days = [{"A": bar(100, 100)}, {"A": bar(50, 50)}, {"A": bar(50, 50)}]
    late = Correction("A", DAYS[1], "split", D(2), booked_on=DAYS[2])
    book = run([order(A=0.1)], days, corrections=[late])
    assert [d.value for d in book.days] == [D(1000), D(950), D(1000)]


def test_order_without_an_open_waits_and_keeps_its_cash():
    days = [{"A": bar(10, 10), "B": bar(None, 20)}, {"A": bar(10, 10), "B": bar(25, 25)}]
    book = run([order(A=0.5, B=0.5)], days[:1])
    assert (shares(book), book.waiting, book.cash) == ({"A": D(50)}, ("B",), D(500))
    book = run([order(A=0.5, B=0.5)], days)
    assert (shares(book), book.waiting) == ({"A": D(50), "B": D(20)}, ())


def test_buy_that_never_gets_a_price_is_given_up():
    book = run([order(A=0.5, B=0.5)], [{"A": bar(10, 10)}] * 5)
    assert (book.waiting, book.cash) == ((), D(500))


def test_missing_price_keeps_the_last_one_until_it_is_settled():
    days = [{"A": bar(10, 11)}] + [{}] * 6
    book = run([order(A=0.5)], days)
    assert book.days[-1].value == D(1050)
    assert halted([book], FREE)["A"].missing == 6
    assert not halted([run([order(A=0.5)], days[:5])], FREE)  # four days is only a warning
    settled = Settlement("A", D(12), "made-up notice", datetime(2027, 3, 8, tzinfo=timezone.utc), DAYS[6])
    book = run([order(A=0.5)], days, settlements=[settled])
    assert (shares(book), book.cash) == ({}, D(1100))
    assert (book.trades[-1].reason, book.trades[-1].day, book.costs) == ("settlement", DAYS[6], 0)


def test_settlement_can_be_worth_nothing():
    settled = Settlement("A", D(0), "made-up notice", datetime(2027, 3, 1, tzinfo=timezone.utc), DAYS[1])
    book = run([order(A=0.1)], [{"A": bar(10, 10)}, {}], settlements=[settled])
    assert book.days[-1].value == D(900)


def test_first_level_sells_half_at_the_next_open_and_only_once():
    prices = [bar(100, 100), bar(84, 84), bar(80, 80), bar(80, 80)]
    book = run([order(A=1)], [{"A": p} for p in prices])
    sales = [(t.day, t.reason, t.shares, t.price) for t in book.trades if t.side == "sell"]
    assert sales == [(DAYS[2], "drawdown", D(5), D(80))]
    assert book.stop_level == D("0.15")


def test_second_level_counts_from_the_same_peak():
    prices = [bar(100, 100), bar(84, 84), bar(84, 60), bar(60, 60)]
    book = run([order(A=1)], [{"A": p} for p in prices])
    # 5 sold at 84, then 420 + 5 x 60 = 720 is 28% below 1000
    assert [(t.shares, t.price) for t in book.trades if t.side == "sell"] == [(D(5), D(84)), (D(5), D(60))]
    assert (book.cash, book.stop_level) == (D(720), D("0.25"))


def test_both_levels_in_one_day_sell_everything():
    book = run([order(A=1)], [{"A": bar(100, 100)}, {"A": bar(70, 70)}, {"A": bar(70, 70)}])
    assert (shares(book), book.cash) == ({}, D(700))


def test_new_round_cancels_the_sale_and_starts_a_new_peak():
    prices = [bar(100, 100), bar(80, 80), bar(80, 80), bar(70, 70), bar(70, 70)]
    book = run([order(0, A=1), order(2, A=1)], [{"A": p} for p in prices])
    # From 800 to 700 is 12.5%; from the old peak it would be 30%
    assert (shares(book), book.stop_level) == ({"A": D(10)}, None)


def test_peak_is_kept_when_the_rule_did_not_fire():
    prices = [bar(100, 100), bar(90, 90), bar(90, 90), bar(84, 84), bar(84, 84)]
    book = run([order(0, A=1), order(2, A=1)], [{"A": p} for p in prices])
    assert book.stop_level == D("0.15")


def test_benchmarks_do_not_follow_the_drawdown_rule():
    book = run([order(A=1)], [{"A": bar(100, 100)}, {"A": bar(50, 50)}, {"A": bar(50, 50)}], drawdown_rule=False)
    assert shares(book) == {"A": D(10)}


def test_order_for_a_closed_day_fills_at_the_next_session():
    later = Rebalance(date(2027, 3, 6), (Pick("A", D("0.5")),))
    book = run([later], [{"A": bar(10, 10)}] * 6)
    assert [t.day for t in book.trades] == [date(2027, 3, 8)]


def test_longer_history_never_changes_booked_days():
    prices = [bar(100, 100), bar(84, 84), bar(84, 60, dividend=2), bar(30, 30, split=2), bar(31, 33)]
    whole = run([order(A=0.9)], [{"A": p} for p in prices], RULES)
    for n in range(1, len(prices)):
        part = run([order(A=0.9)], [{"A": p} for p in prices[:n]], RULES)
        assert part.days == whole.days[:n]
        assert part.trades == tuple(t for t in whole.trades if t.day <= DAYS[n - 1])


@pytest.mark.parametrize("cost", ["0", "0.001", "0.01"])
def test_money_is_neither_made_nor_lost_by_trading(cost):
    rules = Rules(start_cash=D(1000), cost_rate=D(cost))
    days = [{"A": bar(7, 7), "B": bar(13, 13)}] * 3
    book = run([order(0, A=0.7, B=0.3), order(1, A=0.1, B=0.9), order(2, B=0.5)], days, rules)
    assert book.days[-1].value + book.costs == D(1000)


def test_late_split_of_a_stock_without_a_price_keeps_its_value():
    late = Correction("A", DAYS[1], "split", D(2), booked_on=DAYS[2])
    book = run([order(A=0.1)], [{"A": bar(100, 100)}, {}, {}], corrections=[late])
    assert [d.value for d in book.days] == [D(1000)] * 3


def test_a_round_that_keeps_the_portfolio_trades_nothing():
    days = [{"A": bar(100 + n, 100 + n)} for n in range(4)]
    kept = run([order(0, A=0.5), Rebalance(DAYS[2], (), keep=True)], days)
    assert (len(kept.trades), kept.holdings[0].shares) == (1, D(5))
    assert run([order(0, A=0.5), Rebalance(DAYS[2], ())], days).holdings == ()  # no picks means cash


def test_keeping_starts_the_peak_again_after_the_loss_limit():
    days = [{"A": bar(p, p)} for p in (100, 80, 80, 80, 80)]
    assert run([order(0, A=1)], days).stop_level == D("0.15")
    book = run([order(0, A=1), Rebalance(DAYS[3], (), keep=True)], days)
    assert book.stop_level is None and len(book.trades) == 2


def test_a_stock_marked_hold_is_never_bought():
    days = [{"A": bar(100, 100)}, {"A": bar(50, 50)}]
    hold = lambda weight: Rebalance(DAYS[1], (Pick("A", D(weight), hold=True),))
    assert len(run([order(0, A=0.1), hold("0.10")], days).trades) == 1  # a normal order would buy after the fall
    assert [t.side for t in run([order(0, A=0.1), hold("0.01")], days).trades] == ["buy", "sell"]


# --- answers to events ------------------------------------------------------------------------------


def adjust(day, **changes):
    return Adjustment(DAYS[day], tuple(Change(s, D(str(a)), D(str(b))) for s, (a, b) in changes.items()))


def test_an_answer_trades_only_the_stocks_it_names():
    days = [{"A": bar(10, 10), "B": bar(10, 20)}, {"A": bar(10, 10), "B": bar(20, 20)}]
    book = run([order(A=0.4, B=0.4)], days, adjustments=[adjust(1, A=(0.4, 0))])
    # B has doubled to 57% of the portfolio and stays; 40 A at 10 are sold
    assert [(t.symbol, t.side, t.reason, t.shares) for t in book.trades[2:]] == [("A", "sell", "event", D(40))]
    assert shares(book) == {"B": D(40)}


@pytest.mark.parametrize("opened, change, left", [
    (4, (0.4, 0.3), 40),  # to sell a part, but the open is already below the new weight: nothing is bought
    (20, (0.4, 0.5), 40),  # to buy more, but the open is already above it: nothing is sold
])
def test_an_answer_never_turns_into_its_opposite_at_the_open(opened, change, left):
    book = run([order(A=0.4)], [{"A": bar(10, 10)}, {"A": bar(opened, opened)}], adjustments=[adjust(1, A=change)])
    assert shares(book) == {"A": D(left)}


def test_two_answers_for_the_same_open_count_as_one():
    days = [{"A": bar(10, 10)}] * 2
    first, second = adjust(1, A=(0.4, 0.2)), adjust(1, A=(0.2, 0.3))
    assert shares(run([order(A=0.4)], days, adjustments=[first, second])) == {"A": D(30)}
    back = adjust(1, A=(0.2, 0.4))
    assert len(run([order(A=0.4)], days, adjustments=[first, back]).trades) == 1


def test_a_new_round_replaces_an_answer_for_the_same_open():
    days = [{"A": bar(10, 10)}] * 2
    book = run([order(0, A=0.4), order(1, A=0.4)], days, adjustments=[adjust(1, A=(0.4, 0))])
    assert shares(book) == {"A": D(40)}


def test_after_the_loss_limit_only_what_is_sold_can_be_spent():
    # 100 A fall to 8.4: 840, 16% below the start, so half is sold at the next open and 420 is cash
    days = [{"A": bar(10, 8.4), "B": bar(10, 10)}, {"A": bar(8.4, 8.4), "B": bar(10, 10)}, {"A": bar(8.4, 8.4), "B": bar(10, 10)}]
    only_buys = run([order(A=1)], days, adjustments=[adjust(2, B=(0, 0.3))])
    assert shares(only_buys) == {"A": D(50)}
    swap = run([order(A=1)], days, adjustments=[adjust(2, A=(0.5, 0.4), B=(0, 0.3))])
    # A goes to 336, which is 40 shares; the 84 it brings buy 8.4 B and not the 252 that were asked for
    assert shares(swap) == {"A": D(40), "B": D("8.399999")}  # rounded down


def test_an_answer_given_before_the_loss_limit_fired_buys_nothing_afterwards():
    days = [{"A": bar(10, 8.4), "B": bar(10, 10)}, {"A": bar(8.4, 8.4), "B": bar(10, 10)}]
    assert shares(run([order(A=1)], days, adjustments=[adjust(1, B=(0, 0.3))])) == {"A": D(50)}
    sold_out = [{"A": bar(10, 7), "B": bar(10, 10)}, {"A": bar(7, 7), "B": bar(10, 10)}]
    assert shares(run([order(A=1)], sold_out, adjustments=[adjust(1, B=(0, 0.3))])) == {}


def test_what_the_loss_limit_will_sell_is_known_before_the_open():
    book = run([order(A=1)], [{"A": bar(10, 8.4)}])
    assert book.selling == {"A": D("0.5")}


def test_an_untouched_stock_keeps_its_shares_wherever_it_opens():
    days = [{"A": bar(100, 100), "B": bar(100, 100)}, {"A": bar(130, 130), "B": bar(80, 80)}]
    still = lambda s: Pick(s, D("0.4"), hold=True, untouched=True)
    first = order(0, A=0.4, B=0.4)
    book = run([first, Rebalance(DAYS[1], (still("A"), still("B")))], days)
    assert (shares(book), len(book.trades)) == ({"A": D(4), "B": D(4)}, 2)
    assert shares(run([first, Rebalance(DAYS[1], (still("A"),))], days)) == {"A": D(4)}  # B is not in the order
