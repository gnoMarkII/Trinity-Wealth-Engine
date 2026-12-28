from datetime import date, timedelta
from decimal import Decimal as D

import pytest

from core.arena.ledger import replay
from core.arena.models import Bar, Pick, Rebalance, Rules, Session
from core.arena.review import beta, contributions, daily_returns, foresight, grown, opening_weights, origin

DAY = date(2027, 1, 4)


def sessions(**prices):
    """`prices` maps a stock to (open, close) or a Bar for every day; None is a day without a price."""
    count = len(next(iter(prices.values())))
    return [
        Session(DAY + timedelta(days=i), {s: b if isinstance(b, Bar) else Bar(*map(D, b)) for s, days in prices.items() if (b := days[i])})
        for i in range(count)
    ]


def test_growth_counts_dividends_and_splits_and_jumps_over_missing_days():
    days = sessions(A=[(100, 110), Bar(D(55), D(55), dividend=D(1), split=D(2)), None, (60, 60)])
    # 110 becomes two shares of 55 that pay 1 each, and those go to 60
    assert grown("A", days) == pytest.approx((D(110) / 100 * D(112) / 110 * D(60) / 55 - 1) * 100)
    assert grown("B", days) is None
    assert grown("A", days[2:]) is None and grown("A", []) is None


def test_the_points_of_all_stocks_add_up_to_the_gain_of_the_portfolio():
    days = sessions(
        A=[(100, 104), Bar(D(103), D(108), dividend=D(2)), (107, 101), (100, 99)],
        B=[(50, 49), (48, 47), (47, 52), (53, 55)],
        C=[(10, 10), (10, 11), (11, 12), (12, 14)],
    )
    orders = [
        Rebalance(DAY, (Pick("A", D("0.5")), Pick("B", D("0.4")))),
        Rebalance(DAY + timedelta(days=2), (Pick("B", D("0.3")), Pick("C", D("0.6")))),
    ]
    before, after = (replay(orders, days[:n], Rules(), drawdown_rule=False) for n in (2, 4))
    worth = before.days[-1].value
    points = contributions(before, after, worth)
    assert set(points) == {"A", "B", "C"}
    assert sum(points.values()) == pytest.approx((after.days[-1].value / worth - 1) * 100)
    first = contributions(replay(orders, [], Rules(), drawdown_rule=False), before, Rules().start_cash)
    assert sum(first.values()) == pytest.approx((worth / Rules().start_cash - 1) * 100)
    assert first["A"] > D("4.9")  # the dividend belongs to the stock that paid it


def test_opening_weights_are_taken_at_the_open():
    days = sessions(A=[(100, 200)])
    book = replay([Rebalance(DAY, (Pick("A", D("0.5")),))], days, Rules(cost_rate=D(0)), drawdown_rule=False)
    assert opening_weights(book, days[0]) == {"cash": D("0.5"), "A": D("0.5")}


def test_the_distance_is_split_into_sectors_stocks_and_the_rest():
    sectors = {"T1": "Tech", "T2": "Tech", "E1": "Energy", "E2": "Energy"}
    returns = {"T1": D(10), "T2": D(10), "E1": D(0), "E2": D(0)}
    everyone = {"cash": D(0), **{s: D("0.25") for s in sectors}}
    # Only Tech, whose stocks all did the same: a choice of sector
    found = origin({"cash": D(0), "T1": D(1)}, everyone, returns, sectors, D("4.8"))
    assert (found.sectors, found.stocks, found.other) == (D(5), D(0), pytest.approx(D("-0.2")))
    # The same sectors, better stocks
    found = origin({"T1": D("0.5"), "E1": D("0.5")}, everyone, {**returns, "T2": D(0)}, sectors, D("2.5"))
    assert (found.sectors, found.stocks, found.other) == (D(0), D("2.5"), D(0))
    # A sector nobody else has, and cash
    found = origin({"X": D("0.5"), "cash": D("0.5")}, everyone, {**returns, "X": D(20)}, sectors, D(5))
    assert (found.sectors, found.stocks, found.other) == (D(5), D(0), D(0))


def test_beta_needs_a_month_of_days():
    market = [D("0.01") * (-1) ** i for i in range(20)]
    assert beta([2 * m for m in market], market) == D(2)
    assert beta(market[:19], market[:19]) is None
    assert beta(market, [D(0)] * 20) is None
    assert daily_returns([D(110), D(99)], D(100)) == [D("0.1"), D("-0.1")]


def test_foresight_is_one_when_the_best_rank_did_best():
    ranks = {"A": 1, "B": 2, "C": 3, "D": 4}
    assert foresight(ranks, {"A": D(9), "B": D(5), "C": D(1), "E": D(0)}) == 1
    assert foresight(ranks, {"A": D(1), "B": D(5), "C": D(9)}) == -1
    assert foresight(ranks, {"A": D(1)}) is None
