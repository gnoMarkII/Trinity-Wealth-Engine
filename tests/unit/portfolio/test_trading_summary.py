"""How purchases turned out and how long things were held, worked out by hand."""
from decimal import Decimal as D

from tools.portfolio.domain.trading_summary import BuyResult, Trade, TradeBook


def _trade(day, units, paid, symbol="AAA"):
    """A sale has a negative ``paid``."""
    return Trade(day, symbol, D(units), D(paid), D("0"), False)


def _book(*trades, **prices):
    return TradeBook(trades, lambda symbol: D(prices[symbol]))


TWO_BUYS = (
    _trade("2025-01-01", "10", "100"), _trade("2025-12-01", "10", "200"),
    _trade("2026-01-01", "15", "-450"),  # 30 each: all of the first purchase and half of the second
)


def test_a_sale_takes_the_oldest_units_first_and_the_rest_counts_at_todays_price():
    book = _book(*TWO_BUYS, AAA="8")
    in_2025 = book.summary("2024-12-31", "2025-12-31", ["AAA"])
    # 10 sold for 300; 5 sold for 150 and 5 worth 40
    assert in_2025.best_buys == (BuyResult("AAA", "2025-01-01", D("100.00"), D("200.00"), D("200.00"), False),)
    assert in_2025.worst_buys == (BuyResult("AAA", "2025-12-01", D("200.00"), D("-10.00"), D("-5.00"), True),)


def test_days_until_a_sale_count_in_the_period_of_the_sale():
    book = _book(*TWO_BUYS, AAA="8")
    before = book.summary("2024-12-31", "2025-12-31", ["AAA"])
    assert (before.sells, before.sold_after_days, before.sold_after_min, before.sold_after_max) == (0, None, None, None)
    after = book.summary("2025-12-31", "2026-06-01", ["AAA"])
    # 100 THB for 365 days and 100 THB for 31 days
    assert (after.sells, after.sold_after_days, after.sold_after_min, after.sold_after_max) == (1, 198, 31, 365)
    assert (after.buys, after.bought, after.sold, after.best_buys) == (0, D("0.00"), D("450.00"), ())


def test_an_asset_bought_back_does_not_count_the_time_without_it():
    book = _book(
        _trade("2025-01-01", "1", "10"), _trade("2025-01-11", "1", "-12"), _trade("2025-03-01", "1", "10"),
        _trade("2025-01-05", "1", "10", "BBB"), AAA="10", BBB="10",
    )
    summary = book.summary("2024-12-31", "2025-03-06", ["BBB", "AAA"])
    assert [(a.symbol, a.buys, a.sells, a.days_held, a.held) for a in summary.assets] == [
        ("AAA", 2, 1, 15, True), ("BBB", 1, 0, 60, True),
    ]
    earlier = book.summary("2024-12-31", "2025-02-01", ["AAA"]).assets[0]
    assert (earlier.days_held, earlier.held) == (10, False)


def test_units_bought_and_sold_on_one_day_find_each_other_in_any_order():
    book = _book(_trade("2025-01-01", "1", "-12"), _trade("2025-01-01", "1", "10"))
    summary = book.summary("2024-12-31", "2025-01-01", ["AAA"])
    assert (summary.best_buys[0].profit, summary.sold_after_days, summary.assets[0].held) == (D("2.00"), 0, False)


def test_at_most_three_purchases_a_side_and_none_that_broke_even():
    trades = [_trade(f"2025-01-0{n}", "1", str(paid)) for n, paid in enumerate((5, 6, 8, 9, 10, 20, 40), 1)]
    summary = _book(*trades, AAA="10").summary("2024-12-31", "2025-02-01", ["AAA"])
    assert [b.pct for b in summary.best_buys] == [D("100.00"), D("66.67"), D("25.00")]
    assert [b.pct for b in summary.worst_buys] == [D("-75.00"), D("-50.00")]
