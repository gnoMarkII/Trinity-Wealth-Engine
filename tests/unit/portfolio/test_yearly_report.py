"""What each calendar year earned: every figure below can be worked out by hand."""
from datetime import date
from decimal import Decimal as D

import pytest

from tools.portfolio.domain.errors import LedgerNotPricedError
from tools.portfolio.domain.history_rebuild import PriceHistory
from tools.portfolio.domain.yearly_report import AssetProfit, build_yearly_report

FX = (("2025-01-01", D("30")),)


def _trade(day, action, units, price, symbol="AAA", currency="THB", fx="", realized="", net="", notes=""):
    return {
        "Transaction_ID": f"{symbol}-{day}-{action}", "Timestamp": f"{day}T12:00:00", "Symbol": symbol,
        "Action": action, "Units": units, "Price": price, "Currency": currency, "FX_Rate": fx,
        "Net_Amount": net, "Realized_PnL_THB": realized, "Related_Transaction_ID": "", "Notes": notes,
    }


def _series(*pairs):
    return tuple((day, D(price)) for day, price in pairs)


def _closes(*pairs):
    return PriceHistory("Stock", _series(*pairs))


def _flat_index(*days):
    return _series(*((day, "100") for day in days))


def _report(trades, prices, index, valued_on, fx=FX):
    return build_yearly_report(trades, prices, fx, index, date.fromisoformat(valued_on))


# A week in June 2025: 1,000 at work gains 10%, 1,100 more is added and all of it gains 10%,
# half is sold, and the other half doubles.
WEEK = [
    _trade("2025-06-02", "BUY", "100", "10"),
    _trade("2025-06-04", "BUY", "100", "11"),
    _trade("2025-06-05", "SELL", "100", "12.1", realized="160.00"),
]
WEEK_CLOSES = _closes(
    ("2025-06-02", "10"), ("2025-06-03", "11"), ("2025-06-04", "12.1"), ("2025-06-05", "12.1"), ("2025-06-06", "24.2")
)
WEEK_INDEX = _series(
    ("2025-06-02", "100"), ("2025-06-03", "110"), ("2025-06-04", "110"), ("2025-06-05", "110"), ("2025-06-06", "121")
)


@pytest.fixture(scope="module")
def week():
    (year,) = _report(WEEK, {"AAA": WEEK_CLOSES}, WEEK_INDEX, "2025-06-07").years
    return year


def test_money_added_and_taken_out_does_not_count_as_a_return(week):
    # 1.10 x 1.10 x 1.00 x 2.00
    assert week.portfolio_pct == D("142.00")
    assert [(p.day, p.portfolio_pct) for p in week.points] == [
        ("2025-06-02", D("0")), ("2025-06-03", D("10")), ("2025-06-04", D("21")),
        ("2025-06-05", D("21")), ("2025-06-06", D("142")),
    ]


def test_opening_value_purchases_and_profit_make_the_closing_value(week):
    assert (week.start_value, week.net_bought, week.profit, week.end_value) == (D("0"), D("890"), D("1530"), D("2420"))
    # 160 from the sale; the 100 units left cost 1,050 and are worth 2,420
    assert (week.realized, week.unrealized_change) == (D("160"), D("1370"))
    assert (week.measured_from, week.last_day) == ("2025-06-02", "2025-06-06")


def test_the_index_gets_the_same_money_on_the_same_days(week):
    # 1,000 buys 1/3 unit at 3,000 THB, 1,100 buys 1/3 at 3,300, 1,210 takes out 11/30:
    # 0.3 unit at 3,630 is 1,089, for 890 paid in
    assert week.index_profit == D("199.00")
    assert week.index_pct == D("21.00")


def test_a_first_year_has_no_opening_basket_and_starts_with_the_first_trade(week):
    assert week.held_pct is None
    assert [p.held_pct for p in week.points] == [None] * 5
    assert [(m.month, m.portfolio_pct, m.index_pct) for m in week.months] == [("2025-06", D("142.00"), D("21.00"))]


def test_a_dollar_index_moves_with_the_baht():
    fx = _series(("2025-06-02", "30"), ("2025-06-03", "33"))
    (year,) = _report(
        [_trade("2025-06-02", "BUY", "100", "10")], {"AAA": _closes(("2025-06-02", "10"))},
        _flat_index("2025-06-02", "2025-06-03"), "2025-06-04", fx,
    ).years
    assert (year.portfolio_pct, year.index_pct, year.index_profit) == (D("0"), D("10.00"), D("100.00"))


# ---------------------------------------------------------------- turn of the year

TURN = [_trade("2025-12-30", "BUY", "100", "10"), _trade("2025-12-31", "BUY", "100", "12")]
TURN_CLOSES = _closes(("2025-12-30", "10"), ("2025-12-31", "12"), ("2026-01-02", "15"))
TURN_INDEX = _flat_index("2025-12-30", "2025-12-31", "2026-01-02")


def test_the_last_day_of_the_year_belongs_to_the_old_year():
    new, old = _report(TURN, {"AAA": TURN_CLOSES}, TURN_INDEX, "2026-01-03").years

    assert (old.year, old.last_day, old.net_bought, old.profit, old.end_value) == (
        2025, "2025-12-31", D("2200"), D("200"), D("2400"),
    )
    assert (new.year, new.measured_from, new.start_value, new.net_bought, new.profit) == (
        2026, "2025-12-31", D("2400"), D("0"), D("600"),
    )
    assert (new.portfolio_pct, new.held_pct) == (D("25.00"), D("25.00"))
    assert [p.day for p in new.points] == ["2026-01-01", "2026-01-02"]


@pytest.mark.parametrize("valued_on", ["2026-01-01", "2026-01-02"])
def test_a_new_year_waits_for_its_first_close(valued_on):
    # Exchange rates move on 1 January, but no market does
    fx = _series(("2025-12-30", "30"), ("2025-12-31", "30"), ("2026-01-01", "31"))
    years = _report(TURN, {"AAA": TURN_CLOSES}, TURN_INDEX, valued_on, fx).years
    assert [y.year for y in years] == [2025]


def test_a_night_run_does_not_use_the_day_that_is_still_trading():
    (year,) = _report(WEEK, {"AAA": WEEK_CLOSES}, WEEK_INDEX, "2025-06-06").years
    assert (year.last_day, year.portfolio_pct) == ("2025-06-05", D("21.00"))


def test_the_opening_basket_left_alone_ignores_what_was_traded_later():
    trades = [
        _trade("2025-12-30", "BUY", "100", "10"),
        _trade("2026-01-05", "SELL", "100", "11", realized="100.00"),
        _trade("2026-01-05", "BUY", "50", "20", symbol="BBB"),
    ]
    prices = {
        "AAA": _closes(("2025-12-30", "10"), ("2026-01-05", "11"), ("2026-01-06", "16")),
        "BBB": _closes(("2026-01-05", "20"), ("2026-01-06", "10")),
    }
    new, _ = _report(trades, prices, _flat_index("2025-12-30", "2026-01-06"), "2026-01-07").years

    assert new.held_pct == D("60.00")
    # Bought before selling on the same day: 2,000 at work on the 5th earns 100, then 1,000 halves
    assert new.portfolio_pct == ((1 + D("100") / D("2000")) * D("0.5") * 100 - 100).quantize(D("0.01"))
    assert new.assets == (AssetProfit("AAA", D("100.00")), AssetProfit("BBB", D("-500.00")))


def test_a_year_without_holdings_or_trades_is_left_out():
    trades = [
        _trade("2023-03-01", "BUY", "100", "10"), _trade("2023-03-02", "SELL", "100", "12", realized="200.00"),
        _trade("2025-03-03", "BUY", "100", "20"),
    ]
    prices = {"AAA": _closes(("2023-03-01", "10"), ("2023-03-02", "12"), ("2025-03-03", "20"), ("2025-03-04", "22"))}
    years = _report(
        trades, prices, _flat_index("2023-03-01", "2025-03-04"), "2025-03-05", _series(("2023-01-01", "30"))
    ).years

    assert [(y.year, y.profit, y.measured_from) for y in years] == [
        (2025, D("200"), "2025-03-03"), (2023, D("200"), "2023-03-01"),
    ]


# ---------------------------------------------------------------- by asset


def test_profit_by_asset_includes_what_was_sold_and_dollar_moves():
    trades = [
        _trade("2025-06-02", "BUY", "100", "10"),
        _trade("2025-06-02", "BUY", "2", "50", symbol="USD1", currency="USD", fx="30"),
        _trade("2025-06-03", "SELL", "100", "9", realized="-100.00"),
    ]
    prices = {
        "AAA": _closes(("2025-06-02", "10"), ("2025-06-03", "9")),
        "USD1": _closes(("2025-06-02", "50"), ("2025-06-03", "55")),
    }
    fx = _series(("2025-06-02", "30"), ("2025-06-03", "32"))
    (year,) = _report(trades, prices, _flat_index("2025-06-02"), "2025-06-04", fx).years

    # 2 x 55 x 32 = 3,520 for 3,000 paid
    assert year.assets == (AssetProfit("USD1", D("520.00")), AssetProfit("AAA", D("-100.00")))
    assert year.profit == D("420")


def test_costs_of_trading_lower_the_profit():
    trades = [
        _trade("2025-06-02", "BUY", "100", "10", net="1010"),
        _trade("2025-06-03", "SELL", "100", "11", net="1090", realized="80.00"),
    ]
    prices = {"AAA": _closes(("2025-06-02", "10"), ("2025-06-03", "11"))}
    (year,) = _report(trades, prices, _flat_index("2025-06-02"), "2025-06-04").years
    assert (year.profit, year.net_bought, year.end_value) == (D("80"), D("-80"), D("0"))
    assert year.assets == (AssetProfit("AAA", D("80.00")),)


def test_refuses_when_profits_by_asset_miss_the_total():
    wrong = [*WEEK[:2], {**WEEK[2], "Realized_PnL_THB": "260.00"}]
    with pytest.raises(LedgerNotPricedError, match="AAA") as caught:
        _report(wrong, {"AAA": WEEK_CLOSES}, WEEK_INDEX, "2025-06-07")
    assert (caught.value.reason, caught.value.symbols) == ("totals", ("AAA",))


def test_an_index_that_could_not_have_paid_the_sales_is_not_compared():
    trades = [
        _trade("2025-06-02", "BUY", "100", "10"), _trade("2025-06-03", "SELL", "60", "100", realized="5400.00"),
    ]
    prices = {"AAA": _closes(("2025-06-02", "10"), ("2025-06-03", "100"))}
    (year,) = _report(trades, prices, _flat_index("2025-06-02"), "2025-06-04").years
    assert (year.index_profit, year.index_pct) == (None, D("0"))


def test_names_trades_whose_date_is_a_best_guess():
    guess = {**WEEK[0], "Notes": "WealthX | วันที่ซื้อเป็นค่าประมาณ"}
    (year,) = _report([guess, *WEEK[1:]], {"AAA": WEEK_CLOSES}, WEEK_INDEX, "2025-06-07").years
    assert year.estimated_trades == ("AAA",)


# ---------------------------------------------------------------- every day


def test_daily_profit_carries_the_date_of_the_morning_after():
    daily = _report(WEEK, {"AAA": WEEK_CLOSES}, WEEK_INDEX, "2025-06-07").daily
    assert [(d.date, d.unrealized, d.realized) for d in daily] == [
        ("2025-06-03", D("0"), D("0")), ("2025-06-04", D("100"), D("0")), ("2025-06-05", D("320"), D("0")),
        ("2025-06-06", D("160"), D("160")), ("2025-06-07", D("1370"), D("160")),
    ]


@pytest.mark.parametrize("trades, valued_on", [
    ([], "2025-06-07"),
    (WEEK[:1], "2025-06-02"),  # bought today, no close yet
])
def test_nothing_to_report_before_the_first_close(trades, valued_on):
    report = _report(trades, {"AAA": WEEK_CLOSES}, WEEK_INDEX, valued_on)
    assert (report.years, report.daily, report.late_navs) == ((), (), ())


def test_names_the_funds_still_held_that_count_at_an_older_nav():
    def fund(*days):
        return PriceHistory("Fund", _series(*((day, "10") for day in days)))

    prices = {
        "LATE": fund("2025-06-02", "2025-06-04"),
        "LATER": fund("2025-06-02", "2025-06-03", "2025-06-07"),  # the last one is of a day not valued yet
        "ON-TIME": fund("2025-06-02", "2025-06-06"),
        "SOLD": fund("2025-06-02", "2025-06-04"),
        "STOCK": _closes(("2025-06-02", "10")),  # its market may have been closed since
    }
    trades = [_trade("2025-06-02", "BUY", "1", "10", symbol=symbol) for symbol in prices]
    trades.append(_trade("2025-06-05", "SELL", "1", "10", symbol="SOLD", realized="0.00"))
    report = _report(trades, prices, WEEK_INDEX, "2025-06-07")
    assert [(late.symbol, late.day) for late in report.late_navs] == [("LATE", "2025-06-04"), ("LATER", "2025-06-03")]
