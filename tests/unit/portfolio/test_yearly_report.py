"""What each period earned: every figure below can be worked out by hand."""
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import pytest

from tools.portfolio.domain.errors import LedgerNotPricedError
from tools.portfolio.domain.history_rebuild import PriceHistory
from tools.portfolio.domain.yearly_report import AssetProfit, YearlyReport, build_yearly_report, closes_needed_until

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


def _report(trades, prices, index, valued_on, fx=FX, cash=None):
    return build_yearly_report(trades, prices, fx, index, date.fromisoformat(valued_on), cash)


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


def test_each_day_has_its_profit_and_its_value(week):
    # The sale of the 5th turns 160 of the profit into cash, which is not on record here
    assert [(p.profit, p.value) for p in week.points] == [
        (D("0"), D("1000")), (D("100"), D("1100")), (D("320"), D("2420")), (D("320"), D("1210")), (D("1530"), D("2420")),
    ]


def test_known_cash_adds_to_the_value_of_a_day_and_to_nothing_else(week):
    cash = {"2025-06-04": D("0"), "2025-06-05": D("1210")}
    report = _report(WEEK, {"AAA": WEEK_CLOSES}, WEEK_INDEX, "2025-06-07", cash=cash)
    (year,) = report.years
    assert [p.value for p in year.points] == [D("1000"), D("1100"), D("2420"), D("2420"), D("3630")]
    assert replace(year, points=()) == replace(week, points=())
    assert [replace(p, value=D("0")) for p in year.points] == [replace(p, value=D("0")) for p in week.points]
    assert report.cash_from == "2025-06-05"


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


# ---------------------------------------------------------------- the last 30 days and the whole time


def test_the_last_30_days_start_from_the_closes_before_them():
    trades = [_trade("2025-04-01", "BUY", "100", "10"), _trade("2025-05-08", "SELL", "50", "21", realized="550.00")]
    closes = _closes(("2025-04-01", "10"), ("2025-05-07", "20"), ("2025-05-08", "21"), ("2025-06-06", "30"))
    index = _series(("2025-04-01", "100"), ("2025-05-07", "200"), ("2025-06-06", "220"))
    recent = _report(trades, {"AAA": closes}, index, "2025-06-07").recent

    assert (recent.measured_from, recent.last_day, recent.points[0].day) == ("2025-05-07", "2025-06-06", "2025-05-08")
    # 100 units at 20 to begin with; 50 are left at 30, and the sale of the others brought in 1,050
    assert (recent.start_value, recent.net_bought, recent.profit, recent.end_value) == (D("2000"), D("-1050"), D("550"), D("1500"))
    assert (recent.realized, recent.unrealized_change) == (D("550"), D("0"))
    assert (recent.portfolio_pct, recent.held_pct, recent.index_pct) == (D("50.00"), D("50.00"), D("10.00"))
    # 1/3 unit at 6,000, less 1,050 taken out at 6,000, is 0.1583 unit at 6,600
    assert recent.index_profit == D("95.00")
    assert (recent.points[0].profit, recent.points[-1].profit) == (D("100"), D("550"))


@pytest.mark.parametrize("first_trade, given", [("2025-05-07", True), ("2025-05-08", False)])
def test_a_portfolio_younger_than_30_days_has_no_last_30_days(first_trade, given):
    closes = _closes((first_trade, "10"), ("2025-06-06", "11"))
    report = _report([_trade(first_trade, "BUY", "100", "10")], {"AAA": closes}, _flat_index(first_trade), "2025-06-07")
    assert (report.recent is not None, len(report.years)) == (given, 1)


def test_the_whole_time_adds_up_the_years():
    report = _report(TURN, {"AAA": TURN_CLOSES}, TURN_INDEX, "2026-01-03")
    whole = report.since_start
    assert (whole.measured_from, whole.last_day, whole.start_value, whole.held_pct) == ("2025-12-30", "2026-01-02", D("0"), None)
    assert whole.profit == sum(y.profit for y in report.years) == whole.points[-1].profit == D("800")
    # 1 + 200/2,200 in the old year, then 1.25 in the new one
    assert (whole.portfolio_pct, len(whole.months)) == (D("36.36"), 2)
    assert [p.day for p in whole.points] == ["2025-12-30", "2025-12-31", "2026-01-01", "2026-01-02"]


def test_the_only_year_is_not_repeated_as_the_whole_time():
    assert _report(WEEK, {"AAA": WEEK_CLOSES}, WEEK_INDEX, "2025-06-07").since_start is None


def test_rounding_that_every_year_allows_does_not_fail_the_whole_time():
    # Each sale booked 0.90 more than it made: within the gap of a year, beyond it over both
    trades = [
        _trade("2025-12-30", "BUY", "100", "10"), _trade("2025-12-31", "SELL", "50", "12", realized="100.90"),
        _trade("2026-01-02", "SELL", "25", "12", realized="50.90"),
    ]
    closes = _closes(("2025-12-30", "10"), ("2025-12-31", "12"), ("2026-01-02", "12"))
    report = _report(trades, {"AAA": closes}, TURN_INDEX, "2026-01-03")
    assert [y.profit for y in report.years] == [D("0.90"), D("200.90")]
    assert (report.since_start.profit, report.since_start.assets) == (D("201.80"), (AssetProfit("AAA", D("200.00")),))


# ---------------------------------------------------------------- the edges


@pytest.mark.parametrize("trades, valued_on", [
    ([], "2025-06-07"),
    (WEEK[:1], "2025-06-02"),  # bought today, no close yet
])
def test_nothing_to_report_before_the_first_close(trades, valued_on):
    assert _report(trades, {"AAA": WEEK_CLOSES}, WEEK_INDEX, valued_on) == YearlyReport()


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


@pytest.mark.parametrize("sold, needed", [
    ("2026-03-02", "2026-12-31"),  # the holdings of the start of the year, left alone to its end
    ("2026-12-01", "2026-12-31"),
    ("2026-12-23", "2027-01-22"),  # and those of 30 days before any day
])
def test_an_asset_that_was_sold_is_priced_on(sold, needed):
    assert closes_needed_until(date.fromisoformat(sold)) == date.fromisoformat(needed)


def test_the_index_return_splits_into_the_index_and_the_dollar():
    fx = _series(("2025-06-02", "30"), ("2025-06-03", "33"))
    (year,) = _report(
        [_trade("2025-06-02", "BUY", "100", "10")], {"AAA": _closes(("2025-06-02", "10"))},
        _series(("2025-06-02", "100"), ("2025-06-03", "120")), "2025-06-04", fx,
    ).years
    assert (year.index_pct, year.index_usd_pct, year.usd_thb_pct) == (D("32.00"), D("20.00"), D("10.00"))


def test_the_trades_of_a_period_make_its_net_purchases(week):
    trading = week.trading
    assert (trading.buys, trading.sells, trading.bought - trading.sold) == (2, 1, week.net_bought)
    # The first 100 went for 1,210; the others are worth 2,420
    assert [(b.day, b.profit) for b in trading.best_buys] == [("2025-06-04", D("1320.00")), ("2025-06-02", D("210.00"))]
    assert sum(b.profit for b in trading.best_buys) == week.profit
