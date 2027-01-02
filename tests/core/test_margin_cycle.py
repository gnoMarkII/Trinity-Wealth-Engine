from datetime import date, timedelta
from decimal import Decimal as D

from core.equity_analytics.filed_facts import FiledAmount, quarters
from core.equity_analytics.margin_cycle import (
    Cycle, Margin, NormalEarnings, PriceResult, Quarter, beats_pct, cycles, follows_a_gap, is_seasonal, margins, normal_earnings, price_result,
)


def _end(index):
    month = 3 * (index % 4) + 3
    return date(2015 + index // 4, month, 28)


def _points(*values):
    return [Margin(_end(i), _end(i) + timedelta(days=30), D(str(value))) for i, value in enumerate(values)]


def _falls(*values):
    return [(float(c.high.pct), float(c.low.pct), c.is_over) for c in cycles(_points(*values))]


def _filed(start, end, amount, filed="2026-02-01"):
    return FiledAmount("T", date.fromisoformat(start), date.fromisoformat(end), D(amount), filed)


def test_a_fall_ends_when_half_of_it_is_regained():
    assert _falls(40, 50, 34, 30, 20, 30, 36, 60) == [(50, 20, True)]
    assert _falls(40, 50, 34, 30, 20, 30, 34) == [(50, 20, False)]
    assert _falls(50, 20, 20, 20, 50, 20, 20, 20) == [(50, 20, True), (50, 20, False)]


def test_a_pause_in_a_fall_is_not_a_second_one():
    assert _falls(35, -40, -60, -50, -100, -90, 10) == [(35, -100, True)]


def test_one_or_two_bad_quarters_are_no_cycle():
    assert _falls(50, 20, 49, 50, 20, 20, 50, 48) == []
    assert _falls(50, 20, 20) == []  # too early to tell
    assert _falls(50, 36, 36, 36, 36) == []


def test_of_two_lows_as_low_the_first_counts():
    points = _points(61, 30, 26.6, 28, 34, 26.4, 47)
    assert cycles(points) == [Cycle(points[0], points[2], True)]


def test_margins_leave_out_what_cannot_be():
    day = date(2026, 3, 31)
    given = [
        Quarter(day, None, D(0), D(1)), Quarter(day, None, D(100), D(174)), Quarter(day, None, D(100), None), Quarter(day, None, D(100), D(-33)),
    ]
    assert [item.pct for item in margins(given)] == [D(-33)]
    assert cycles([]) == []


def test_the_newest_margin_against_the_earlier_ones():
    assert beats_pct(_points(10, 20, 30, 40, 30)) == 50
    assert beats_pct(_points(10)) is None
    a, b = Margin(date(2026, 3, 31), None, D(1)), Margin(date(2026, 9, 30), None, D(1))
    assert follows_a_gap(a, b) and not follows_a_gap(a, Margin(date(2026, 7, 1), None, D(1)))


def _cycle(high_known_on, low_known_on):
    return Cycle(Margin(date(2020, 1, 1), high_known_on, D(50)), Margin(date(2021, 1, 1), low_known_on, D(20)), True)


def test_the_price_after_a_high_has_a_fixed_end_and_a_lowest():
    closes = {(2020, 1): D(5), (2020, 2): D(100), (2020, 9): D(60), (2021, 2): D(90), (2021, 6): D(40), (2021, 8): D(10)}
    assert price_result(_cycle(date(2020, 2, 3), date(2021, 7, 1)), closes) == PriceResult(D(-10), D(-60))
    assert price_result(_cycle(date(2020, 2, 3), date(2020, 5, 1)), closes) == PriceResult(D(-10), D(-40))
    assert price_result(_cycle(date(2020, 2, 3), None), closes) == PriceResult(D(-10), D(-40))
    assert price_result(_cycle(date(2020, 9, 3), None), closes).after_year_pct is None
    assert price_result(_cycle(None, None), closes) == price_result(_cycle(date(2019, 1, 1), None), closes) == PriceResult(None, None)


def _accounts(*profits, revenue=100):
    return [Quarter(_end(i), None, D(revenue), None, D(profit)) for i, profit in enumerate(profits)]


def test_the_price_against_a_usual_profit():
    found = normal_earnings(_accounts(*[10] * 16, *[50] * 4), D(2000))
    assert (found.now, found.at_average_profit, found.at_usual_margin) == (D(10), D(2000) / D(72), D(50))


def test_a_loss_or_a_short_past_gives_no_such_price():
    found = normal_earnings(_accounts(*[10] * 16, *[-50] * 4), D(2000))
    assert found.now is None and found.at_average_profit is None and found.at_usual_margin == 50
    short = normal_earnings(_accounts(*[10] * 8), D(2000))
    assert (short.now, short.at_average_profit, short.at_usual_margin) == (D(50), None, None)
    with_a_gap = _accounts(*[10] * 24)
    del with_a_gap[20]
    assert normal_earnings(with_a_gap, D(2000)) is None


def test_the_last_quarter_is_what_the_others_leave_of_the_year():
    year = _filed("2025-01-01", "2025-12-31", 100)
    nine = _filed("2025-01-01", "2025-09-30", 60)
    found = quarters([year, nine, _filed("2025-07-01", "2025-09-30", 25)])
    assert {end: item.amount for end, item in found.items()} == {date(2025, 9, 30): 25, date(2025, 12, 31): 40}
    assert found[date(2025, 12, 31)].filed == "2026-02-01"
    parts = [_filed("2025-01-01", "2025-03-31", 10), _filed("2025-04-01", "2025-06-30", 20), _filed("2025-07-01", "2025-09-30", 30)]
    assert quarters([year, *parts])[date(2025, 12, 31)].amount == 40
    assert date(2025, 12, 31) not in quarters([year, *parts[:2]])


def test_the_first_report_counts_and_a_shifted_day_is_the_same_quarter():
    first = _filed("2025-01-01", "2025-03-31", 10, "2025-05-01")
    again = _filed("2024-12-29", "2025-03-29", 12, "2026-05-01")
    assert quarters([again, first]) == {date(2025, 3, 31): first}
    long = _filed("2025-09-01", "2025-12-21", 7)  # sixteen weeks
    assert quarters([long, _filed("2025-01-01", "2025-06-30", 9)]) == {date(2025, 12, 21): long}


def test_the_profit_is_far_from_usual_only_by_both_measures():
    def now(pe, average, usual):
        return NormalEarnings(*(None if value is None else D(str(value)) for value in (pe, average, usual))).profit_now

    assert now(6, 27, 9) == "above_usual" and now(6, 27, 8.9) == "near_usual"
    assert now(60, 40, 10) == "below_usual" and now(59, 40, 10) == "near_usual"
    assert now(6, None, 20) == "above_usual"
    assert now(None, None, None) == now(None, 20, 30) == "loss"
    assert now(6, None, None) is None


def test_a_margin_that_comes_back_every_year_is_a_season_and_no_cycle():
    assert is_seasonal(_points(*[-30, -20, 30, 55, -33, -24, 31, 57] * 3))
    assert not is_seasonal(_points(*[40, 50, 34, 30, 20, 30, 36, 60] * 3)) and not is_seasonal(_points(*[40] * 24)) and not is_seasonal(_points(40))
