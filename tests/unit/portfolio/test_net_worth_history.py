"""Net worth month by month. All data is made up."""
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from application.net_worth.service import NetWorthService
from core.portfolio.net_worth import DatedAmount, NetWorthItem
from core.portfolio.net_worth_history import Track, by_month, coop_amounts, item_track
from tools.portfolio.domain.models import Holding, PortfolioState

TODAY = date(2026, 12, 28)
OCTOBER = date(2026, 10, 18)


def track(name, *amounts, kind="asset"):
    return Track(name, kind, [DatedAmount(day, Decimal(amount)) for day, amount in amounts])


def test_each_month_takes_the_latest_amount_known_at_its_end():
    worth = by_month([
        track("Main", (date(2026, 9, 1), "90"), (date(2026, 10, 31), "100"), (date(2026, 11, 15), "120"), (TODAY, "110")),
        track("Loan", (date(2026, 10, 1), "50"), (date(2026, 12, 1), "40"), kind="debt"),
    ], OCTOBER, TODAY)
    assert [(p.day, p.net_thb) for p in worth.points] == [
        (date(2026, 10, 31), 50), (date(2026, 11, 30), 70), (TODAY, 70),
    ]
    assert worth.change_thb == 0  # ten lost, ten paid off


def test_what_was_only_entered_later_is_named_and_is_no_gain():
    worth = by_month([
        track("Main", (OCTOBER, "100"), (TODAY, "105")),
        track("House", (date(2026, 12, 2), "900")),
        track("Old loan", (date(2026, 12, 2), "300"), kind="debt"),
        track("New car", (date(2026, 12, 1), "0"), (date(2026, 12, 5), "70")),  # began at zero: really new
    ], OCTOBER, TODAY)
    assert [p.started for p in worth.points] == [[], [], ["House", "Old loan"]]
    assert (worth.points[-1].net_thb, worth.change_thb) == (775, 75)


def test_years_change_and_one_month_has_nothing_to_compare():
    worth = by_month([track("Main", (date(2026, 11, 30), "1"))], date(2026, 11, 30), date(2027, 2, 28))
    assert [p.day for p in worth.points] == [date(2026, 11, 30), date(2026, 12, 31), date(2027, 1, 31), date(2027, 2, 28)]
    assert by_month([track("Main", (TODAY, "1"))], TODAY, TODAY).change_thb is None


def test_a_closed_item_counts_until_the_day_it_closes():
    def closed(day):
        amounts = (DatedAmount(date(2026, 10, 1), Decimal("80")), DatedAmount(date(2026, 11, 5), Decimal("70")))
        return by_month([item_track(NetWorthItem("i", "asset", "Car", "car", amounts, day))], OCTOBER, TODAY)

    sold = closed(date(2026, 12, 3))
    assert ([p.net_thb for p in sold.points], sold.change_thb) == ([80, 70, 0], -70)
    assert [p.net_thb for p in closed(date(2026, 11, 5)).points] == [80, 0, 0]


def test_cooperative_shares_are_worth_units_at_the_price_paid():
    trades = [(date(2025, 3, 1), "C", Decimal("-10"), Decimal("10")), (date(2024, 1, 1), "C", Decimal("50"), Decimal("10")),
              (date(2025, 3, 1), "D", Decimal("2"), Decimal("100")), (TODAY, "C", Decimal("5"), Decimal("10"))]
    assert coop_amounts(trades, TODAY) == [DatedAmount(date(2024, 1, 1), Decimal("500")), DatedAmount(date(2025, 3, 1), Decimal("600"))]


def _row(day, value, revision=1, snapshot="PERF-1"):
    return {"Date": day, "Total_NAV_THB": value, "Revision": str(revision), "Snapshot_ID": snapshot}


def _trade(day, kind="Coop", action="BUY", tx="T1", voids=""):
    return {"Timestamp": f"{day} 12:00:00", "Asset_Type": kind, "Symbol": "DEMO", "Action": action, "Units": "10",
            "Price": "10", "Transaction_ID": tx, "Related_Transaction_ID": voids}


def _service(history, trades, unreadable=()):
    def state(refresh_prices, portfolio_id):
        if portfolio_id in unreadable:
            raise RuntimeError("damaged")
        return PortfolioState(last_updated="2026-12-28T00:00:00", holdings=[
            Holding(symbol="CASH_THB", asset_type="Cash", units=100, market_value_thb=100)])

    def recorded(portfolio_id):
        if isinstance(history[portfolio_id], Exception):
            raise history[portfolio_id]
        return history[portfolio_id]

    return NetWorthService(SimpleNamespace(
        list_portfolios=lambda: [SimpleNamespace(id=pid, name=pid) for pid in history],
        get_structured_portfolio_state=state,
        get_structured_performance_history=recorded,
        get_structured_trades_log=lambda portfolio_id: trades.get(portfolio_id, []),
    ), SimpleNamespace(items=list, gold_prices=list), None, lambda: TODAY)


def test_the_chart_starts_when_daily_recording_began_and_ends_at_the_total_shown():
    report = _service({
        # Worked out for the past later on: not a reason to start before the others were known
        "main": [_row("2026-01-31", "5", snapshot="REBUILT-1"), _row("2026-10-31", "60", snapshot="REBUILT-2"),
                 _row("2026-11-30", "80", 2), _row("2026-11-30", "70", 1), _row("2026-12-28", "1")],
        "fund": [_row("2026-10-18", "40", snapshot=None)],
        # Recorded from today on, but its shares were bought long ago
        "coop": [_row("2026-12-28", "100")],
    }, {"main": [_trade("2026-01-05", "Stock"), {"Action": "BUY"}], "fund": [{"Action": "BUY"}], "coop": [
        _trade("2024-02-01"), _trade("2024-02-01", tx="T2"), _trade("2024-02-01", action="VOID_BUY", tx="T3", voids="T2")]}).get()
    assert [(p.day.month, p.net_thb, p.started) for p in report.history.points] == [(10, 200, []), (11, 220, []), (12, 300, [])]
    assert report.history.points[-1].net_thb == report.worth.net_thb
    assert report.history.change_thb == 80


def test_a_portfolio_with_other_assets_has_no_value_before_its_first_record():
    report = _service({"old": [_row("2026-10-18", "100")], "mixed": []},
                      {"mixed": [_trade("2024-02-01"), _trade("2024-02-01", "Stock")]}).get()
    assert [p.started for p in report.history.points] == [[], [], ["mixed"]]
    assert report.history.change_thb == 0


@pytest.mark.parametrize("history, unreadable", [({"a": RuntimeError("damaged")}, ()), ({"a": [], "b": []}, ("b",))])
def test_no_chart_is_drawn_from_half_of_the_figures(history, unreadable):
    report = _service(history, {}, unreadable).get()
    assert report.history is None
    assert report.worth.assets_thb == 100
