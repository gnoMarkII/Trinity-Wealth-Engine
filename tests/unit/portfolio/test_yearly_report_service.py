"""The yearly report service: when it rebuilds, what it answers meanwhile and what it says when it cannot."""
from datetime import datetime, timedelta
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from core.market_calendar import BANGKOK_TZ
from tools.portfolio.adapters.yearly_report_store_adapter import YearlyReportStoreAdapter
from tools.portfolio.domain.history_rebuild import PriceHistory
from tools.portfolio.services import yearly_report_service
from tools.portfolio.services.yearly_report_service import YearlyReportService

MORNING = datetime(2026, 12, 25, 9, 0, tzinfo=BANGKOK_TZ)


def _trade(day, action, units, price, symbol="AAA", realized=""):
    return {
        "Transaction_ID": f"{symbol}-{day}-{action}", "Timestamp": f"{day}T12:00:00", "Symbol": symbol,
        "Action": action, "Units": units, "Price": price, "Currency": "THB", "FX_Rate": "", "Net_Amount": "",
        "Realized_PnL_THB": realized, "Related_Transaction_ID": "", "Notes": "",
    }


BUY = _trade("2026-12-21", "BUY", "100", "10")
NOTHING = {"refreshing": False, "problem": None, "built_at": None, "late_navs": [], "years": []}
CLOSES = (("2026-12-21", "10"), ("2026-12-22", "11"), ("2026-12-23", "12"), ("2026-12-24", "15"), ("2026-12-25", "99"))


class Desk:
    """A service over one portfolio, a price source that can fail, and a clock and threads run by the test."""

    def __init__(self, folder, trades=(BUY,), units=None):
        self.now = MORNING
        self.trades = {"default": list(trades)}
        self.units = units
        self.broken = set()
        self.closes = {}  # of an asset with other prices than CLOSES
        self.asked = []
        self.waiting = []
        self.folder = folder
        self.service = self.restart()

    def restart(self):
        self.service = YearlyReportService(
            self, self, YearlyReportStoreAdapter(self.folder), clock=lambda: self.now, start=self.waiting.append
        )
        return self.service

    def run(self):
        while self.waiting:
            self.waiting.pop(0)()

    # the ledger
    def read_trade_log(self, portfolio_id):
        return list(self.trades.get(portfolio_id, []))

    def list_portfolios(self):
        return [SimpleNamespace(id=pid) for pid in self.trades]

    def load_state(self, portfolio_id):
        held = {}
        for t in self.trades[portfolio_id]:
            held[t["Symbol"]] = held.get(t["Symbol"], D("0")) + D(t["Units"]) * (1 if t["Action"] == "BUY" else -1)
        if self.units is not None:
            held["AAA"] = D(self.units)
        return SimpleNamespace(holdings=[
            SimpleNamespace(symbol=s, units=n, asset_type="Stock", status="active") for s, n in held.items() if n
        ])

    # the price source
    def fetch_closes(self, symbol, currency, start):
        self.asked.append(symbol)
        if symbol in self.broken:
            raise ValueError(f"no price history for {symbol}")
        return self.closes.get(symbol) or PriceHistory("Stock", tuple((day, D(price)) for day, price in CLOSES))

    def fetch_usd_thb(self, start):
        if "USD/THB" in self.broken:
            raise ConnectionError("refused")
        return (("2026-12-01", D("30")),)


@pytest.fixture
def desk(tmp_path):
    return Desk(tmp_path)


def _built(desk, portfolio_id="default"):
    desk.service.get_report(portfolio_id)
    desk.run()
    return desk.service.get_report(portfolio_id)


def test_first_view_starts_a_build_and_the_next_one_shows_it(desk):
    first = desk.service.get_report()
    assert (first["refreshing"], first["years"], first["problem"]) == (True, [], None)
    assert desk.service.get_report()["refreshing"] and len(desk.waiting) == 1

    desk.run()
    done = desk.service.get_report()
    assert (done["refreshing"], done["problem"], desk.waiting) == (False, None, [])
    (year,) = done["years"]
    # The close of the 25th is not final at 09:00 in Bangkok
    assert (year["year"], year["last_day"], year["profit"]) == (2026, "2026-12-24", "500.00")


def test_a_saved_report_is_read_back_without_asking_for_prices(desk):
    done = _built(desk)
    desk.asked.clear()
    desk.restart()
    assert desk.service.get_report() == done
    assert (desk.asked, desk.waiting) == ([], [])


@pytest.mark.parametrize("change", [
    lambda desk: setattr(desk, "now", MORNING + timedelta(days=1)),
    lambda desk: desk.trades["default"].append(_trade("2026-12-22", "BUY", "10", "11")),
    lambda desk: desk.trades["default"].__setitem__(0, {**BUY, "Units": "200"}),
])
def test_a_new_day_or_a_changed_trade_rebuilds_and_shows_the_old_report_meanwhile(desk, change):
    old = _built(desk)
    change(desk)
    meanwhile = desk.service.get_report()
    assert (meanwhile["refreshing"], meanwhile["years"]) == (True, old["years"])
    desk.run()
    assert desk.service.get_report()["refreshing"] is False


def test_the_same_day_is_not_built_twice(desk):
    _built(desk)
    desk.now += timedelta(hours=12)
    assert desk.service.get_report()["refreshing"] is False


@pytest.mark.parametrize("at, last_day", [("02:00", "2026-12-23"), ("05:59", "2026-12-23"), ("06:00", "2026-12-24"), ("23:00", "2026-12-24")])
def test_the_day_that_may_still_be_trading_is_left_out(desk, at, last_day):
    desk.now = datetime.fromisoformat(f"2026-12-25T{at}").replace(tzinfo=BANGKOK_TZ)
    assert _built(desk)["years"][0]["last_day"] == last_day


def test_a_trade_added_during_a_build_is_picked_up_by_the_next_view(desk):
    desk.service.get_report()
    build = desk.service._prices.fetch_usd_thb
    desk.fetch_usd_thb = lambda start: (desk.trades["default"].append(_trade("2026-12-22", "BUY", "100", "11")), build(start))[1]
    desk.run()
    del desk.fetch_usd_thb

    again = desk.service.get_report()
    assert (again["refreshing"], again["years"][0]["net_bought"]) == (True, "1000.00")
    desk.run()
    assert desk.service.get_report()["years"][0]["net_bought"] == "2100.00"


def test_a_build_that_ends_while_the_page_asks_is_neither_missed_nor_repeated(desk, monkeypatch):
    desk.service.get_report()
    load = desk.service._load

    def load_just_before_the_build_ends(portfolio_id):
        saved = load(portfolio_id)
        desk.run()
        return saved

    monkeypatch.setattr(desk.service, "_load", load_just_before_the_build_ends)
    answer = desk.service.get_report()
    assert answer["refreshing"] or answer["years"]  # otherwise the page stops asking with nothing to show
    assert (desk.asked.count("AAA"), desk.waiting) == (1, [])


# ---------------------------------------------------------------- on request


def _fund(through):
    return PriceHistory("Fund", tuple((day, D(price)) for day, price in CLOSES if day <= through))


def test_a_refresh_brings_in_a_nav_that_came_out_late(desk):
    desk.closes["AAA"] = _fund(through="2026-12-23")
    old = _built(desk)
    assert (old["years"][0]["profit"], old["late_navs"]) == ("200.00", [{"symbol": "AAA", "day": "2026-12-23"}])
    assert old["built_at"] == "2026-12-25T09:00:00+07:00"

    desk.closes["AAA"] = _fund(through="2026-12-24")
    desk.now += timedelta(hours=10)
    assert desk.service.get_report() == old  # nothing tells the service about it
    assert desk.service.refresh() == {**old, "refreshing": True}
    desk.run()
    new = desk.service.get_report()
    assert (new["years"][0]["profit"], new["late_navs"]) == ("500.00", [])
    assert (new["built_at"], new["refreshing"]) == ("2026-12-25T19:00:00+07:00", False)


def test_a_refresh_that_fails_keeps_the_figures_and_is_tried_again_by_itself(desk):
    old = _built(desk)
    desk.broken = {"AAA"}
    for _ in range(3):  # pressing it again and again does not lengthen the wait
        desk.now += timedelta(minutes=1)
        assert desk.service.refresh()["problem"] is None
        desk.run()
        assert desk.service.get_report() == {**old, "problem": {"reason": "prices", "symbols": ["AAA"]}}

    desk.now += timedelta(minutes=29)
    assert desk.service.get_report()["refreshing"] is False
    desk.now += timedelta(minutes=1)
    desk.broken = set()
    after = _built(desk)
    assert (after["problem"], after["built_at"]) == (None, "2026-12-25T09:33:00+07:00")


def test_a_refresh_joins_a_build_in_progress(desk):
    desk.service.get_report()
    assert desk.service.refresh()["refreshing"] and len(desk.waiting) == 1


# ---------------------------------------------------------------- failures


def test_missing_prices_keep_the_last_report_and_name_the_asset(desk):
    old = _built(desk)
    desk.now += timedelta(days=1)
    desk.broken = {"AAA", "USD/THB"}
    failed = _built(desk)
    assert failed["problem"] == {"reason": "prices", "symbols": ["AAA", "USD/THB"]}
    assert (failed["years"], failed["refreshing"]) == (old["years"], False)


def test_a_failure_is_tried_again_after_a_wait_that_doubles(desk):
    desk.broken = {"AAA"}
    tries = []
    for minute in range(0, 24 * 60, 10):
        desk.now = MORNING.replace(hour=6) + timedelta(minutes=minute)
        desk.service.get_report()
        if desk.waiting:
            tries.append(minute)
            desk.run()
    assert tries == [0, 30, 90, 210, 450, 930]

    desk.broken = set()
    desk.now += timedelta(days=1)
    assert _built(desk)["problem"] is None


@pytest.mark.parametrize("trades, reason", [
    # The sale booked 900 more than it made
    ([BUY, _trade("2026-12-22", "SELL", "50", "11", realized="950.00")], "totals"),
])
def test_wrong_trades_wait_for_a_correction_instead_of_asking_again(tmp_path, trades, reason):
    desk = Desk(tmp_path, trades)
    assert _built(desk)["problem"] == {"reason": reason, "symbols": ["AAA"]}
    desk.now += timedelta(hours=20)
    desk.service.get_report()
    assert desk.waiting == []

    desk.trades["default"][1] = {**trades[1], "Realized_PnL_THB": "50.00"}
    assert _built(desk)["problem"] is None


def test_trades_that_do_not_explain_the_holdings_are_refused_before_asking_for_prices(tmp_path):
    desk = Desk(tmp_path, units="90")
    assert _built(desk)["problem"] == {"reason": "holdings", "symbols": ["AAA"]}
    assert desk.asked == []


def test_an_unexpected_error_does_not_leave_the_page_waiting(desk, monkeypatch):
    monkeypatch.setattr(yearly_report_service, "build_yearly_report", lambda *a: 1 / 0)
    assert _built(desk) == {**NOTHING, "problem": {"reason": "failed", "symbols": []}}


@pytest.mark.parametrize("trades, problem", [
    ([], {"reason": "no_trades", "symbols": []}),
    ([{**BUY, "Action": "PVD_SNAPSHOT"}], {"reason": "statement", "symbols": ["AAA"]}),
])
def test_portfolios_without_trades_say_so_and_ask_for_nothing(tmp_path, trades, problem):
    desk = Desk(tmp_path, trades)
    assert desk.service.get_report() == desk.service.refresh() == {**NOTHING, "problem": problem}
    desk.service.rebuild_all_due()
    assert (desk.waiting, desk.asked) == ([], [])


@pytest.mark.parametrize("content", ["not json", '{"format": 0, "years": "old layout"}'])
def test_a_saved_report_that_cannot_be_used_is_built_again(desk, tmp_path, content):
    (tmp_path / "default.report.json").write_text(content, encoding="utf-8")
    assert desk.service.get_report()["years"] == []
    desk.run()
    assert desk.service.get_report()["years"]


def test_a_portfolio_id_cannot_leave_the_folder(desk):
    with pytest.raises(ValueError):
        desk.service.get_report("../secrets")


# ---------------------------------------------------------------- assets that are gone

SOLD = [BUY, _trade("2026-12-22", "BUY", "10", "11", symbol="GONE"), _trade("2026-12-23", "SELL", "10", "12", symbol="GONE", realized="10.00")]


def test_an_asset_sold_since_may_lose_its_ticker(tmp_path):
    desk = Desk(tmp_path, SOLD)
    _built(desk)
    desk.broken = {"GONE"}
    desk.now += timedelta(days=1)
    after = _built(desk)
    assert after["problem"] is None
    assert {"symbol": "GONE", "profit": "10.00"} in after["years"][0]["assets"]


def test_closes_of_an_asset_sold_long_ago_are_not_asked_for_again(tmp_path):
    desk = Desk(tmp_path, SOLD)
    _built(desk)
    for days, asked in ((13, True), (1, False)):  # sold on the 23rd; by 8 January that is over two weeks ago
        desk.asked.clear()
        desk.now += timedelta(days=days)
        _built(desk)
        assert ("GONE" in desk.asked) is asked


def test_an_asset_still_held_needs_its_own_prices(desk):
    _built(desk)
    desk.broken = {"AAA"}
    desk.now += timedelta(days=1)
    assert _built(desk)["problem"] == {"reason": "prices", "symbols": ["AAA"]}


# ---------------------------------------------------------------- the morning run


def test_the_morning_run_builds_every_portfolio_once_and_goes_on_after_a_bad_one(desk):
    desk.trades = {"broken": None, "default": [BUY], "empty": [], "other": [_trade("2026-12-22", "BUY", "5", "11", symbol="BBB")]}
    desk.service.rebuild_all_due()
    assert sorted(p.name for p in desk.folder.glob("*.report.json")) == ["default.report.json", "other.report.json"]
    desk.asked.clear()
    desk.service.rebuild_all_due()
    assert desk.asked == []


def test_the_morning_run_leaves_a_build_in_progress_alone(desk):
    desk.service.get_report()
    desk.service.rebuild_all_due()
    assert desk.asked == []
    desk.run()
    assert desk.service.get_report()["years"]


# ---------------------------------------------------------------- profit of each day


def _snapshot(day, unrealized, realized="0.00"):
    return {"Date": day, "Unrealized_PnL": unrealized, "Realized_PnL_Total": realized}


def _profits(rows):
    return [(r["Date"], r["Profit_Unrealized"], r["Profit_Realized"], r["Profit_Day"]) for r in rows]


def test_daily_profit_comes_from_the_report_for_every_day_or_none(desk):
    _built(desk)
    rows = [_snapshot("2026-12-24", "777"), _snapshot("2026-12-25", "888"), _snapshot("2026-12-25", "889"), _snapshot("2026-12-26", "999")]
    assert _profits(desk.service.add_daily_profit("default", rows)) == [
        # The first day asked for still has a day before it in the report
        ("2026-12-24", D("200"), D("0"), D("100")),
        ("2026-12-25", D("500"), D("0"), D("300")),
        ("2026-12-25", D("500"), D("0"), D("300")),
        ("2026-12-26", None, None, None),
    ]


def test_without_a_report_the_recorded_snapshots_are_used(desk):
    rows = [
        _snapshot("2026-12-22", "100", None), _snapshot("2026-12-23", "140", None),
        _snapshot("2026-12-24", "150", "60"), _snapshot("2026-12-25", "1", "1"), _snapshot("2026-12-25", "90", "180"),
    ]
    assert _profits(desk.service.add_daily_profit("default", rows)) == [
        ("2026-12-22", D("100"), None, None),  # nothing to compare with
        ("2026-12-23", D("140"), None, D("40")),
        ("2026-12-24", D("150"), D("60"), None),  # sold profit is known on one side only
        ("2026-12-25", D("90"), D("180"), D("60")),
        ("2026-12-25", D("90"), D("180"), D("60")),
    ]
    assert len(desk.waiting) == 1  # and the report is on its way


@pytest.mark.parametrize("days, from_report", [(7, True), (8, False)])
def test_a_report_that_stopped_a_week_ago_gives_way_to_the_snapshots(desk, days, from_report):
    _built(desk)
    late = (MORNING + timedelta(days=days)).date().isoformat()
    rows = desk.service.add_daily_profit("default", [_snapshot("2026-12-25", "888"), _snapshot(late, "900")])
    assert (rows[0]["Profit_Unrealized"] == D("500")) is from_report
    assert (rows[1]["Profit_Day"] == D("12")) is not from_report


def test_snapshots_of_a_statement_portfolio_and_no_snapshots_at_all(tmp_path):
    desk = Desk(tmp_path, [{**BUY, "Action": "PVD_SNAPSHOT"}])
    rows = desk.service.add_daily_profit("default", [_snapshot("2026-12-24", "10"), _snapshot("2026-12-25", "15")])
    assert [r["Profit_Day"] for r in rows] == [None, D("5")]
    assert desk.service.add_daily_profit("default", []) == []
