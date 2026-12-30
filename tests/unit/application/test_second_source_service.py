from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
from types import SimpleNamespace as NS
from typing import get_args

import pytest

from application.equity import second_source_service as module
from application.equity.second_source_service import SecondSourceService
from core.data_health import Outcome, set_sink
from core.data_health.datasets import DATASETS
from core.data_health.recorder import MAX_REASON
from core.data_health.state import SourceState
from core.equity_analytics.second_source import Figure, FiguresInUse, FiledFigures

END = date(2025, 12, 31)
START = datetime(2026, 11, 2, 3, tzinfo=timezone.utc)


class Desk:
    """Two portfolios, three saved analyses and both sources, all made up."""

    def __init__(self):
        self.now, self.saved, self.asked, self.reports, self.revenue = START, {}, [], [], {}
        self.down, self.newest = set(), None
        self.holdings = {
            "one": [NS(symbol="AAA", market="US", asset_type="Stock", company_name="Aaa Inc"),
                    NS(symbol="THAI.BK", market="TH", asset_type="Stock", company_name="Thai"),
                    NS(symbol="GOLD-99.99", market="TH", asset_type="Gold", company_name="Gold")],
            "two": [NS(symbol="BB.B", market="US", asset_type="Stock", company_name="Bb Class B"),
                    NS(symbol="IDX", market="US", asset_type="ETF", company_name="Index ETF")],
        }
        self.analyses = [{"ticker": "BB-B", "market": "US"}, {"ticker": "CCC", "market": "US"}, {"ticker": "THAI", "market": "TH"}]

    def list_portfolios(self):
        return [NS(id=name) for name in self.holdings]

    def get_structured_portfolio_state(self, *, refresh_prices, portfolio_id):
        assert refresh_prices is False
        return NS(holdings=self.holdings[portfolio_id])

    def in_use(self, symbol):
        self.asked.append(symbol)
        return FiguresInUse("USD", END, D(self.revenue.get(symbol, 100)), D(10))

    def filed(self, symbol):
        if symbol in self.down:
            raise TimeoutError("https://example.test/?key=secret")
        return FiledFigures("USD", {END: D(100)}, {END: D(10)}, newest_period_end=self.newest, newest_filed_on=self.newest and date(2026, 10, 26))

    def load(self):
        return dict(self.saved)

    def save(self, days):
        self.saved = dict(days)

    def service(self):
        return SecondSourceService(self, lambda: self.analyses, self.in_use, self.filed, self, clock=lambda: self.now)

    def said(self):
        found = [(r.item, r.outcome, r.reason) for r in self.reports]
        self.reports.clear()
        return found


@pytest.fixture
def desk():
    desk = Desk()
    set_sink(desk.reports.append)
    yield desk
    set_sink(None)


def test_held_and_analysed_us_companies_are_compared_once(desk):
    desk.service().compare_all_due()
    assert desk.asked == ["AAA", "BB-B", "CCC"]
    assert {outcome for _, outcome, _ in desk.said()} == {Outcome.OK}


def test_once_a_week_even_after_a_restart(desk):
    desk.service().compare_all_due()
    desk.now += timedelta(days=6)
    desk.service().compare_all_due()
    assert len(desk.asked) == 3
    desk.now += timedelta(days=1)
    desk.service().compare_all_due()
    assert len(desk.asked) == 6


def test_a_new_stock_does_not_wait_and_a_sold_one_is_forgotten(desk):
    desk.service().compare_all_due()
    desk.analyses = [{"ticker": "DDD", "market": "US"}]
    desk.service().compare_all_due()
    assert desk.asked[3:] == ["DDD"]
    assert set(desk.saved) == {"AAA", "BB-B", "DDD"}


def test_a_difference_says_which_figure_and_how_far(desk):
    desk.revenue["AAA"] = 128
    desk.service().compare_all_due()
    assert desk.said()[0] == ("AAA", Outcome.SUSPECT, "against filing: revenue +28%")


def test_a_newer_report_that_is_not_in_use_is_noticed_after_a_week(desk):
    desk.newest = date(2026, 9, 30)
    desk.revenue["BB-B"] = 128
    desk.service().compare_all_due()
    assert desk.said()[:2] == [
        ("AAA", Outcome.SUSPECT, "against filing: newer 2026-09-30"),
        ("BB-B", Outcome.SUSPECT, "against filing: newer 2026-09-30, revenue +28%"),
    ]


def test_one_stock_that_fails_is_tried_again_three_times_a_day(desk):
    desk.down.add("AAA")
    service = desk.service()
    for _ in range(5):
        service.compare_all_due()
    assert (desk.asked.count("AAA"), desk.asked.count("CCC")) == (3, 1)
    assert ("AAA", Outcome.FAILED, "TimeoutError") in desk.said()
    desk.now += timedelta(days=1)
    desk.down.clear()
    service.compare_all_due()
    assert desk.said() == [("AAA", Outcome.OK, "")]


def test_a_fund_that_the_sec_has_no_figures_for_is_no_problem(desk, monkeypatch):
    monkeypatch.setattr(desk, "filed", lambda symbol: FiledFigures("", {}, {}))
    desk.service().compare_all_due()
    assert desk.said() == [] and len(desk.saved) == 3


def test_an_empty_answer_about_a_company_with_accounts_is_tried_again(desk, monkeypatch):
    monkeypatch.setattr(desk, "in_use", lambda symbol: FiguresInUse())
    desk.service().compare_all_due()
    assert desk.said()[0] == ("AAA", Outcome.FAILED, "no accounts")
    assert desk.saved == {}


def test_a_warning_stays_until_the_next_comparison_and_goes_when_the_figure_is_right(desk):
    state, about = SourceState(), DATASETS["equity.second_source"]

    def run():
        for r in desk.reports:
            state.apply(NS(outcome=r.outcome, at=desk.now, item=r.item, reason=r.reason))
        desk.reports.clear()

    service = desk.service()
    desk.revenue["AAA"] = 128
    for checks in range(14 * 48):  # two weeks, a check every half hour
        service.compare_all_due()
        run()
        assert state.needs_attention(desk.now, about.max_age, about.owned), checks
        desk.now += timedelta(minutes=30)
    desk.revenue.clear()
    desk.now += timedelta(days=7)
    service.compare_all_due()
    run()
    assert state.status(desk.now, about.max_age) == "ok"


def test_two_runs_at_once_do_not_compare_twice(desk):
    service = desk.service()
    service._running.acquire()
    service.compare_all_due()
    assert desk.asked == []


def test_the_longest_reason_fits():
    found = module.Comparison((), tuple(NS(figure=f, percent=-1234) for f in get_args(Figure)))
    reason = module._reason(found, END)
    assert len(reason) <= MAX_REASON
