"""Thesis rules read the latest reported quarter, and never an old or invented figure."""
from contextlib import closing
from datetime import datetime, timedelta
from decimal import Decimal as D
import sqlite3
from unittest.mock import MagicMock

import pytest

from api.db.adapters import SqliteEnteredFigureRepositoryAdapter
from api.db.connection import init_schema
from application.thesis.thesis_service import ThesisApplicationService
from core.market_calendar import BANGKOK_TZ
from core.thesis.metrics import QuarterFigure
from core.thesis.models import FalsifierRule
from tests.unit.application.test_thesis_service import InMemoryExceptionStore, InMemoryThesisStore
from tools.thesis.quarter_figure_adapter import QuarterFigureAdapter

TODAY = datetime.now(BANGKOK_TZ).date()
RECENT = TODAY - timedelta(days=60)


def rule(metric, floor, unit="PERCENT"):
    return FalsifierRule(f"FAL-{metric}", metric, "<", D(floor), unit, "QUARTERLY", "BREAKS_BUY_CASE", "")


class Desk:
    """A thesis service over a real figure table and pretend saved statements."""

    def __init__(self, db_path):
        self.statements = {}
        self.fetch = MagicMock()
        self.analysis = {}
        self.alerts = InMemoryExceptionStore()
        observer = MagicMock()
        observer.snapshot.return_value = observer
        observer.get_financial_metric.side_effect = lambda ticker, name: self.analysis.get(name)
        observer.get_upcoming_catalyst_date.return_value = None
        self.service = ThesisApplicationService(
            InMemoryThesisStore(), self.alerts, observer,
            QuarterFigureAdapter(
                lambda ticker, market: self.statements.get((ticker, market)), self.fetch,
                SqliteEnteredFigureRepositoryAdapter(db_path),
            ),
        )
        self.service.record_new_thesis("NVDA", "Dominates AI chips", [
            rule("gross_margin", "70"), rule("datacenter_revenue", "35000000000", "USD"), rule("fcf_margin", "20"),
        ])

    def margins(self, *rows):
        self.statements[("NVDA", "US")] = {"ratios_quarterly": [
            {"period_key": f"Q{i}", "period_end_date": end.isoformat(), "gross_margin_pct": value}
            for i, (end, value) in enumerate(rows)
        ]}

    def readings(self):
        return {r.falsifier.metric_name: r for r in self.service.read_rules("NVDA")}

    def scan(self):
        return {r.metric_name: r for r in self.service.run_watchdog_scan("NVDA")}


@pytest.fixture
def desk(tmp_path):
    db_path = str(tmp_path / "state.db")
    with closing(sqlite3.connect(db_path)) as conn:
        init_schema(conn)
        conn.commit()
    return Desk(db_path)


def figure(value, end=RECENT, period="Q3"):
    return QuarterFigure(D(value), period, end, "กรอกเอง", "https://example.com/report")


def test_margin_comes_from_the_newest_quarter_that_has_one(desk):
    desk.margins((RECENT + timedelta(days=30), None), (RECENT, 74.82), (RECENT - timedelta(days=91), 60))
    reading = desk.readings()["gross_margin"]
    assert (reading.value, reading.breached, reading.figure.period_end, reading.can_enter) == (D("74.82"), False, RECENT, False)
    assert "gross_margin" not in desk.scan()
    desk.margins((RECENT, 65))
    alert = desk.scan()["gross_margin"]
    assert (alert.exception_type, alert.source_citation) == ("FALSIFIER_BREACHED", "งบการเงิน งวด Q0")
    desk.fetch.assert_not_called()


def test_a_saved_analysis_wins_over_the_quarter(desk):
    desk.margins((RECENT, 74))
    desk.analysis["gross_margin"] = 50
    assert (desk.readings()["gross_margin"].value, desk.readings()["gross_margin"].figure) == (D("50"), None)


@pytest.mark.parametrize(("age", "used"), [(150, True), (151, False)])
def test_an_old_figure_is_reported_as_old_not_used(desk, age, used):
    end = TODAY - timedelta(days=age)
    desk.margins((end, 10))
    reading, alert = desk.readings()["gross_margin"], desk.scan()["gross_margin"]
    if used:
        assert reading.breached and alert.exception_type == "FALSIFIER_BREACHED"
    else:
        assert (reading.breached, reading.value) == (None, None)
        assert alert.exception_type == "NOT_EVALUABLE"
        assert "ตัวเลขเก่าเกินไป" in alert.observed_value and end.isoformat() in reading.note


def test_a_past_check_does_not_know_a_later_quarter(desk):
    desk.margins((RECENT, 10))
    day = (RECENT - timedelta(days=1)).isoformat()
    rows = {r.metric_name: r for r in desk.service.run_watchdog_scan("NVDA", as_of_date_str=day)}
    assert rows["gross_margin"].exception_type == "NOT_EVALUABLE"


def test_an_entered_figure_is_checked_and_can_be_corrected(desk):
    assert desk.scan()["datacenter_revenue"].exception_type == "NOT_EVALUABLE"
    desk.service.record_figure("NVDA", "datacenter_revenue", figure("30000000000"))
    assert desk.scan()["datacenter_revenue"].exception_type == "FALSIFIER_BREACHED"
    desk.service.record_figure("NVDA", "datacenter_revenue", figure("107600000000"))
    desk.service.record_figure("NVDA", "datacenter_revenue", figure("1", RECENT - timedelta(days=91), "Q2"))
    reading = desk.readings()["datacenter_revenue"]
    assert (reading.value, reading.breached, reading.figure.period, reading.can_enter) == (D("107600000000"), False, "Q3", True)
    assert "datacenter_revenue" not in desk.scan()


@pytest.mark.parametrize(("metric", "value", "end"), [
    ("gross_margin", "75", RECENT),  # read from statements
    ("fcf_margin", "30", RECENT),  # read from the analysis
    ("azure_growth", "48", RECENT),  # no such rule
    ("datacenter_revenue", "NaN", RECENT),
    ("datacenter_revenue", "1", TODAY + timedelta(days=1)),
])
def test_figures_that_cannot_be_entered(desk, metric, value, end):
    with pytest.raises(ValueError):
        desk.service.record_figure("NVDA", metric, figure(value, end))
    with pytest.raises(LookupError):
        desk.service.record_figure("MSFT", metric, figure(value, end))


def test_reading_the_rules_raises_no_alert(desk):
    desk.margins((RECENT, 10))
    assert desk.readings()["gross_margin"].breached
    assert desk.alerts.list_pending_exceptions() == []


def test_statements_are_fetched_only_for_rules_that_read_them(desk):
    desk.service.record_new_thesis("V", "Card network", [rule("fcf_margin", "20")])
    desk.service.record_new_thesis("AOT.BK", "Airports", [rule("net_margin", "10")])
    desk.fetch.side_effect = RuntimeError("offline")
    desk.service.refresh_statement_figures()
    assert sorted(c.args for c in desk.fetch.call_args_list) == [("AOT.BK", "TH"), ("NVDA", "US")]


def test_unreadable_statements_leave_the_rule_unchecked(desk):
    desk.service._quarter_figures._saved_statements = MagicMock(side_effect=RuntimeError("bad cache"))
    assert desk.readings()["gross_margin"].breached is None


def test_a_wrong_quarter_end_date_can_be_corrected(desk):
    desk.service.record_figure("NVDA", "datacenter_revenue", figure("107600000000", RECENT + timedelta(days=50)))
    desk.service.record_figure("NVDA", "datacenter_revenue", figure("107600000000", RECENT))
    assert desk.readings()["datacenter_revenue"].figure.period_end == RECENT


def test_a_repeated_alert_names_the_quarter_it_last_saw():
    from core.thesis.models import ThesisExceptionRow
    from tools.thesis.thesis_sqlite_dao import insert_exception, list_pending_exceptions

    with closing(sqlite3.connect(":memory:")) as conn:
        init_schema(conn)
        for quarter in ("Q3", "Q4"):
            insert_exception(conn, ThesisExceptionRow(
                exception_id="E1", claim_id="C1", ticker="NVDA", detected_at_utc="2026-12-25T00:00:00Z",
                exception_type="FALSIFIER_BREACHED", metric_name="gross_margin", expected_value="70",
                observed_value="60", source_citation=quarter, human_action="REVIEW_REQUIRED", status="PENDING",
            ))
        assert [row.source_citation for row in list_pending_exceptions(conn)] == ["Q4"]
