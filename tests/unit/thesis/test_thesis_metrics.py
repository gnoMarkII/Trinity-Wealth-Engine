"""Floors come from reported figures, and a rule without data is never reported as broken."""
from decimal import Decimal
from types import SimpleNamespace

import pytest

from application.manager.pm_review_service import PMReviewApplicationService
from application.roundtable.context_equity import _collect_ticker_extra_flags
from application.thesis.thesis_service import ThesisApplicationService
from application.thesis.thesis_synthesis_service import ThesisSynthesisApplicationService
from core.portfolio_advisory.review_sampling import select_review_sample
from core.thesis.metrics import company_floor, group_alerts, operating_margin_pct
from tests.unit.application.test_pm_review_service import InMemorySignoffRepo
from tests.unit.application.test_thesis_service import InMemoryExceptionStore, InMemoryThesisStore
from tools.thesis.market_observation_adapter import VaultMarketObservationAdapter

UNCHECKED = {"exception_id": "E1", "ticker": "PG", "exception_type": "NOT_EVALUABLE", "status": "PENDING",
             "observed_value": "n/a", "expected_value": "< 14"}
OVERDUE = {**UNCHECKED, "exception_id": "E3", "ticker": "NFLX", "exception_type": "STALE"}
BROKEN = {**UNCHECKED, "exception_id": "E2", "ticker": "INTC", "exception_type": "FALSIFIER_BREACHED"}


@pytest.mark.parametrize("actual, floor", [
    (13.24, "9.3"), (5.32, "3.7"), (0.33, "0.2"), (0, None), (-0.47, None), (None, None), (True, None), ("NaN", None),
])
def test_floor_is_70_percent_of_the_reported_figure(actual, floor):
    assert company_floor(actual) == (Decimal(floor) if floor else None)


def test_operating_margin_is_read_from_the_structured_gaap_item():
    assert operating_margin_pct({"gaap_operating_margin": {"value_pct": 22.55}}) == 22.55
    assert operating_margin_pct({"operating_margin_pct": 0, "gaap_operating_margin": {"value_pct": 9}}) == 0
    assert operating_margin_pct({"gaap_operating_margin": None}) is None
    observer = VaultMarketObservationAdapter(SimpleNamespace(
        get_all_equity_sidecars=lambda: {"PG": {"quant_signals": {"gaap_operating_margin": {"value_pct": 22.55}}}}))
    assert observer.get_financial_metric("PG", "operating_margin") == Decimal("22.55")


def test_slow_growing_company_is_not_in_breach_on_the_day_its_thesis_is_written():
    sidecar = {"quant_signals": {"revenue_growth_yoy_pct": 3.26, "fcf_margin_pct": 17.45, "raw_analysis_price": 174.28,
                                 "gaap_operating_margin": {"value_pct": 22.55}}}
    observer = VaultMarketObservationAdapter(SimpleNamespace(get_all_equity_sidecars=lambda: {"PG": sidecar}))
    service = ThesisApplicationService(InMemoryThesisStore(), InMemoryExceptionStore(), observer)
    result = ThesisSynthesisApplicationService(service, lambda _t: sidecar).synthesize_thesis_for_ticker("PG")

    assert [(f["metric_name"], f["threshold_value"]) for f in result["falsifiers"]] == [
        ("current_price", "148.14"), ("revenue_growth_yoy", "2.3"), ("operating_margin", "15.8")]
    assert service.run_watchdog_scan() == []


def test_only_broken_rules_and_unknown_alerts_count_as_breaches():
    watchdog_failure = {"exception_id": "E4", "ticker": "PORTFOLIO"}
    assert group_alerts([UNCHECKED, OVERDUE, BROKEN, watchdog_failure]) == (
        [BROKEN, watchdog_failure], [OVERDUE], [UNCHECKED])
    assert _collect_ticker_extra_flags({}, [OVERDUE], "2026-12-24")[1] == ["thesis_event_overdue_or_moved:thesis_watchdog"]
    assert _collect_ticker_extra_flags({}, [UNCHECKED], "2026-12-24")[1] == ["thesis_rule_not_evaluable:thesis_watchdog"]
    assert _collect_ticker_extra_flags({}, [BROKEN], "2026-12-24")[1] == ["active_thesis_breached:thesis_watchdog"]
    samples = select_review_sample(holdings=[{"symbol": "PG"}], thesis_exceptions=[UNCHECKED, OVERDUE, BROKEN])
    assert [s.symbol for s in samples if s.sample_type.value == "BREACH"] == ["INTC"]


@pytest.mark.parametrize("rows, urgency, action", [
    ([UNCHECKED, OVERDUE], "NORMAL", "Acknowledge Thesis Alerts"),
    ([UNCHECKED, BROKEN], "HIGH", "Acknowledge Falsifier Exceptions"),
])
def test_pm_review_only_raises_urgency_for_broken_rules(rows, urgency, action):
    thesis = SimpleNamespace(run_watchdog_scan=lambda **_: [SimpleNamespace(to_dict=lambda r=r: dict(r)) for r in rows])
    packet = PMReviewApplicationService(InMemorySignoffRepo(), thesis_service=thesis).build_morning_packet(review_date="2026-12-24")
    assert [(d["urgency"], d["action"]) for d in packet.pending_decisions] == [(urgency, action)]
    assert len(packet.thesis_exceptions) == len(rows)  # every row still needs a sign-off
