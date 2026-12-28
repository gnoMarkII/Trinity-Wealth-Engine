from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal as D
import threading

import pytest

from core.equity_analytics.revenue_parts import revenue_parts
from tools.market.adapters import revenue_parts_adapter
from tools.market.adapters.revenue_parts_adapter import RevenueParts, facts_of

TODAY = date(2027, 1, 4)


def row(value, label="Revenues", start="2025-12-29", end="2026-12-27", **axes):
    return {"label": label, "value": value, "decimals": "-3", "period_start": start, "period_end": end, "axes": {f"us-gaap:{k}": v for k, v in axes.items()}}


def test_only_the_latest_full_year_counts_and_unknown_axes_are_left_out():
    facts, end = facts_of([
        row(1000), row(900, start="2024-12-30", end="2025-12-28"), row(300, start="2026-09-28"),
        row(600, "Shops [Member]", StatementBusinessSegmentsAxis="x:ShopsMember"),
        row(400, "Web U.S. Segment", StatementBusinessSegmentsAxis="x:WebMember", ConsolidationItemsAxis="us-gaap:OperatingSegmentsMember"),
        row(50, "Bought", BusinessAcquisitionAxis="x:BoughtMember"),
    ], TODAY)
    assert end == "2026-12-27"
    assert revenue_parts(facts) == {"segment_pct.Shops": 60, "segment_pct.Web US": 40}
    assert facts[0].unit == 1000


def test_a_label_that_names_nobody_is_replaced_by_the_tag():
    facts, _ = facts_of([
        row(1000),
        row(600, "Operating Segments", StatementBusinessSegmentsAxis="x:NorthAmericaSegmentMember"),
        row(400, "Operating Segments", StatementBusinessSegmentsAxis="x:RestOfWorldMember"),
        row(700, "Revenues", ProductOrServiceAxis="x:TestGoodsMember"), row(300, "", ProductOrServiceAxis="x:RepairsMember"),
        row(1000, "U.S. federal", StatementGeographicalAxis="country:US"),
    ], TODAY)
    assert [f.label for f in facts[1:]] == ["North America", "Rest Of World", "Test Goods", "Repairs", "United States"]


def test_an_old_report_is_not_used():
    assert facts_of([row(1000, start="2023-12-31", end="2024-12-29")], TODAY) == ([], "")
    assert facts_of([], TODAY) == ([], "")


def test_answers_are_kept_and_failures_are_not(monkeypatch):
    asked, now, told = [], [0.0], []
    monkeypatch.setattr(revenue_parts_adapter, "report", lambda dataset, outcome, item="", reason="": told.append((dataset, outcome.name, item)))

    def read(symbol):
        asked.append(symbol)
        if symbol == "BAD":
            raise TimeoutError
        return ({"segment_pct.A": D(100)}, "2026-12-27")

    parts = RevenueParts(read, lambda: ThreadPoolExecutor(1), lambda: now[0])
    assert set(parts.of(["A", "BAD"])) == {"A"} and set(parts.of(["A", "BAD"])) == {"A"}
    assert asked == ["A", "BAD", "BAD"]
    assert sorted(told) == [("equity.revenue_parts", "FAILED", "BAD")] * 2 + [("equity.revenue_parts", "OK", "A")]
    now[0] = revenue_parts_adapter.KEPT_SECONDS + 1
    parts.of(["A"])
    assert asked[-1] == "A"


def test_a_report_that_takes_too_long_is_left_out(monkeypatch):
    monkeypatch.setattr(revenue_parts_adapter, "WAIT_SECONDS", 0.2)
    let_go = threading.Event()
    parts = RevenueParts(lambda s: let_go.wait(20) and ({}, "") if s == "SLOW" else ({}, ""), lambda: ThreadPoolExecutor(2))
    found = parts.of(["SLOW", "FAST"])
    let_go.set()
    assert set(found) == {"FAST"}


def test_without_an_identity_nothing_is_asked(monkeypatch):
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError):
        revenue_parts_adapter.read_parts("T01")
