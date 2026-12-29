from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal as D
import threading
from types import SimpleNamespace

import pandas as pd
import pytest

from core.equity_analytics.revenue_parts import RevenueFact, revenue_parts
from tools.market.adapters import revenue_parts_adapter
from tools.market.adapters.revenue_parts_adapter import RevenueParts, YearlyReport, facts_of, flow_of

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


def test_the_companys_own_name_comes_before_the_tag():
    def segment(value, member, name):
        return {**row(value, "Operating Segments", StatementBusinessSegmentsAxis=member), "names": {member: name}}

    facts, _ = facts_of([
        row(1000), segment(500, "x:ShopsandWebSegmentMember", "Shops & Web"), segment(200, "x:BobsClubUSMember", "Bob's\xa0Club U.S. [Member]"),
        segment(150, "x:OtherGoodsMember", "Other"), segment(100, "x:OtherPlacesMember", "Other"), segment(50, "x:NoNameMember", ""),
        {**row(600, "Printed name", ProductOrServiceAxis="x:GoodsMember"), "names": {"x:GoodsMember": "Another name"}},
    ], TODAY)
    # Two members of one name would become one part
    assert [f.label for f in facts[1:]] == ["Shops & Web", "Bob's Club US", "Other Goods", "Other Places", "No Name", "Printed name"]


def test_sales_among_the_segments_are_left_out_when_the_report_gives_both():
    own = {"ConsolidationItemsAxis": "us-gaap:OperatingSegmentsMember"}
    facts, _ = revenue_parts_adapter._facts_that_add_up([
        row(1000), row(1200, **own),
        row(905, "Gas", StatementBusinessSegmentsAxis="x:GasMember"), row(95, "Pipes", StatementBusinessSegmentsAxis="x:PipesMember"),
        row(910, "Gas", StatementBusinessSegmentsAxis="x:GasMember", **own), row(320, "Pipes", StatementBusinessSegmentsAxis="x:PipesMember", **own),
    ], TODAY)
    assert revenue_parts(facts) == {"segment_pct.Gas": D("90.5"), "segment_pct.Pipes": D("9.5")}


def test_the_name_of_the_remainder_is_not_put_on_a_real_business():
    wrong = {**row(700, "Corporate And Other Member", StatementBusinessSegmentsAxis="x:ElectricMember"), "names": {"x:ElectricMember": "Corporate And Other Member"}}
    rest = row(300, "Corporate and other", StatementBusinessSegmentsAxis="x:CorporateAndOtherMember")
    assert [f.label for f in facts_of([row(1000), wrong, rest], TODAY)[0]][1:] == ["Electric", "Corporate and other"]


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
        return YearlyReport({"segment_pct.A": D(100)}, "2026-12-27")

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
    parts = RevenueParts(lambda s: let_go.wait(20) and YearlyReport({}, "") if s == "SLOW" else YearlyReport({}, ""), lambda: ThreadPoolExecutor(2))
    found = parts.of(["SLOW", "FAST"])
    let_go.set()
    assert set(found) == {"FAST"}


def test_without_an_identity_nothing_is_asked(monkeypatch):
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError):
        revenue_parts_adapter.read_report("T01")


class Tree:
    """As the reader of the reports gives it: ids with an underscore, and one parentless line for each tree."""

    def __init__(self, **children):
        weights = {c.lstrip("_"): -1.0 if c.startswith("_") else 1.0 for some in children.values() for c in some}
        names = [*children, *(c for c in weights if c not in children)]
        self.all_nodes = {
            f"us-gaap_{n}": SimpleNamespace(children=[f"us-gaap_{c.lstrip('_')}" for c in children.get(n, [])], weight=weights.get(n, 1.0))
            for n in names
        }


STATEMENT = Tree(
    EarningsPerShareBasic=["PerShare"], NetIncomeLoss=["OperatingIncomeLoss", "_IncomeTaxExpenseBenefit"],
    OperatingIncomeLoss=["Revenues", "_CostOfRevenue", "_Freight"],
)


def figures(end="2026-12-27", start="2025-12-29", currency="USD", times=1, **values):
    return [{"tag": t, "label": f"{t} [Member]", "value": v * times, "currency": currency, "period_start": start, "period_end": end} for t, v in values.items()]


YEAR = {"NetIncomeLoss": 240.0, "OperatingIncomeLoss": 300.0, "Revenues": 1000.0, "CostOfRevenue": 500.0, "Freight": 200.0, "IncomeTaxExpenseBenefit": 60.0}


def test_the_flow_is_of_the_latest_full_year_in_the_currency_of_the_report():
    rows = [
        *figures(currency="EUR", **YEAR), *figures(currency="USD", times=2, Revenues=1000.0),
        *figures(end="2025-12-28", start="2024-12-30", currency="EUR", times=0.5, **YEAR), *figures(start="2026-09-28", currency="EUR", times=9, **YEAR),
    ]
    found = flow_of(rows, [STATEMENT], TODAY)
    assert (found.currency, found.year_end, found.revenue, found.revenue_change_pct) == ("EUR", "2026-12-27", 1000, 100)
    assert [(s.kind, s.amount, [(i.kind, i.label, i.amount) for i in s.items]) for s in found.stages] == [
        ("operating", 300, [("cost", "CostOfRevenue", -500), (None, "Freight", -200)]), ("net", 240, [("tax", "IncomeTaxExpenseBenefit", -60)]),
    ]
    assert flow_of(rows, [STATEMENT], date(2029, 1, 1)) is None
    assert flow_of([], [STATEMENT], TODAY) is None


def test_the_net_profit_is_that_of_the_shareholders_abroad_too():
    tree = Tree(ProfitLoss=["ProfitLossFromOperatingActivities", "_IncomeTaxExpenseContinuingOperations"], ProfitLossFromOperatingActivities=["Revenue", "_CostOfSales"])
    year = {"ProfitLoss": 240.0, "ProfitLossFromOperatingActivities": 300.0, "Revenue": 1000.0, "CostOfSales": 700.0, "IncomeTaxExpenseContinuingOperations": 60.0}
    net = flow_of(figures(**year, ProfitLossAttributableToOwnersOfParent=180.0), [tree], TODAY).stages[-1]
    assert (net.amount, [(i.kind, i.amount) for i in net.items]) == (180, [("tax", -60), ("minority", -60)])
    # Some give only the share of the others
    assert flow_of(figures(**year, ProfitLossAttributableToNoncontrollingInterests=60.0), [tree], TODAY).stages[-1] == net


def test_a_statement_that_ends_before_the_tax_is_led_to_the_net_profit():
    tree = Tree(ProfitLossBeforeTax=["Revenue", "_CostOfSales"])
    year = {"ProfitLossBeforeTax": 300.0, "Revenue": 1000.0, "CostOfSales": 700.0, "IncomeTaxExpenseContinuingOperations": 60.0}
    assert flow_of(figures(**year, ProfitLoss=240.0), [tree], TODAY).stages[-1].amount == 240
    assert flow_of(figures(**year, ProfitLoss=500.0), [tree], TODAY) is None  # something else is in it


def test_a_profit_from_what_goes_on_is_the_net_profit_only_when_nothing_was_given_up():
    name = "IncomeLossFromContinuingOperationsIncludingPortionAttributableToNoncontrollingInterest"
    tree = Tree(**{name: ["Revenues", "_CostOfRevenue"]})
    year = {name: 300.0, "Revenues": 1000.0, "CostOfRevenue": 700.0}
    assert flow_of(figures(**year, ProfitLoss=300.0), [tree], TODAY).stages[-1].amount == 300
    assert flow_of(figures(**year, ProfitLoss=100.0), [tree], TODAY) is None


def test_the_fees_of_a_bank_are_not_its_whole_revenue():
    rows = [
        {"concept": f"us-gaap:{tag}", "numeric_value": value, "period_start": "2025-12-29", "period_end": "2026-12-27", "context_ref": context}
        for tag, value, context in (("InterestIncomeExpenseNet", 600.0, "all"), ("NoninterestIncome", 400.0, "all"), ("NoninterestIncome", 90.0, "one"))
    ]
    report = SimpleNamespace(contexts={"all": SimpleNamespace(dimensions={}), "one": SimpleNamespace(dimensions={"a": "b"})})
    whole = revenue_parts_adapter._bank_revenue(report, pd.DataFrame(rows))
    assert [f.amount for f in whole] == [1000]
    fees = [RevenueFact({}, "", D(120)), RevenueFact({"product": "a"}, "Cards", D(80)), RevenueFact({"product": "b"}, "Trusts", D(40))]
    assert revenue_parts(fees) and not revenue_parts([*fees, *whole])
    assert revenue_parts_adapter._bank_revenue(report, pd.DataFrame(rows[:1])) == []


@pytest.mark.parametrize("treasury, shares", [(-40.0, {"segment_pct.Shops": 75, "segment_pct.Firms": 25}), (-400.0, {})])
def test_a_small_loss_of_the_treasury_does_not_cost_the_split(treasury, shares):
    axis = "us-gaap:StatementBusinessSegmentsAxis"
    whole = 1000 + treasury
    amounts = {"": whole, "t:ShopsMember": 750.0, "t:FirmsMember": 250.0, "t:TreasuryMember": treasury}
    rows = [
        {"concept": f"us-gaap:{tag}", "numeric_value": value, "period_start": "2025-12-29", "period_end": "2026-12-27", "context_ref": member}
        for member, amount in amounts.items() for tag, value in (("InterestIncomeExpenseNet", amount), ("NoninterestIncome", 0.0))
    ]
    report = SimpleNamespace(contexts={m: SimpleNamespace(dimensions={axis: m} if m else {}) for m in amounts}, element_catalog={})
    assert revenue_parts(revenue_parts_adapter._bank_revenue(report, pd.DataFrame(rows))) == shares


def test_the_segments_of_a_bank_have_interest_and_fees():
    axis = "us-gaap:StatementBusinessSegmentsAxis"
    contexts = {
        "all": {}, "shops": {axis: "t:ShopsMember"}, "firms": {axis: "t:FirmsMember", "srt:ConsolidationItemsAxis": "us-gaap:OperatingSegmentsMember"},
        "half": {axis: "t:HalfMember"}, "twice": {axis: "t:ShopsMember", "srt:ProductOrServiceAxis": "t:CardsMember"},
    }
    amounts = {"all": (600.0, 400.0), "shops": (450.0, 250.0), "firms": (150.0, 150.0), "half": (5.0,), "twice": (1.0, 1.0)}
    rows = [
        {"concept": f"us-gaap:{tag}", "numeric_value": value, "period_start": "2025-12-29", "period_end": "2026-12-27", "context_ref": context}
        for context, both in amounts.items() for tag, value in zip(("InterestIncomeExpenseNet", "NoninterestIncome"), both)
    ]
    report = SimpleNamespace(contexts={k: SimpleNamespace(dimensions=v) for k, v in contexts.items()}, element_catalog={})
    assert revenue_parts(revenue_parts_adapter._bank_revenue(report, pd.DataFrame(rows))) == {"segment_pct.Shops": 70, "segment_pct.Firms": 30}


def test_the_contestants_see_only_where_the_revenue_comes_from():
    """The answer they get must not change while a season runs."""
    told = YearlyReport({"segment_pct.A": D(100)}, "2026-12-27", flow_of(figures(**YEAR), [STATEMENT], TODAY), D(1000))
    parts = RevenueParts(lambda s: told, lambda: ThreadPoolExecutor(1))
    assert parts.of(["A"]) == {"A": ({"segment_pct.A": D(100)}, "2026-12-27")}
    assert parts.reports(["A"])["A"].flow.revenue == 1000


def test_a_flow_that_cannot_be_read_costs_nothing_else():
    broken = SimpleNamespace(contexts={}, calculation_trees=None)
    table = SimpleNamespace(to_dict=lambda how: [{"context_ref": "gone"}])
    assert revenue_parts_adapter._read_flow("T01", broken, table) is None
