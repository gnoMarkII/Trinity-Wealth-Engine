from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from application.equity.company_profile_service import KEPT, TRY_AGAIN, CompanyProfileService
from core.equity_analytics.advantage import YearOfAccounts
from core.equity_analytics.income_flow import FlowItem, FlowStage, IncomeFlow, YearlyReport

FLOW = IncomeFlow("USD", "2026-12-31", D(1000), D("5.5"), (FlowStage("net", D(100), None, (FlowItem("cost", "Costs", D(-900), D(3)),)),))


class Source:
    def __init__(self):
        self.asked, self.down, self.text, self.split = [], set(), "Sells test goods.", D(1000)
        self.years = [YearOfAccounts(date(y, 12, 31), D(200), D(1100), D(100), D(800)) for y in range(2017, 2027)]

    def _answer(self, name, value):
        self.asked.append(name)
        if name in self.down:
            raise TimeoutError
        return value

    def business(self, symbol):
        return self._answer("business", ("Test Makers", self.text))

    def report(self, symbol):
        parts = {"segment_pct.Shops": D("70.5"), "segment_pct.other or not split": D("29.5")}
        return self._answer("revenue", YearlyReport(parts, "2026-12-31", FLOW, self.split))

    def accounts(self, symbol):
        return self._answer("accounts", self.years)

    def in_thai(self, text):
        return self._answer("summary", f"ขายของทดสอบ {len(text)}")

    def opinion(self, text):
        return self._answer("opinion", (["brand"], f"ชื่อทดสอบ {len(text)}"))


class Store(dict):
    load, save = dict.get, dict.__setitem__


@pytest.fixture
def desk():
    now, source = [datetime(2027, 1, 4, tzinfo=timezone.utc)], Source()
    resolver = SimpleNamespace(resolve=lambda t: SimpleNamespace(provider_symbol="T02.BK", market="TH") if t == "T02" else SimpleNamespace(provider_symbol=t, market="US"))
    store = Store()
    return SimpleNamespace(source=source, now=now, store=store, get=CompanyProfileService(resolver, source, store, lambda: now[0], {"T01": 91.5}.get).get)


def test_a_profile_is_read_once_and_kept(desk):
    found = desk.get("t01")
    assert (found["ticker"], found["industry"], found["summary_th"], found["missing"]) == ("T01", "Test Makers", "ขายของทดสอบ 17", [])
    assert found["revenue_parts"] == [
        {"kind": "segment", "name": "Shops", "percent": "70.5"}, {"kind": "segment", "name": None, "percent": "29.5"},
    ]
    desk.get("T01")
    assert sorted(desk.source.asked) == ["accounts", "business", "opinion", "revenue", "summary"]


def test_the_flow_says_whether_the_parts_are_of_the_same_revenue(desk):
    flow = desk.get("T01")["income_flow"]
    assert (flow["revenue"], flow["revenue_change_pct"], flow["split_fits"]) == ("1000", "5.5", True)
    assert flow["stages"] == [{"kind": "net", "amount": "100", "change_pct": None, "margin_pct": "10.0", "items": [{"kind": "cost", "label": "Costs", "amount": "-900", "change_pct": "3"}]}]
    assert "margin_pct" not in desk.store["T01"]["income_flow"]["stages"][0]
    desk.source.split = D(980)
    assert desk.get("T03")["income_flow"]["split_fits"] is False


@pytest.mark.parametrize("part", ["income_flow", "advantage", "opinion"])
def test_a_profile_from_before_there_was_a_part_is_read_again(desk, part):
    desk.get("T01")
    del desk.store["T01"][part]
    desk.get("T01")
    assert desk.store["T01"][part] and desk.source.asked.count("summary") == 1


@pytest.mark.parametrize("name, value", [("high_years_without_goodwill", 10), ("is_estimate", False)])
def test_a_past_from_before_a_figure_was_known_is_read_again(desk, name, value):
    desk.get("T01")
    del desk.store["T01"]["advantage"][name]
    assert desk.get("T01")["advantage"][name] == value and desk.source.asked.count("accounts") == 2


def test_the_past_is_graded_and_the_rank_is_always_the_latest(desk):
    past = desk.get("T01")["advantage"]
    assert past.pop("years") == [{"end": f"{y}-12-31", "fiscal_year": y, "return_pct": "20.0"} for y in range(2017, 2027)]
    assert past == {
        "level": "clear", "high_pct": "15", "high_years": 10, "high_years_without_goodwill": 10, "is_estimate": False, "is_falling": False, "margin_middle_pct": "25.0", "margin_lowest_pct": "25.0",
        "sector_percentile": 91.5, "opinion": {"of": "2026-12-31", "origins": ["brand"], "reason_th": "ชื่อทดสอบ 17"},
    }
    assert "sector_percentile" not in desk.store["T01"]["advantage"]
    assert desk.get("T03")["advantage"]["sector_percentile"] is None


def test_without_accounts_there_is_nothing_to_grade(desk):
    desk.source.years = []
    found = desk.get("T01")
    assert found["advantage"] is None and found["missing"] == []
    assert desk.get("T02")["advantage"] is None and desk.source.asked.count("accounts") == 1  # not in Thailand


def test_a_past_of_an_older_form_is_not_shown_when_the_accounts_do_not_answer(desk):
    desk.get("T01")
    del desk.store["T01"]["advantage"]["high_years_without_goodwill"]
    desk.source.down = {"accounts"}
    assert desk.get("T01")["advantage"] is None


def test_an_opinion_is_asked_for_once_a_year(desk):
    desk.get("T01")
    desk.source.text = "Sells other goods."
    desk.now[0] += KEPT + timedelta(seconds=1)
    assert desk.get("T01")["advantage"]["opinion"]["reason_th"] == "ชื่อทดสอบ 17"
    desk.source.years = [*desk.source.years, YearOfAccounts(date(2027, 12, 31), D(200), D(1100), D(100), D(800))]
    desk.source.down = {"opinion"}
    desk.now[0] += KEPT + timedelta(seconds=1)
    found = desk.get("T01")
    assert found["missing"] == ["opinion"] and found["advantage"]["opinion"]["of"] == "2026-12-31"
    desk.source.down = set()
    desk.now[0] += TRY_AGAIN
    assert desk.get("T01")["advantage"]["opinion"] == {"of": "2027-12-31", "origins": ["brand"], "reason_th": "ชื่อทดสอบ 18"}


def test_without_a_level_or_a_description_no_opinion_is_asked_for(desk):
    desk.source.years = desk.source.years[-3:]
    assert desk.get("T01")["advantage"]["opinion"] is None
    desk.source.years, desk.source.text = Source().years, ""
    assert desk.get("T03")["advantage"]["opinion"] is None
    assert "opinion" not in desk.source.asked and desk.get("T03")["missing"] == []


def test_the_summary_is_written_again_only_for_a_new_text(desk):
    desk.get("T01")
    desk.now[0] += KEPT + timedelta(seconds=1)
    desk.get("T01")
    assert desk.source.asked.count("business") == 2 and desk.source.asked.count("summary") == 1
    desk.source.text = "Sells other goods."
    desk.now[0] += KEPT + timedelta(seconds=1)
    assert desk.get("T01")["summary_th"] == "ขายของทดสอบ 18"


def test_a_source_that_is_down_leaves_what_was_known_and_is_asked_again_soon(desk):
    desk.get("T01")
    desk.source.down = {"business", "revenue", "accounts"}
    desk.now[0] += KEPT + timedelta(seconds=1)
    found = desk.get("T01")
    assert found["missing"] == ["business", "revenue", "advantage"] and found["revenue_parts"] and found["advantage"] and found["business"]
    desk.source.down = set()
    desk.now[0] += TRY_AGAIN
    assert desk.get("T01")["missing"] == []


def test_without_the_ai_the_text_of_the_company_is_still_there(desk):
    desk.source.down = {"summary"}
    found = desk.get("T01")
    assert (found["summary_th"], found["business"], found["missing"]) == ("", "Sells test goods.", ["summary"])
    desk.source.down = set()
    desk.now[0] += TRY_AGAIN
    assert desk.get("T01")["summary_th"]


def test_a_thai_company_is_not_looked_for_at_the_sec(desk):
    assert desk.get("T02")["revenue_parts"] == [] and desk.get("T02")["income_flow"] is None and "revenue" not in desk.source.asked


def test_a_ticker_that_is_a_path_is_refused(desk):
    with pytest.raises(ValueError):
        desk.get("../x")
