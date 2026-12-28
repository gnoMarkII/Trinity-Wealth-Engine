from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from application.equity.company_profile_service import KEPT, TRY_AGAIN, CompanyProfileService


class Source:
    def __init__(self):
        self.asked, self.down, self.text = [], set(), "Sells test goods."

    def _answer(self, name, value):
        self.asked.append(name)
        if name in self.down:
            raise TimeoutError
        return value

    def business(self, symbol):
        return self._answer("business", ("Test Makers", self.text))

    def revenue(self, symbol):
        return self._answer("revenue", ({"segment_pct.Shops": D("70.5"), "segment_pct.other or not split": D("29.5")}, "2026-12-31"))

    def in_thai(self, text):
        return self._answer("summary", f"ขายของทดสอบ {len(text)}")


class Store(dict):
    load, save = dict.get, dict.__setitem__


@pytest.fixture
def desk():
    now, source = [datetime(2027, 1, 4, tzinfo=timezone.utc)], Source()
    resolver = SimpleNamespace(resolve=lambda t: SimpleNamespace(provider_symbol="T02.BK", market="TH") if t == "T02" else SimpleNamespace(provider_symbol=t, market="US"))
    return SimpleNamespace(source=source, now=now, get=CompanyProfileService(resolver, source, Store(), lambda: now[0]).get)


def test_a_profile_is_read_once_and_kept(desk):
    found = desk.get("t01")
    assert (found["ticker"], found["industry"], found["summary_th"], found["missing"]) == ("T01", "Test Makers", "ขายของทดสอบ 17", [])
    assert found["revenue_parts"] == [
        {"kind": "segment", "name": "Shops", "percent": "70.5"}, {"kind": "segment", "name": None, "percent": "29.5"},
    ]
    desk.get("T01")
    assert sorted(desk.source.asked) == ["business", "revenue", "summary"]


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
    desk.source.down = {"business", "revenue"}
    desk.now[0] += KEPT + timedelta(seconds=1)
    found = desk.get("T01")
    assert found["missing"] == ["business", "revenue"] and found["revenue_parts"] and found["business"]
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
    assert desk.get("T02")["revenue_parts"] == [] and "revenue" not in desk.source.asked


def test_a_ticker_that_is_a_path_is_refused(desk):
    with pytest.raises(ValueError):
        desk.get("../x")
