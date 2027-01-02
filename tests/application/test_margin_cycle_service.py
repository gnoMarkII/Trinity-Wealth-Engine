from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
from types import SimpleNamespace

import pytest

from application.equity.margin_cycle_service import KEPT, TRY_AGAIN, MarginCycleService, MarginCycleUnavailableError
from core.equity_analytics.cyclical_footing import Accounts, Balance, Prices, Today
from core.equity_analytics.margin_cycle import Quarter

MARGINS = [40, 50, 30, 20, 20, 45, 60, 30, 25, 25, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 55]


def _quarters(values=MARGINS, last=2026):
    ends = [date(last - back // 4, 12 - back % 4 * 3, 28) for back in range(len(values))][::-1]
    return [Quarter(end, end + timedelta(days=20), D(100), D(value), D(10)) for end, value in zip(ends, values)]


def _balances():
    return [Balance(item.end, item.known_on, D(400), D(20), item.known_on) for item in _quarters()]


class Source:
    def __init__(self):
        self.asked, self.down, self.filed = [], set(), Accounts(_quarters(), _balances(), [D(50)] * 5)

    def _answer(self, name, value):
        self.asked.append(name)
        if name in self.down:
            raise TimeoutError
        return value

    def accounts(self, symbol):
        return self._answer("accounts", self.filed)

    def prices(self, symbol):
        return self._answer("prices", Prices({(year, month): D(year - 2000) for year in range(2015, 2028) for month in range(1, 13)}))

    def today(self, symbol):
        return self._answer("today", Today(D(800), D("1.35"), D(100)))


class Store(dict):
    load, save = dict.get, dict.__setitem__


@pytest.fixture
def desk():
    now, source, store = [datetime(2027, 1, 4, tzinfo=timezone.utc)], Source(), Store()
    resolver = SimpleNamespace(resolve=lambda t: SimpleNamespace(provider_symbol="T02.BK", market="TH") if t == "T02" else None)
    return SimpleNamespace(source=source, now=now, store=store, get=MarginCycleService(resolver, source, store, lambda: now[0]).get)


def test_the_whole_answer(desk):
    found = desk.get("t01")
    assert (found["ticker"], found["status"], found["is_cyclical"], found["missing"], found["is_old"]) == ("T01", "ok", True, [], False)
    assert found["margins"][0] == {"end": "2021-12-28", "pct": "40.0", "after_gap": False} and len(found["margins"]) == 21
    assert found["beats_pct"] == "95.0"
    assert found["falls"][0] == {
        "high_end": "2022-03-28", "high_pct": "50.0", "known_on": "2022-04-17", "low_end": "2022-09-28", "low_pct": "20.0", "is_over": True,
        "price_after_year_pct": "4.5", "price_lowest_pct": "0.0",
    }
    assert (found["prices"][0], found["prices"][-1]["month"]) == ({"month": "2021-12", "close": "21"}, "2027-12")
    assert found["earnings"] == {"pe_now": "20.0", "pe_at_average_profit": "20.0", "pe_at_usual_margin": "20.0", "profit_now": "near_usual"}
    assert found["book_value"] == {"now": "1.35", "usual": "1.20", "lowest": "1.10", "highest": "1.35", "beats_pct": "95.2", "since": "2021-12-28"}
    assert found["debt"] == {"net_debt": "100", "years_now": "2.0", "years_at_average": "2.0", "weakest_profit": "50"}


def test_it_is_kept_for_a_day_and_read_again_in_another_form(desk):
    desk.get("T01"), desk.get("T01")
    assert desk.source.asked == ["accounts", "prices", "today"]
    desk.now[0] += KEPT
    desk.get("T01")
    desk.store["T01"]["form"] = 0
    desk.get("T01")
    assert len(desk.source.asked) == 9


def test_without_prices_the_margins_still_show_and_are_asked_again_soon(desk):
    desk.source.down = {"prices", "today"}
    found = desk.get("T01")
    assert (found["missing"], found["prices"], found["earnings"], found["falls"][0]["price_after_year_pct"]) == (["prices", "market_value"], [], None, None)
    desk.source.down = set()
    desk.now[0] += TRY_AGAIN
    assert desk.get("T01")["missing"] == []


def test_what_is_kept_stands_in_when_the_accounts_do_not_answer(desk):
    desk.source.down = {"accounts"}
    with pytest.raises(MarginCycleUnavailableError):
        desk.get("T01")
    desk.source.down = set()
    first = desk.get("T01")
    desk.source.down = {"accounts"}
    desk.now[0] += KEPT
    old = desk.get("T01")
    assert old["is_old"] and old["checked_at"] == first["checked_at"] and old["margins"] == first["margins"]
    desk.source.down = set()
    desk.now[0] += TRY_AGAIN
    assert not desk.get("T01")["is_old"]


@pytest.mark.parametrize("accounts, status", [
    ([], "no_gross_profit"), (_quarters(last=2025), "no_gross_profit"), (_quarters(MARGINS[:19]), "too_few_quarters"),
])
def test_companies_without_such_a_past(desk, accounts, status):
    desk.source.filed = Accounts(accounts)
    found = desk.get("T01")
    assert (found["status"], found["margins"]) == (status, []) and desk.source.asked == ["accounts"]


def test_thai_stocks_are_not_asked_for(desk):
    assert desk.get("T02")["status"] == "not_us" and not desk.source.asked
    with pytest.raises(ValueError):
        desk.get("../x")


def test_without_a_gross_profit_the_operating_margin_of_four_quarters_stands_in(desk):
    def at(*values):
        return Accounts([replace(item, gross_profit=None, operating_profit=item.gross_profit) for item in _quarters(values)], _balances(), [D(50)] * 5)

    desk.source.filed = at(*[50] * 8, *[10] * 8, *[50] * 8, *[10] * 8)
    found = desk.get("T01")
    assert (found["status"], found["basis"], found["is_cyclical"], len(found["margins"])) == ("ok", "operating", True, 29)
    desk.now[0] += KEPT
    desk.source.filed = at(*[50] * 12, -100, *[50] * 12)  # one charge is in four of them
    found = desk.get("T01")
    assert (found["falls"], found["book_value"], found["debt"]) == ([], None, None)


def test_the_text_is_told_about_a_cyclical_only_and_goes_on_without_it(desk):
    service = desk.get.__self__
    assert service.for_the_text("T01") == {
        "profit_now": "near_usual", "times_margin_fell_hard": 2, "pe_now": 20.0, "pe_if_profit_were_average": 20.0,
        "pe_if_margin_were_usual": 20.0, "price_to_book_now": 1.35, "price_to_book_usual": 1.2,
    }
    desk.source.down = {"accounts"}
    assert service.for_the_text("T03") is None
    desk.source.down, desk.source.filed = set(), Accounts(_quarters([50] * 24))
    assert service.for_the_text("T04") is None


def test_a_company_with_a_season_is_read_by_the_year(desk):
    season = [10, 20, 60, 70] * 8
    desk.source.filed = Accounts([replace(item, operating_profit=item.gross_profit) for item in _quarters(season)], _balances(), [D(50)] * 5)
    found = desk.get("T01")
    assert (found["status"], found["basis"], found["is_cyclical"], found["falls"]) == ("ok", "operating", False, [])
