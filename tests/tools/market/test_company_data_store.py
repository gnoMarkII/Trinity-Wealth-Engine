from datetime import datetime, timedelta, timezone
import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from core.company_data.models import CompanyAnswer, Part
from core.data_health import Outcome
from tools.market.company_data import sqlite_store, yahoo_source
from tools.market.company_data.sqlite_store import SqliteCompanyStore
from tools.market.company_data.tables import pack, unpack

AT = datetime(2026, 5, 4, 9, tzinfo=timezone.utc)
NAN = float("nan")


def answer(content, at=AT, is_whole=True, part=Part.PROFILE):
    return CompanyAnswer("AAA", part, "test", at, is_whole, content)


def table(*days, **lines):
    found = pd.DataFrame(list(lines.values()), index=list(lines), dtype="float64")
    found.columns = pd.DatetimeIndex(days).as_unit("s")
    return found


@pytest.fixture
def path(tmp_path):
    return tmp_path / "new" / "company.sqlite"


def test_answers_outlive_a_restart(path):
    kept = answer({"name": "บริษัททดสอบ", "price": 0.1 + 0.2, "debt": 12345678901234567, "none": None})
    SqliteCompanyStore(str(path)).save(kept)
    found = SqliteCompanyStore(str(path)).latest("AAA", Part.PROFILE)
    assert found == kept and found.id == kept.id
    assert SqliteCompanyStore(str(path)).latest("AAA", Part.STATEMENTS) is None


def test_an_equal_answer_takes_no_room_but_counts_as_newer(path):
    store = SqliteCompanyStore(str(path))
    for hours, content in enumerate(({"a": 1}, {"a": 2}, {"a": 1})):
        store.save(answer(content, AT + timedelta(hours=hours)))
    assert (store.latest("AAA", Part.PROFILE).content, store.latest("AAA", Part.PROFILE).fetched_at) == ({"a": 1}, AT + timedelta(hours=2))
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT first_fetched_at, last_fetched_at FROM company_answers ORDER BY 1").fetchall() == [
            ("2026-05-04T09:00:00.000000+00:00", "2026-05-04T11:00:00.000000+00:00"),
            ("2026-05-04T10:00:00.000000+00:00", "2026-05-04T10:00:00.000000+00:00"),
        ]


def test_half_an_answer_never_stands_for_a_whole_one(path):
    store = SqliteCompanyStore(str(path))
    store.save(answer({"a": 1}))
    store.save(answer({"b": 2}, AT + timedelta(hours=1), is_whole=False))
    assert store.latest("AAA", Part.PROFILE).content == {"a": 1}


def test_the_status_page_learns_whether_the_file_works(path, monkeypatch):
    told = []
    monkeypatch.setattr(sqlite_store, "report", lambda dataset, outcome, reason="": told.append((dataset, outcome, reason)))
    SqliteCompanyStore(str(path)).save(answer({"a": 1}))
    broken = path.with_name("broken.sqlite")
    broken.write_bytes(b"not a database" * 100)
    SqliteCompanyStore(str(broken)).latest("AAA", Part.PROFILE)
    assert told == [("equity.company_store", Outcome.OK, ""), ("equity.company_store", Outcome.FAILED, "DatabaseError")]


def test_a_damaged_file_or_content_costs_only_the_copy(path):
    store = SqliteCompanyStore(str(path))
    store.save(answer({"not for JSON": object()}))
    assert store.latest("AAA", Part.PROFILE) is None
    store.save(answer({"a": 1}))
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE company_answers SET content_gz = x'00'")
    assert store.latest("AAA", Part.PROFILE) is None
    broken = path.with_name("broken.sqlite")
    broken.write_bytes(b"not a database" * 100)
    store = SqliteCompanyStore(str(broken))
    store.save(answer({"a": 1}))
    assert store.latest("AAA", Part.PROFILE) is None


@pytest.mark.parametrize("original", [
    table("2026-03-31", "2025-12-31", **{"Total Revenue": [1234567890123.0, 0.1 + 0.2], "Net Income": [NAN, -5.0]}),
    table("2026-03-31", A=[NAN]),
    pd.DataFrame(),
])
def test_a_table_comes_back_as_it_was(original):
    back = unpack(json.loads(json.dumps(pack(original))))
    pd.testing.assert_frame_equal(back, original, check_exact=True, check_freq=False)


def test_no_table_stays_no_table():
    assert (pack(None), unpack(None)) == (None, None)


@pytest.mark.parametrize("empty, currencies, whole", [
    ((), {"2026-03-31": "USD"}, True),
    ((), None, False),  # not read, unlike a company that names no currency
    ((), {}, True),
    (("cashflow",), {}, False),
    (("quarterly_financials",), {}, True),  # some companies report by the half year
])
def test_accounts_are_whole_when_the_years_and_the_currency_came(monkeypatch, empty, currencies, whole):
    names = (*yahoo_source.YEARLY, *yahoo_source.QUARTERLY)
    ticker = SimpleNamespace(**{n: pd.DataFrame() if n in empty else table("2026-03-31", A=[1.0]) for n in names})
    monkeypatch.setattr(yahoo_source.yf, "Ticker", lambda symbol, session: ticker)
    monkeypatch.setattr(yahoo_source, "fetch_currencies", lambda symbol, timeout: currencies)
    found = yahoo_source.YahooCompanySource().fetch("AAA", Part.STATEMENTS)
    assert (found.is_whole, found.content["currencies"]) == (whole, currencies)


@pytest.mark.parametrize("info, whole", [
    ({"quoteType": "EQUITY", "maxAge": 1}, True), ({"quoteType": "EQUITY"}, False), ({}, False),
])
def test_a_profile_is_whole_when_both_halves_came(monkeypatch, info, whole):
    monkeypatch.setattr(yahoo_source, "read_info", lambda symbol: info)
    assert yahoo_source.YahooCompanySource().fetch("AAA", Part.PROFILE).is_whole is whole


@pytest.mark.parametrize("part, tables, days, has_it", [
    (Part.STATEMENTS, {}, {}, True),
    (Part.STATEMENTS, {"quarterly_cashflow": "2026-06-30"}, {}, False),  # the cash flow of the newest quarter came later
    (Part.STATEMENTS, {"balance_sheet": "2024-12-31"}, {}, False),
    (Part.STATEMENTS, {"quarterly_financials": None}, {}, False),
    (Part.STATEMENTS, {}, {"mostRecentQuarter": None}, False),
    (Part.TRAILING, {}, {}, True),
    (Part.TRAILING, {"ttm_cashflow": "2026-06-30"}, {}, False),
])
def test_whether_the_accounts_have_the_newest_quarter(part, tables, days, has_it):
    newest = {**dict.fromkeys(yahoo_source.YEARLY, "2025-12-31"), **dict.fromkeys((*yahoo_source.QUARTERLY, *yahoo_source.TRAILING), "2026-09-26"), **tables}
    accounts = answer({name: day and {"dates": [f"{day}T00:00:00", "2020-01-01T00:00:00"]} for name, day in newest.items()}, part=part)
    seconds = {
        "mostRecentQuarter": datetime(2026, 9, 30, tzinfo=timezone.utc).timestamp(),
        "lastFiscalYearEnd": datetime(2025, 12, 31, tzinfo=timezone.utc).timestamp(), **days,
    }
    assert yahoo_source.has_the_newest_quarter(accounts, answer(seconds)) is has_it
