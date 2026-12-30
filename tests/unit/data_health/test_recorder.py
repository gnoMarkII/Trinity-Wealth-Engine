from urllib.error import HTTPError

import pytest

from core.data_health import Outcome, check, report, report_cached, set_sink, watched
from core.data_health.recorder import reason_of


@pytest.fixture
def notes():
    got = []
    set_sink(got.append)
    yield got
    set_sink(None)


def short(notes):
    return [(n.dataset, n.outcome.value, n.item, n.reason) for n in notes]


def test_a_failure_is_noted_and_still_raised_without_its_message(notes):
    with pytest.raises(ConnectionError), check("macro.fred", "dgs10"):
        raise ConnectionError("https://api.example/?api_key=SECRET")
    assert short(notes) == [("macro.fred", "failed", "DGS10", "ConnectionError")]


def test_the_http_status_is_found_behind_a_wrapping_error(notes):
    class Answer:
        status_code = 503

    original = OSError("x")
    original.response = Answer()
    with pytest.raises(RuntimeError), check("macro.fred"):
        raise RuntimeError("wrapped") from original
    assert notes[0].reason == "HTTP 503"


def test_watched_functions_name_their_item_and_notice_empty_answers(notes):
    @watched("equity.quotes", item="symbol")
    def fetch(market, symbol="SPY"):
        return {} if symbol == "NONE" else {"price": 1}

    assert fetch("US", "aapl") == {"price": 1}
    fetch("US", symbol="NONE")
    assert short(notes) == [("equity.quotes", "ok", "AAPL", ""), ("equity.quotes", "empty", "NONE", "")]


def test_no_dividends_says_nothing_about_the_source(notes):
    report("portfolio.dividends", Outcome.EMPTY, "BRK-B")
    assert notes == []


def test_fields_that_hold_nothing_are_an_empty_answer(notes):
    for answer in ({"trailingPegRatio": None}, ({}, None, None), {"price": 0}):
        with check("equity.quotes") as c:
            c.got(answer)
    assert [n.outcome.value for n in notes] == ["empty", "empty", "ok"]


def test_recording_trouble_never_reaches_the_caller():
    tried = []

    def broken(note):
        tried.append(note.dataset)
        raise RuntimeError("disk full")

    set_sink(broken)
    try:
        with check("macro.fred"):
            pass
        report("no.such.dataset", Outcome.OK)
    finally:
        set_sink(None)
    assert tried == ["macro.fred"]


def test_shared_cache_keys_find_their_dataset(notes):
    report_cached("fred:csv:DGS10", Outcome.OK)
    report_cached("bis:policy_rates:2026-12-24", Outcome.OK)
    report_cached("AAPL", Outcome.OK)
    assert [(n.dataset, n.item) for n in notes] == [("macro.fred_csv", "DGS10"), ("macro.policy_rates", "")]


def test_the_status_of_a_plain_urllib_error_is_kept():
    assert reason_of(HTTPError("https://example.com", 503, "down", None, None)) == "HTTP 503"


@pytest.mark.parametrize(("dataset", "outcome"), [
    ("digest.channels", "failed"), ("digest.feeds", "failed"), ("macro.thai_debt", "failed"), ("equity.estimates", "empty"),
])
def test_an_address_the_app_chose_that_is_gone_is_a_failure(notes, dataset, outcome):
    with pytest.raises(HTTPError), check(dataset, "x"):
        raise HTTPError("https://example.com", 404, "gone", None, None)
    assert [n.outcome.value for n in notes] == [outcome]


def test_looking_up_names_yahoo_does_not_know_says_nothing_about_yahoo(notes):
    for name in ("K-FIXED", "FUND1", "FUND2", "FUND3", "FUND4", "FUND5"):
        report("equity.insiders", Outcome.EMPTY, name)
    assert notes == []
    report("equity.insiders", Outcome.FAILED, "NVDA", "Timeout")
    assert [n.item for n in notes] == ["NVDA"]
