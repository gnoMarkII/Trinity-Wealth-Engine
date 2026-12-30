"""Company data of which Yahoo refused a half."""
from unittest.mock import patch

import pytest

from tools.market import company_facts_source as source, yahoo_session
from tools.market.yahoo_session import read_info

WHOLE = {"quoteType": "EQUITY", "maxAge": 86400, "totalDebt": 5}
HALF = {"quoteType": "EQUITY", "currentPrice": 10}


@pytest.fixture
def asked(monkeypatch):
    """Give the answers in turn; an exception is raised as yfinance does."""
    waits = []
    monkeypatch.setattr(yahoo_session.time, "sleep", waits.append)

    def answer(*answers):
        left = list(answers)

        class Ticker:
            def __init__(self, symbol):
                assert symbol == "AAA"

            @property
            def info(self):
                found = left.pop(0)
                if isinstance(found, Exception):
                    raise found
                return found

        monkeypatch.setattr("yfinance.Ticker", Ticker)
        return waits

    return answer


@pytest.mark.parametrize("answers, waits", [
    ([WHOLE], 0), ([HALF, WHOLE], 1), ([TypeError("NoneType"), HALF, WHOLE], 2),
])
def test_a_refused_half_is_asked_for_again(asked, answers, waits):
    waited = asked(*answers)
    assert read_info("AAA") == WHOLE
    assert len(waited) == waits


def test_a_half_is_better_than_nothing_after_the_last_try(asked):
    assert len(asked(HALF, HALF, HALF)) == 0
    assert read_info("AAA") == HALF


@pytest.mark.parametrize("nothing", [{}, {"trailingPegRatio": None}, None])
def test_an_unknown_symbol_is_asked_for_once(asked, nothing):
    waited = asked(nothing)
    assert read_info("AAA") == (nothing or {}) and waited == []


def test_other_failures_are_not_hidden(asked):
    asked(ConnectionError("down"))
    with pytest.raises(ConnectionError):
        read_info("AAA")
    asked(TypeError(), TypeError(), TypeError())
    with pytest.raises(TypeError):
        read_info("AAA")


def test_a_half_is_not_kept_for_hours():
    source._INFO_CACHE.clear()
    with patch.object(source, "_yf_info", side_effect=[HALF, WHOLE]) as ask:
        assert [source.get_company_info("AAA") for _ in range(3)] == [HALF, WHOLE, WHOLE]
    source._INFO_CACHE.clear()
    assert ask.call_count == 2
