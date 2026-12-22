"""A Nasdaq outage is reported as an error, never as a stock without analyst coverage."""
from unittest.mock import MagicMock, patch

import pytest
import requests

import tools.market.terminal_v2.adapters.nasdaq_adapter as nasdaq
from tools.market.terminal_v2.domain.errors import ProviderError

_RATINGS = {"data": {"meanRatingType": "Buy", "ratingsSummary": "Based on 12 analysts", "brokerNames": []}}


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(nasdaq.time, "monotonic", lambda: now[0])
    return now


def _ok(payload):
    return MagicMock(status_code=200, json=lambda: payload)


def _ratings_only(url, **_):
    if url.endswith("/ratings"):
        return _ok(_RATINGS)
    raise requests.ReadTimeout("slow")


def test_outage_raises_pauses_all_symbols_then_recovers(clock):
    adapter = nasdaq.NasdaqHttpAdapter()
    with patch.object(nasdaq.requests, "get", side_effect=requests.ReadTimeout("slow")) as get:
        for symbol in ("NVDA", "NVDA", "MSFT"):
            with pytest.raises(ProviderError):
                adapter.fetch_earnings_consensus(symbol)
        assert get.call_count == 2  # one attempt, two endpoints
        get.side_effect = lambda url, **_: _ok(_RATINGS if url.endswith("/ratings") else {"data": None})
        clock[0] += nasdaq.NASDAQ_RETRY_SECONDS + 1
        assert adapter.fetch_earnings_consensus("NVDA").ratings.analyst_count == 12


def test_server_error_is_not_reported_as_no_coverage():
    response = MagicMock(status_code=503)
    response.raise_for_status.side_effect = requests.HTTPError("503")
    with patch.object(nasdaq.requests, "get", return_value=response), pytest.raises(ProviderError):
        nasdaq.NasdaqHttpAdapter().fetch_earnings_consensus("NVDA")


def test_half_an_answer_is_shown_but_retried_soon(clock):
    adapter = nasdaq.NasdaqHttpAdapter()
    with patch.object(nasdaq.requests, "get", side_effect=_ratings_only) as get:
        for _ in range(2):
            assert adapter.fetch_earnings_consensus("NVDA").coverage_status == "partial"
        assert get.call_count == 2
        clock[0] += nasdaq.NASDAQ_RETRY_SECONDS + 1
        adapter.fetch_earnings_consensus("NVDA")
        assert get.call_count == 4


def test_symbol_without_data_is_cached_as_no_coverage():
    adapter = nasdaq.NasdaqHttpAdapter()
    with patch.object(nasdaq.requests, "get", return_value=_ok({"data": None})) as get:
        for _ in range(2):
            assert adapter.fetch_earnings_consensus("TINY").coverage_status == "no_coverage"
        assert get.call_count == 2
