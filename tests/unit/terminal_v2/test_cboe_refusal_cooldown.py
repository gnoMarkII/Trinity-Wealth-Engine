"""A Cboe refusal pauses further requests; other failures and later recovery are unaffected."""
from unittest.mock import MagicMock, patch

import pytest

import tools.market.terminal_v2.adapters.cboe_options_adapter as cboe
from tools.market.terminal_v2.adapters.yfinance_options_adapter import FallbackOptionsChainAdapter
from tools.market.terminal_v2.domain.errors import ProviderError


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(cboe.time, "monotonic", lambda: now[0])
    return now


def _response(status, payload=None):
    response = MagicMock(status_code=status)
    response.json.return_value = payload or {"data": {"current_price": 10, "options": []}}
    response.raise_for_status.side_effect = None if status < 400 else RuntimeError(f"HTTP {status}")
    return response


@pytest.mark.parametrize("status", [403, 429])
def test_refusal_skips_cboe_for_all_symbols_then_retries(clock, status):
    fallback = MagicMock()
    fallback.get_options_chain.return_value.source = "Yahoo Finance"
    adapter = FallbackOptionsChainAdapter(cboe.CboeOptionsAdapter(), fallback)
    with patch.object(cboe.requests, "get", return_value=_response(status)) as get:
        for symbol in ("NVDA", "NVDA", "PLTR"):
            assert adapter.get_options_chain(symbol).source == "Yahoo Finance"
        assert get.call_count == 1
        get.return_value = _response(200)
        clock[0] += cboe.CBOE_REFUSAL_COOLDOWN_SECONDS + 1
        assert adapter.get_options_chain("NVDA").source == "Cboe"
        assert get.call_count == 2


@pytest.mark.parametrize("status", [404, 500])
def test_other_failures_do_not_pause_cboe(clock, status):
    adapter = cboe.CboeOptionsAdapter()
    with patch.object(cboe.requests, "get", return_value=_response(status)) as get:
        for symbol in ("AAA", "BBB"):
            with pytest.raises(ProviderError):
                adapter.get_options_chain(symbol)
        assert get.call_count == 2


def test_refusal_does_not_expose_an_upstream_403_when_yahoo_fails_too(clock):
    fallback = MagicMock()
    fallback.get_options_chain.side_effect = RuntimeError("Yahoo down")
    adapter = FallbackOptionsChainAdapter(cboe.CboeOptionsAdapter(), fallback)
    with patch.object(cboe.requests, "get", return_value=_response(403)):
        for _ in range(2):
            with pytest.raises(ProviderError) as error:
                adapter.get_options_chain("NVDA")
            assert error.value.status_code is None  # the router answers 503
