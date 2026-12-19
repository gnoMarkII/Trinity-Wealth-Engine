"""Yahoo Finance options fallback: parses into the Cboe snapshot shape and is used only when Cboe fails."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from tools.market.terminal_v2.adapters.yfinance_options_adapter import (
    FallbackOptionsChainAdapter,
    YFinanceOptionsAdapter,
)
from tools.market.terminal_v2.domain.errors import DataUnavailableError, ProviderError
from tools.market.terminal_v2.domain.models import OptionsChainSnapshot


def _frame(rows):
    return pd.DataFrame(rows)


def _fake_ticker():
    tk = MagicMock()
    tk.options = ("2026-12-26", "2027-01-02")
    tk.fast_info = {"lastPrice": 138.8}
    calls = _frame([{"contractSymbol": "NVDA261226C00140000", "openInterest": 1200, "volume": 50,
                     "bid": 3.1, "ask": 3.3, "lastPrice": 3.2, "impliedVolatility": 0.45}])
    puts = _frame([{"contractSymbol": "NVDA261226P00130000", "openInterest": float("nan"), "volume": 10,
                    "bid": 1.0, "ask": 1.2, "lastPrice": 1.1, "impliedVolatility": 0.0}])
    tk.option_chain.return_value = SimpleNamespace(calls=calls, puts=puts)
    return tk


def test_yahoo_chain_maps_to_snapshot_shape():
    with patch("tools.market.terminal_v2.adapters.yfinance_options_adapter.yf.Ticker", return_value=_fake_ticker()):
        snap = YFinanceOptionsAdapter(max_expiries=1).get_options_chain("NVDA")
    assert snap.source == "Yahoo Finance" and snap.underlying_price == 138.8
    call = next(c for c in snap.contracts if c.side == "call")
    put = next(c for c in snap.contracts if c.side == "put")
    assert (call.strike, call.expiry, call.open_interest, call.implied_volatility) == (140.0, "2026-12-26", 1200, 0.45)
    assert put.open_interest == 0 and put.implied_volatility is None  # NaN OI and 0 IV are "no data"


def test_yahoo_without_listed_options_is_unavailable():
    tk = MagicMock()
    tk.options = ()
    with patch("tools.market.terminal_v2.adapters.yfinance_options_adapter.yf.Ticker", return_value=tk):
        with pytest.raises(DataUnavailableError):
            YFinanceOptionsAdapter().get_options_chain("PTT")


def _snap(source):
    return OptionsChainSnapshot(underlying="NVDA", underlying_price=1.0, iv30_decimal=None, delay_minutes=15,
                                contracts=(), fetched_at=0.0, source=source)


def test_fallback_used_only_when_primary_fails():
    primary, fallback = MagicMock(), MagicMock()
    primary.get_options_chain.return_value = _snap("Cboe")
    assert FallbackOptionsChainAdapter(primary, fallback).get_options_chain("NVDA").source == "Cboe"
    fallback.get_options_chain.assert_not_called()

    primary.get_options_chain.side_effect = ProviderError("403 Forbidden", source="Cboe")
    fallback.get_options_chain.return_value = _snap("Yahoo Finance")
    assert FallbackOptionsChainAdapter(primary, fallback).get_options_chain("NVDA").source == "Yahoo Finance"


def test_when_both_fail_the_primary_error_is_raised():
    primary, fallback = MagicMock(), MagicMock()
    primary.get_options_chain.side_effect = ProviderError("403 Forbidden", source="Cboe")
    fallback.get_options_chain.side_effect = DataUnavailableError("none", source="Yahoo Finance")
    with pytest.raises(ProviderError, match="403"):
        FallbackOptionsChainAdapter(primary, fallback).get_options_chain("NVDA")


def test_bad_symbol_is_not_retried_on_the_fallback():
    primary, fallback = MagicMock(), MagicMock()
    primary.get_options_chain.side_effect = ProviderError("Empty symbol", source="Cboe", status_code=400)
    with pytest.raises(ProviderError):
        FallbackOptionsChainAdapter(primary, fallback).get_options_chain(" ")
    fallback.get_options_chain.assert_not_called()
