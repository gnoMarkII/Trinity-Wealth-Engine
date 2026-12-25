"""Yahoo Finance options parse into the snapshot the calculations use."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from tools.market.terminal_v2.adapters.yfinance_options_adapter import YFinanceOptionsAdapter
from tools.market.terminal_v2.domain.errors import DataUnavailableError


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


def test_yahoo_placeholder_volatility_is_missing_not_zero():
    tk = _fake_ticker()
    tk.option_chain.return_value.calls["impliedVolatility"] = 1.0000000000000003e-05
    with patch("tools.market.terminal_v2.adapters.yfinance_options_adapter.yf.Ticker", return_value=tk):
        snap = YFinanceOptionsAdapter(max_expiries=1).get_options_chain("NVDA")
    call = next(c for c in snap.contracts if c.side == "call")
    assert call.implied_volatility is None and call.open_interest == 1200


def test_yahoo_without_listed_options_is_unavailable():
    tk = MagicMock()
    tk.options = ()
    with patch("tools.market.terminal_v2.adapters.yfinance_options_adapter.yf.Ticker", return_value=tk):
        with pytest.raises(DataUnavailableError):
            YFinanceOptionsAdapter().get_options_chain("PTT")
