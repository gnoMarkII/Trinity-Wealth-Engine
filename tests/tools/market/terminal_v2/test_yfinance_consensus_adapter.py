"""Yahoo's earnings and ratings fill the consensus card; an outage is an error, never "no coverage"."""
from unittest.mock import MagicMock, PropertyMock, patch

import pandas as pd
import pytest

from tools.market.terminal_v2.adapters import yfinance_consensus_adapter as module
from tools.market.terminal_v2.domain.errors import ProviderError

HISTORY = pd.DataFrame(
    {"epsActual": [2.22, 2.68, float("nan")], "epsEstimate": [2.09, 2.48, 2.9],
     "surprisePercent": [0.0616, 0.0828, float("nan")]},
    index=pd.to_datetime(["2026-07-31", "2026-10-31", "2027-01-31"]),
)
INFO = {"quoteType": "EQUITY", "recommendationKey": "strong_buy", "numberOfAnalystOpinions": 59}


def _stock(history=HISTORY, info=INFO):
    stock = MagicMock()
    stock.get_earnings_history.side_effect = history if isinstance(history, Exception) else lambda: history
    kind = {"side_effect": info} if isinstance(info, Exception) else {"return_value": info}
    type(stock).info = PropertyMock(**kind)
    return stock


def _fetch(stock, adapter=None):
    with patch.object(module.yf, "Ticker", return_value=stock):
        return (adapter or module.YFinanceConsensusAdapter()).fetch_earnings_consensus("nvda")


def test_newest_reported_quarter_first_with_surprise_in_percent():
    snap = _fetch(_stock())
    assert (snap.symbol, snap.coverage_status, snap.source) == ("NVDA", "full", "Yahoo Finance")
    assert [(s.fiscal_quarter_end, s.eps, s.surprise_pct) for s in snap.surprise_history] == [
        ("Oct 2026", 2.68, 8.28), ("Jul 2026", 2.22, 6.16),
    ]
    assert (snap.ratings.consensus, snap.ratings.analyst_count) == ("Strong Buy", 59)


def test_company_nobody_follows_has_no_coverage():
    snap = _fetch(_stock(pd.DataFrame(), {"quoteType": "EQUITY", "recommendationKey": "none"}))
    assert (snap.coverage_status, snap.ratings, snap.surprise_history) == ("no_coverage", None, ())


@pytest.mark.parametrize("info", [RuntimeError("429"), {}])
def test_outage_is_an_error(info):
    with pytest.raises(ProviderError):
        _fetch(_stock(RuntimeError("429"), info))


def test_half_an_answer_is_kept_only_briefly():
    adapter = module.YFinanceConsensusAdapter()
    with patch.object(adapter._cache, "set", wraps=adapter._cache.set) as keep:
        assert _fetch(_stock(RuntimeError("429")), adapter).coverage_status == "partial"
    assert keep.call_args.kwargs["ttl_seconds"] == module.PARTIAL_TTL_SECONDS
