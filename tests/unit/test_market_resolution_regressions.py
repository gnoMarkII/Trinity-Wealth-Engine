"""Regressions: market/currency no longer inferred from a '.BK' suffix alone.

A Thai ticker stored bare ("PTT") used to be treated as US wherever code tested
``endswith(".BK")``; these callers now go through core.portfolio.security_identity.
"""
from types import SimpleNamespace

from core.portfolio_advisory.guardrails import (
    resolve_holding_currency_and_market,
    verify_ticker_market_identity,
)
from core.roundtable.settlement import default_benchmark_for_ticker
from tools.market.portfolio_action_engine import _norm_ticker_key


def test_settlement_benchmark_uses_market_not_suffix():
    assert default_benchmark_for_ticker("PTT.BK") == "^SET.BK"
    assert default_benchmark_for_ticker("PTT") == "^SET.BK"  # was SPY
    assert default_benchmark_for_ticker("AAPL") == "SPY"


def test_guardrails_honour_holding_market_field():
    h = SimpleNamespace(symbol="ZZZ", asset_type="Stock", market="US", avg_cost_usd=None, avg_cost_thb=None)
    assert resolve_holding_currency_and_market(h) == ("US", "USD")
    h_th = SimpleNamespace(symbol="ZZZ.BK", asset_type="Stock", market=None, avg_cost_usd=10, avg_cost_thb=None)
    assert resolve_holding_currency_and_market(h_th) == ("TH", "THB")  # typed suffix is definitive
    fund = SimpleNamespace(symbol="SCBS&P500E", asset_type="Fund", market="US")
    assert resolve_holding_currency_and_market(fund) == ("TH", "THB")  # Thai fund rule unchanged


def test_identity_match_ignores_suffix_only():
    assert verify_ticker_market_identity("PTT", "TH", "PTT.BK", "TH")
    assert not verify_ticker_market_identity("PTT", "TH", "PTTEP.BK", "TH")
    assert not verify_ticker_market_identity("PTT", "TH", "PTT.BK", "US")


def test_norm_ticker_key_strips_only_trailing_suffix():
    assert _norm_ticker_key(" ptt.bk ") == "PTT"
    assert _norm_ticker_key("AAPL") == "AAPL"
