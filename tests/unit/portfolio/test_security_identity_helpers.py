"""Single source for exchange-suffix handling (core/portfolio/security_identity.py)."""
import pytest

from core.portfolio.security_identity import (
    bare_symbol,
    is_thai_listing_symbol,
    market_currency,
    resolve_market,
    resolve_security_identity,
    same_security,
    split_listing_suffix,
    symbol_lookup_variants,
)


@pytest.mark.parametrize("raw,expected", [
    ("PTT.BK", ("PTT", "TH")), ("ptt.bk ", ("PTT", "TH")), ("AAPL", ("AAPL", None)),
    ("BRK.B", ("BRK.B", None)), (".BK", (".BK", None)), ("", ("", None)), (None, ("", None)),
    ("XBKK", ("XBKK", None)),
])
def test_split_listing_suffix(raw, expected):
    assert split_listing_suffix(raw) == expected


def test_bare_symbol_only_strips_trailing_suffix():
    assert bare_symbol("PTT.BK") == "PTT"
    assert bare_symbol("A.BKX") == "A.BKX"  # str.replace would have mangled this
    assert is_thai_listing_symbol("CPALL.BK") and not is_thai_listing_symbol("CPALL")


@pytest.mark.parametrize("sym,hint,expected", [
    ("PTT", "TH", "TH"), ("PTT", "SET", "TH"), ("AAPL", "us", "US"),
    ("PTT.BK", None, "TH"), ("PTT", None, "TH"),  # curated SET list
    ("CPNREIT", None, "TH"), ("AAPL", None, None), ("ZZZZ", None, None),
    ("PTT.BK", "US", "TH"),  # a typed exchange suffix beats a (often defaulted) hint
    ("ZZZ", "TH", "TH"),
])
def test_resolve_market(sym, hint, expected):
    assert resolve_market(sym, hint) == expected


def test_market_currency():
    assert market_currency("TH") == "THB"
    assert market_currency("US") == "USD"
    assert market_currency(None) == "USD"


def test_symbol_lookup_variants():
    assert symbol_lookup_variants("PTT.BK") == ["PTT.BK", "PTT"]
    assert symbol_lookup_variants("PTT") == ["PTT"]  # no suffix, no hint -> no guessing
    assert symbol_lookup_variants("PTT", market="TH") == ["PTT", "PTT.BK"]
    assert symbol_lookup_variants("ZZZ", market="TH") == ["ZZZ", "ZZZ.BK"]
    assert symbol_lookup_variants("AAPL") == ["AAPL"]
    assert symbol_lookup_variants("") == []


def test_same_security():
    assert same_security("PTT", "ptt.bk")
    assert not same_security("PTT", "PTTEP")
    assert not same_security("", "")


def test_resolve_security_identity_honours_hint_and_suffix():
    assert resolve_security_identity("PTT.BK").security_id == "TH:PTT"
    assert resolve_security_identity("ZZZ", market="TH").security_id == "TH:ZZZ"
    assert resolve_security_identity("PTT").market == "TH"
    assert resolve_security_identity("AAPL").market == "US"


@pytest.mark.parametrize(
    ("ticker", "market"),
    [("ROG.SW", "GLOBAL"), ("005930.KS", "GLOBAL"), ("2317.TW", "GLOBAL"), ("RELIANCE.NS", "GLOBAL"), ("BRK.B", "US"), ("ROG", "US")],
)
def test_foreign_listings_are_not_us_stocks(ticker, market):
    assert resolve_security_identity(ticker).market == market
