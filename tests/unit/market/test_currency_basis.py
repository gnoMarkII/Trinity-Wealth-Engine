"""Reporting-currency basis: statement currency detection and fail-closed states."""
from decimal import Decimal

from core.equity_analytics.currency_basis import resolve_currency_basis


def test_same_currency_keeps_unit_factors():
    b = resolve_currency_basis("USD", "USD", None, 100.0, 100.0)
    assert b.status == "same"
    assert b.info_factor == Decimal("1") and b.statement_factor == Decimal("1")
    assert b.is_usable


def test_adr_statements_in_financial_currency_are_converted():
    # TSM: statements and info both TWD, quoted in USD (live 2026-12-19 values).
    b = resolve_currency_basis("USD", "TWD", 0.030212, 4944817423000, 4944817553408)
    assert b.status == "converted"
    assert b.statement_currency == "financial"
    assert b.info_factor == Decimal("0.030212")
    assert b.statement_factor == Decimal("0.030212")


def test_statements_already_in_trading_currency_only_convert_info():
    # PTTEP: statements THB, info USD, quoted in THB.
    b = resolve_currency_basis("THB", "USD", 34.03, 331992023000, 10232424448)
    assert b.status == "converted"
    assert b.statement_currency == "trading"
    assert b.info_factor == Decimal("34.03")
    assert b.statement_factor == Decimal("1")


def test_missing_fx_fails_closed():
    b = resolve_currency_basis("USD", "TWD", None, 1.0, 1.0)
    assert b.status == "fx_unavailable"
    assert not b.is_usable
    assert b.statement_factor is None


def test_missing_ttm_revenue_is_unknown():
    b = resolve_currency_basis("USD", "TWD", 0.03, None, 4944817553408)
    assert b.status == "statement_currency_unknown"
    assert not b.is_usable


def test_ratio_matching_neither_currency_is_unknown():
    b = resolve_currency_basis("THB", "USD", 34.0, 200.0, 10.0)  # ratio 20
    assert b.status == "statement_currency_unknown"
    assert not b.is_usable


def test_fx_near_parity_cannot_prove_trading_currency():
    # EUR/USD-like pair: a ratio near the FX rate is too close to parity to trust.
    b = resolve_currency_basis("USD", "EUR", 1.08, 108.0, 100.0)
    assert b.status == "statement_currency_unknown"


def test_fx_near_parity_still_detects_exact_financial_match():
    b = resolve_currency_basis("USD", "EUR", 1.08, 100.0, 100.4)
    assert b.status == "converted"
    assert b.statement_currency == "financial"


def test_unreported_financial_currency_is_assumed_trading_but_marked():
    b = resolve_currency_basis("USD", None, None, None, None)
    assert b.status == "financial_currency_unreported"
    assert b.is_usable
    assert b.info_factor == Decimal("1")
