"""FX quotes without fallback and trading-currency normalisation of fundamentals."""
from datetime import date
from decimal import Decimal
from typing import Optional

import pandas as pd
import pytest

from tools.market.financial_autopsy import FinancialAutopsyPeriod, FinancialAutopsySnapshot
from tools.market.fundamentals_currency import normalize_fundamentals
from tools.market.fx_quote import FxQuote, fetch_fx_close


def _history(rows):
    idx = pd.to_datetime([d for d, _ in rows])
    return pd.DataFrame({"Close": [v for _, v in rows]}, index=idx)


class TestFetchFxClose:
    def test_returns_latest_close_as_decimal(self):
        q = fetch_fx_close(
            "TWD", "USD", today=date(2026, 12, 19),
            history_getter=lambda s, p: _history([("2026-12-17", 0.0301), ("2026-12-18", 0.0302)]),
        )
        assert q is not None
        assert q.rate == Decimal("0.0302")
        assert q.symbol == "TWDUSD=X" and q.as_of == "2026-12-18"

    def test_stale_quote_is_rejected(self):
        q = fetch_fx_close(
            "TWD", "USD", today=date(2026, 12, 19),
            history_getter=lambda s, p: _history([("2026-12-01", 0.03)]),
        )
        assert q is None

    def test_provider_error_returns_none_not_a_fallback(self):
        def boom(s, p):
            raise RuntimeError("rate limited")
        assert fetch_fx_close("TWD", "USD", history_getter=boom) is None

    def test_non_positive_rate_is_rejected(self):
        q = fetch_fx_close(
            "TWD", "USD", today=date(2026, 12, 19),
            history_getter=lambda s, p: _history([("2026-12-18", 0.0)]),
        )
        assert q is None


def _snapshot(revenue_ttm, fcf_ttm, currency="USD"):
    ttm = FinancialAutopsyPeriod(fiscal_period_end="2026-09-30 (TTM)", total_revenue=revenue_ttm,
                                 free_cash_flow=fcf_ttm, period_type="ttm")
    annual = FinancialAutopsyPeriod(fiscal_period_end="2025-12-31", total_revenue=revenue_ttm * 0.8,
                                    free_cash_flow=fcf_ttm * 0.7, total_debt=1000.0, shares_outstanding=10.0,
                                    payout_ratio_pct=40.0, period_type="annual")
    return FinancialAutopsySnapshot(ticker="X", provider_symbol="X", market="US", currency=currency,
                                    unit="raw", source="t", source_tier="primary_best_effort",
                                    periods=[annual], ttm_period=ttm, health_summary="",
                                    retrieval_timestamp="2026-12-19T00:00:00+00:00")


def _fx(rate):
    return lambda a, b: FxQuote(a, b, Decimal(str(rate)), "2026-12-18", f"{a}{b}=X")


class TestNormalizeFundamentals:
    def test_adr_converts_info_and_statements_and_drops_mixed_ratios(self):
        info = {"currency": "USD", "financialCurrency": "TWD", "totalRevenue": 1000.0,
                "freeCashflow": 300.0, "totalDebt": 200.0, "totalCash": 500.0,
                "enterpriseToEbitda": 3.3, "priceToBook": 68.0, "bookValue": 5.2, "trailingPE": 23.0}
        n = normalize_fundamentals(info, _snapshot(1000.0, 400.0), "USD", fx_fetcher=_fx(0.03))
        assert n.basis.status == "converted" and n.flag == "currency_converted:fundamentals"
        assert n.info["freeCashflow"] == pytest.approx(9.0)
        assert n.info["totalCash"] == pytest.approx(15.0)
        assert n.autopsy.ttm_period.free_cash_flow == pytest.approx(12.0)
        assert n.autopsy.periods[0].total_debt == pytest.approx(30.0)
        # Ratios and counts are not money: unchanged.
        assert n.autopsy.periods[0].shares_outstanding == 10.0
        assert n.autopsy.periods[0].payout_ratio_pct == 40.0
        assert n.info["trailingPE"] == 23.0
        for key in ("enterpriseToEbitda", "priceToBook", "bookValue"):
            assert key not in n.info
        assert n.metric_basis()["fx_pair"] == "TWDUSD=X"

    def test_statements_in_trading_currency_convert_info_only(self):
        info = {"currency": "THB", "financialCurrency": "USD", "totalRevenue": 10.0, "totalDebt": 4.0}
        n = normalize_fundamentals(info, _snapshot(330.0, 45.0, currency="THB"), "THB", fx_fetcher=_fx(34.0))
        assert n.basis.statement_currency == "trading"
        assert n.info["totalDebt"] == pytest.approx(136.0)
        assert n.autopsy.ttm_period.free_cash_flow == pytest.approx(45.0)
        assert n.metric_basis()["statement_currency"] == "THB"

    def test_fx_unavailable_blocks_and_keeps_raw_values(self):
        info = {"currency": "USD", "financialCurrency": "TWD", "totalRevenue": 1000.0, "freeCashflow": 300.0,
                "enterpriseToEbitda": 3.3}
        n = normalize_fundamentals(info, _snapshot(1000.0, 400.0), "USD", fx_fetcher=lambda a, b: None)
        assert not n.basis.is_usable
        assert n.flag == "currency_mismatch_fx_unavailable:fundamentals"
        assert n.info["freeCashflow"] == 300.0
        assert "enterpriseToEbitda" not in n.info

    def test_same_currency_is_untouched_and_never_fetches_fx(self):
        def no_fetch(a, b):
            raise AssertionError("FX must not be fetched for same-currency names")
        info = {"currency": "USD", "financialCurrency": "USD", "freeCashflow": 300.0, "priceToBook": 40.0}
        snap = _snapshot(1000.0, 400.0)
        n = normalize_fundamentals(info, snap, "USD", fx_fetcher=no_fetch)
        assert n.basis.status == "same" and n.flag is None
        assert n.info == info
        assert n.autopsy is snap


def test_every_amount_of_a_period_is_converted():
    """A new amount left out of the list would stay in the accounts' currency while the rest is converted."""
    from tools.market.fundamentals_currency import PERIOD_MONEY_FIELDS

    amounts = {name for name, f in FinancialAutopsyPeriod.model_fields.items() if f.annotation == Optional[float]}
    assert amounts - set(PERIOD_MONEY_FIELDS) == {"payout_ratio_pct", "shares_outstanding"}
