"""Unit tests สำหรับ tools/market/equity_quant_tool.py"""
import json
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from tools.market.asset_resolver import ResolvedAsset, AssetClass
from tools.market.financial_autopsy import (
    FinancialAutopsyFetchResult,
    FinancialAutopsySnapshot,
    FinancialAutopsyPeriod,
)
from tools.market.quant_engine import PriceSeriesQuality
from tools.market.company_facts_source import get_company_info
from tools.market.equity_quant_tool import compute_equity_quant_signals
from schemas.macro_schemas import MarketObservable
from tools.market.equity_flag_registry import EquityFlagCategory, categorize_equity_flag
from schemas.micro_quant_schemas import QuantSignals, SmartMoneyFlags


@pytest.fixture(autouse=True)
def _no_local_promise_ledger(monkeypatch):
    """Pipeline tests must not depend on earnings-call ledgers cached under data/ on this machine."""
    monkeypatch.setattr("tools.market.equity_analysis.inputs._management_credibility", lambda ticker: None)


def _resolved_asset(ticker="AAPL", market="US"):
    return ResolvedAsset(
        raw_symbol=ticker,
        provider_symbol=ticker,
        asset_class=AssetClass.STOCK_US,
        market=market,
        confidence="high",
        eligible_for_financial_autopsy=True,
    )


def _autopsy_result(ticker="AAPL", market="US", two_periods=False):
    periods = [
        FinancialAutopsyPeriod(
            fiscal_period_end="2026-06-30",
            free_cash_flow=500.0,
            total_debt=1000.0,
            total_revenue=5000.0,
            net_income=800.0,
            payout_ratio_pct=25.0,
            ebit=900.0,
            operating_income=850.0,
            interest_expense=50.0,
            tax_expense=150.0,
            income_before_tax=750.0,
            stock_based_compensation=40.0,
            source_tier="primary_best_effort",
            period_type="annual",
        )
    ]
    if two_periods:
        periods.append(
            FinancialAutopsyPeriod(
                fiscal_period_end="2025-06-30",
                free_cash_flow=400.0,
                total_debt=900.0,
                total_revenue=4000.0,
                net_income=600.0,
                source_tier="primary_best_effort",
                period_type="annual",
            )
        )
    snapshot = FinancialAutopsySnapshot(
        ticker=ticker,
        provider_symbol=ticker,
        market=market,
        currency="USD",
        unit="raw",
        retrieval_timestamp="2026-07-20 12:00:00",
        periods=periods,
        current_pe=18.0,
        source_tier="primary_best_effort",
        period_type="annual",
    )
    return FinancialAutopsyFetchResult(asset=_resolved_asset(ticker, market), status="success", snapshot=snapshot)


_VALID_QUALITY = PriceSeriesQuality(trading_days=100, is_valid=True)
_INVALID_QUALITY = PriceSeriesQuality(trading_days=5, is_valid=False, stale_reason="insufficient_trading_history")


class TestComputeEquityQuantSignalsHappyPath:
    @pytest.fixture(autouse=True)
    def _isolate_offline_providers(self, monkeypatch):
        """Isolate happy-path unit tests from live SEC Form 4, Nasdaq, and market network calls."""
        monkeypatch.setattr(
            "tools.market.equity_analysis.inputs.compute_canonical_insider_conviction",
            lambda *args, **kwargs: (None, []),
        )
        fake_terminal_service = MagicMock()
        fake_terminal_service.get_nasdaq_consensus.return_value = None
        monkeypatch.setattr(
            "tools.market.terminal_v2.bootstrap.get_terminal_data_service",
            lambda *args, **kwargs: fake_terminal_service,
        )
        monkeypatch.setattr(
            "tools.market.equity_analysis.inputs.compute_tactical_setup",
            lambda *args, **kwargs: (None, []),
        )
        monkeypatch.setattr(
            "tools.market.equity_analysis.inputs.extract_verified_earnings_guidance",
            lambda *args, **kwargs: (None, []),
        )
        monkeypatch.setattr(
            "tools.market.equity_analysis.inputs.load_latest_macro_regime_context",
            lambda: None,
        )

    @patch("tools.market.equity_analysis.inputs._get_price_history")
    @patch("tools.market.equity_analysis.inputs.compute_smart_money_flags")
    @patch("tools.market.equity_analysis.valuation.compute_dcf_valuation")
    @patch("tools.market.equity_analysis.inputs.load_latest_macro_observables")
    @patch("tools.market.equity_analysis.inputs.fetch_earnings_revision_data")
    @patch("tools.market.equity_analysis.inputs.compute_price_percentile")
    @patch("tools.market.equity_analysis.inputs.fetch_peer_metrics")
    @patch("tools.market.equity_analysis.inputs.compute_technical_indicators")
    @patch("tools.market.equity_analysis.inputs.compute_mdd")
    @patch("tools.market.equity_analysis.inputs.compute_volatility")
    @patch("tools.market.equity_analysis.inputs.compute_beta")
    @patch("tools.market.company_data.yahoo_source.read_info")
    @patch("tools.market.equity_analysis.inputs.get_financial_autopsy")
    @patch("tools.market.equity_analysis.inputs.resolve_asset")
    def test_returns_valid_quant_signals_json(
        self, mock_resolve, mock_autopsy, mock_info, mock_beta, mock_vol, mock_mdd, mock_tech, mock_peers, mock_pctile,
        mock_revisions, mock_macro_reg, mock_dcf, mock_smart_money, mock_history,
    ):
        mock_resolve.return_value = _resolved_asset()
        mock_autopsy.return_value = _autopsy_result(two_periods=True)
        dates = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=250, freq="B")
        n = len(dates)
        mock_history.return_value = pd.DataFrame({
            "Close": [200.0] * n,
            "High": [205.0] * n,
            "Low": [195.0] * n,
            "Open": [200.0] * n,
            "Volume": [5_000_000] * n,
        }, index=dates)
        mock_info.return_value = {
            "quoteType": "EQUITY", "maxAge": 1,
            "shortName": "Apple Inc.",
            "currency": "USD",
            "financialCurrency": "USD",
            "sector": "Technology",
            "trailingPE": 18.0,
            "priceToBook": 5.0,
            "enterpriseToEbitda": 12.0,
            "returnOnEquity": 0.25,
            "profitMargins": 0.18,
            "fiftyDayAverage": 190.0,
            "twoHundredDayAverage": 180.0,
            "currentPrice": 200.0,
            "targetMeanPrice": 220.0,
            "targetHighPrice": 240.0,
            "targetLowPrice": 190.0,
            "trailingAnnualDividendYield": 0.0200361234,  # -> 2.0%
            "debtToEquity": 50.0,  # 0.5x
            "currentRatio": 2.0,
            "averageVolume": 5_000_000,
            "averageVolume10Day": 6_000_000,
            "freeCashflow": 500.0,
            "marketCap": 10000.0,
            "operatingCashflow": 700.0,
            "ebitda": 1000.0,
            "totalDebt": 1000.0,
            "totalCash": 200.0,
            "totalStockholderEquity": 3000.0,
            "sharesOutstanding": 100.0,
            "netIncomeToCommon": 1000.0,
            "trailingEps": 10.0,
        }
        mock_beta.return_value = (1.2, _VALID_QUALITY)
        mock_vol.return_value = (28.5, _VALID_QUALITY)
        mock_mdd.return_value = (-18.0, _VALID_QUALITY)
        mock_tech.return_value = ({"rsi_14": 65.0, "macd": 1.2, "macd_signal_line": 0.9, "macd_signal": "bullish"}, _VALID_QUALITY)
        mock_peers.return_value = [{"symbol": "MSFT", "pe": 20.0}, {"symbol": "GOOGL", "pe": 22.0}]
        mock_pctile.return_value = (72.5, 1.1, _VALID_QUALITY)
        mock_revisions.return_value = (
            {"up_last_30d": 3, "down_last_30d": 1, "estimate_current": 9.0, "estimate_30d_ago": 8.5,
             "revenue_growth_next_year_pct": 8.0},
            None,
        )
        mock_macro_reg.return_value = {
            "obs_capm_erp": MarketObservable(
                observable_id="obs_capm_erp", asset_bucket="equities", region="US", indicator="CAPM ERP",
                value="4.62", unit="%", observed_at=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
                source_file="test", provider="test", is_valid=True,
            ),
            "obs_us_dgs10": MarketObservable(
                observable_id="obs_us_dgs10", asset_bucket="fixed_income", region="US", indicator="10-Year Treasury Yield",
                value="4.25", unit="%", observed_at=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
                source_file="test", provider="test", is_valid=True,
            ),
        }
        mock_dcf.return_value = (None, [])
        mock_smart_money.return_value = (SmartMoneyFlags(), [])

        result = compute_equity_quant_signals.invoke({"ticker": "AAPL", "market": "US"})
        assert not result.startswith("Error:")

        signals = QuantSignals.model_validate(json.loads(result))
        assert signals.ticker == "AAPL"
        assert signals.market == "US"
        assert signals.company_name == "Apple Inc."
        assert signals.beta == 1.2
        assert signals.volatility_pct == 28.5
        assert signals.mdd_pct == -18.0
        assert signals.value_score is not None
        assert signals.quality_score is not None
        assert signals.momentum_score is not None
        assert signals.upside_pct == 10.0  # mean target: (220-200)/200*100, not the high target
        assert signals.downside_pct == -5.0  # (190-200)/200*100

        # 5 Pillars ใหม่
        assert signals.revenue_growth_yoy_pct == 25.0  # (5000-4000)/4000*100
        assert signals.net_income_growth_yoy_pct == pytest.approx(33.33, abs=0.01)
        assert signals.growth_score is not None
        assert signals.dividend_yield_pct == 2.0
        assert signals.payout_ratio_pct == 25.0
        assert signals.dividend_score is not None
        assert signals.de_ratio_pct == 50.0
        assert signals.current_ratio == 2.0
        assert signals.solvency_score == 100.0
        assert signals.adtv_local_currency == 6_000_000 * 200.0  # ใช้ averageVolume10Day * currentPrice
        assert signals.composite_score is not None
        assert signals.peer_sector == "Technology"
        assert signals.peer_count == 2
        assert signals.peer_relative_score is not None
        assert signals.price_percentile_5y == 72.5
        assert signals.price_zscore_5y == 1.1
        assert signals.eps_revision_net_30d == 2
        assert signals.eps_estimate_change_30d_pct == pytest.approx(5.88, abs=0.01)
        assert signals.earnings_momentum_score is not None

        # Complete inputs: only informational model-shape notes may remain, no gaps or assumptions.
        assert all(
            categorize_equity_flag(f) == EquityFlagCategory.INFO for f in signals.data_quality_flags
        ), signals.data_quality_flags

    @patch("tools.market.equity_analysis.inputs.fetch_earnings_revision_data")
    @patch("tools.market.equity_analysis.inputs.compute_price_percentile")
    @patch("tools.market.equity_analysis.inputs.compute_technical_indicators")
    @patch("tools.market.equity_analysis.inputs.compute_mdd")
    @patch("tools.market.equity_analysis.inputs.compute_volatility")
    @patch("tools.market.equity_analysis.inputs.compute_beta")
    @patch("tools.market.company_data.yahoo_source.read_info")
    @patch("tools.market.equity_analysis.inputs.get_financial_autopsy")
    @patch("tools.market.equity_analysis.inputs.resolve_asset")
    def test_th_market_uses_set_benchmark_not_gspc(
        self, mock_resolve, mock_autopsy, mock_info, mock_beta, mock_vol, mock_mdd, mock_tech, mock_pctile,
        mock_revisions,
    ):
        mock_resolve.return_value = _resolved_asset(ticker="PTT", market="TH")
        mock_autopsy.return_value = _autopsy_result(ticker="PTT", market="TH")
        mock_info.return_value = {"currentPrice": 35.0}
        mock_beta.return_value = (0.9, _VALID_QUALITY)
        mock_vol.return_value = (None, _INVALID_QUALITY)
        mock_mdd.return_value = (None, _INVALID_QUALITY)
        mock_tech.return_value = (None, _INVALID_QUALITY)
        mock_pctile.return_value = (None, None, _INVALID_QUALITY)
        mock_revisions.return_value = (None, "missing_earnings_revision_data:earnings_momentum")

        compute_equity_quant_signals.invoke({"ticker": "PTT", "market": "TH"})

        mock_beta.assert_called_once_with("PTT", benchmark="^SET.BK")

    @patch("tools.market.equity_analysis.inputs.fetch_earnings_revision_data")
    @patch("tools.market.equity_analysis.inputs.compute_price_percentile")
    @patch("tools.market.equity_analysis.inputs.compute_technical_indicators")
    @patch("tools.market.equity_analysis.inputs.compute_mdd")
    @patch("tools.market.equity_analysis.inputs.compute_volatility")
    @patch("tools.market.equity_analysis.inputs.compute_beta")
    @patch("tools.market.company_data.yahoo_source.read_info")
    @patch("tools.market.equity_analysis.inputs.get_financial_autopsy")
    @patch("tools.market.equity_analysis.inputs.resolve_asset")
    def test_us_market_uses_gspc_benchmark(
        self, mock_resolve, mock_autopsy, mock_info, mock_beta, mock_vol, mock_mdd, mock_tech, mock_pctile,
        mock_revisions,
    ):
        mock_resolve.return_value = _resolved_asset()
        mock_autopsy.return_value = _autopsy_result()
        mock_info.return_value = {"currentPrice": 200.0}
        mock_beta.return_value = (1.0, _VALID_QUALITY)
        mock_vol.return_value = (None, _INVALID_QUALITY)
        mock_mdd.return_value = (None, _INVALID_QUALITY)
        mock_tech.return_value = (None, _INVALID_QUALITY)
        mock_pctile.return_value = (None, None, _INVALID_QUALITY)
        mock_revisions.return_value = (None, "missing_earnings_revision_data:earnings_momentum")

        compute_equity_quant_signals.invoke({"ticker": "AAPL", "market": "US"})

        mock_beta.assert_called_once_with("AAPL", benchmark="^GSPC")

    @patch("tools.market.equity_analysis.inputs.fetch_earnings_revision_data")
    @patch("tools.market.equity_analysis.inputs.compute_price_percentile")
    @patch("tools.market.equity_analysis.inputs.compute_technical_indicators")
    @patch("tools.market.equity_analysis.inputs.compute_mdd")
    @patch("tools.market.equity_analysis.inputs.compute_volatility")
    @patch("tools.market.equity_analysis.inputs.compute_beta")
    @patch("tools.market.company_data.yahoo_source.read_info")
    @patch("tools.market.equity_analysis.inputs.get_financial_autopsy")
    @patch("tools.market.equity_analysis.inputs.resolve_asset")
    def test_low_solvency_score_flagged_and_excluded_from_composite(
        self, mock_resolve, mock_autopsy, mock_info, mock_beta, mock_vol, mock_mdd, mock_tech, mock_pctile,
        mock_revisions,
    ):
        """solvency_score ต่ำต้องแนบ flag high_leverage_risk แต่ต้องไม่ทำให้ composite_score เปลี่ยนไป
        (solvency ไม่ได้ถูกใช้ในสูตร composite เลย)"""
        mock_resolve.return_value = _resolved_asset(ticker="LEVERAGED")
        mock_autopsy.return_value = _autopsy_result(ticker="LEVERAGED")
        info_high_leverage = {
            "quoteType": "EQUITY",  # a name without one is not asked for again at once
            "trailingPE": 18.0, "priceToBook": 5.0, "returnOnEquity": 0.25, "profitMargins": 0.18,
            "currentPrice": 200.0, "debtToEquity": 500.0, "currentRatio": 0.2,
        }
        info_low_leverage = dict(info_high_leverage, debtToEquity=50.0, currentRatio=2.0)
        mock_beta.return_value = (None, _INVALID_QUALITY)
        mock_vol.return_value = (None, _INVALID_QUALITY)
        mock_mdd.return_value = (None, _INVALID_QUALITY)
        mock_tech.return_value = (None, _INVALID_QUALITY)
        mock_pctile.return_value = (None, None, _INVALID_QUALITY)
        mock_revisions.return_value = (None, "missing_earnings_revision_data:earnings_momentum")

        mock_info.return_value = info_high_leverage
        result_high = compute_equity_quant_signals.invoke({"ticker": "LEVERAGED", "market": "US"})
        signals_high = QuantSignals.model_validate(json.loads(result_high))

        mock_info.return_value = info_low_leverage
        result_low = compute_equity_quant_signals.invoke({"ticker": "LEVERAGED", "market": "US"})
        signals_low = QuantSignals.model_validate(json.loads(result_low))

        assert signals_high.solvency_score < signals_low.solvency_score
        assert "high_leverage_risk:solvency" in signals_high.data_quality_flags
        # composite ต้องเท่ากันทั้งคู่ (value/quality/growth/momentum/dividend inputs เหมือนกันหมด)
        assert signals_high.composite_score == signals_low.composite_score

    @patch("tools.market.equity_analysis.inputs.fetch_earnings_revision_data", return_value=(None, "missing_earnings_revision_data:earnings_momentum"))
    @patch("tools.market.equity_analysis.inputs.compute_price_percentile", return_value=(None, None, _INVALID_QUALITY))
    @patch("tools.market.equity_analysis.inputs.compute_technical_indicators", return_value=(None, _INVALID_QUALITY))
    @patch("tools.market.equity_analysis.inputs.compute_mdd", return_value=(None, _INVALID_QUALITY))
    @patch("tools.market.equity_analysis.inputs.compute_volatility", return_value=(None, _INVALID_QUALITY))
    @patch("tools.market.equity_analysis.inputs.compute_beta", return_value=(None, _INVALID_QUALITY))
    @patch("tools.market.company_data.yahoo_source.read_info", return_value={"quoteType": "EQUITY", "currentPrice": 200.0})
    @patch("tools.market.equity_analysis.inputs.get_financial_autopsy")
    @patch("tools.market.equity_analysis.inputs.resolve_asset", return_value=_resolved_asset(ticker="COVERED"))
    def test_interest_coverage_is_of_the_last_four_quarters(self, mock_resolve, mock_autopsy, *_):
        accounts = _autopsy_result(ticker="COVERED")
        accounts.snapshot.ttm_period = FinancialAutopsyPeriod(
            fiscal_period_end="2026-09-30 (TTM)", operating_income=900.0, interest_expense=100.0,
        )
        mock_autopsy.return_value = accounts
        signals = json.loads(compute_equity_quant_signals.invoke({"ticker": "COVERED", "market": "US"}))
        assert signals["interest_coverage"] == 9.0  # the year: 850 over 50

    @patch("tools.market.equity_analysis.inputs.fetch_earnings_revision_data")
    @patch("tools.market.equity_analysis.inputs.compute_price_percentile")
    @patch("tools.market.equity_analysis.inputs.compute_technical_indicators")
    @patch("tools.market.equity_analysis.inputs.compute_mdd")
    @patch("tools.market.equity_analysis.inputs.compute_volatility")
    @patch("tools.market.equity_analysis.inputs.compute_beta")
    @patch("tools.market.company_data.yahoo_source.read_info")
    @patch("tools.market.equity_analysis.inputs.get_financial_autopsy")
    @patch("tools.market.equity_analysis.inputs.resolve_asset")
    def test_negative_pe_flags_instead_of_scoring(
        self, mock_resolve, mock_autopsy, mock_info, mock_beta, mock_vol, mock_mdd, mock_tech, mock_pctile,
        mock_revisions,
    ):
        mock_resolve.return_value = _resolved_asset(ticker="LOSSCO")
        autopsy = _autopsy_result(ticker="LOSSCO")
        autopsy.snapshot.current_pe = -5.0
        mock_autopsy.return_value = autopsy
        mock_info.return_value = {"trailingPE": -5.0}
        mock_beta.return_value = (None, _INVALID_QUALITY)
        mock_vol.return_value = (None, _INVALID_QUALITY)
        mock_mdd.return_value = (None, _INVALID_QUALITY)
        mock_tech.return_value = (None, _INVALID_QUALITY)
        mock_pctile.return_value = (None, None, _INVALID_QUALITY)
        mock_revisions.return_value = (None, "missing_earnings_revision_data:earnings_momentum")

        result = compute_equity_quant_signals.invoke({"ticker": "LOSSCO", "market": "US"})
        signals = QuantSignals.model_validate(json.loads(result))
        assert signals.value_score is None
        assert signals.momentum_score is None
        assert "negative_earnings:pe_undefined" in signals.data_quality_flags
        assert "insufficient_trading_history:beta" in signals.data_quality_flags
        assert "insufficient_trading_history:technical_indicators" in signals.data_quality_flags


    @patch("tools.market.equity_analysis.inputs.fetch_earnings_revision_data")
    @patch("tools.market.equity_analysis.inputs.compute_price_percentile")
    @patch("tools.market.equity_analysis.inputs.compute_technical_indicators")
    @patch("tools.market.equity_analysis.inputs.compute_mdd")
    @patch("tools.market.equity_analysis.inputs.compute_volatility")
    @patch("tools.market.equity_analysis.inputs.compute_beta")
    @patch("tools.market.company_data.yahoo_source.read_info")
    @patch("tools.market.equity_analysis.inputs.get_financial_autopsy")
    @patch("tools.market.equity_analysis.inputs.resolve_asset")
    def test_zero_pe_is_kept_and_not_replaced_by_another_source(
        self, mock_resolve, mock_autopsy, mock_info, mock_beta, mock_vol, mock_mdd, mock_tech, mock_pctile,
        mock_revisions,
    ):
        """P/E 0.0 เป็นค่า falsy ใน Python — ต้องไม่ถูกมองข้ามไปใช้ค่าอื่นแทน และ P/E มาจากทางเข้าเดียว"""
        mock_resolve.return_value = _resolved_asset(ticker="ZEROPE")
        autopsy = _autopsy_result(ticker="ZEROPE")
        autopsy.snapshot.current_pe = 15.0
        mock_autopsy.return_value = autopsy
        mock_info.return_value = {"trailingPE": 0.0}
        mock_beta.return_value = (None, _INVALID_QUALITY)
        mock_vol.return_value = (None, _INVALID_QUALITY)
        mock_mdd.return_value = (None, _INVALID_QUALITY)
        mock_tech.return_value = (None, _INVALID_QUALITY)
        mock_pctile.return_value = (None, None, _INVALID_QUALITY)
        mock_revisions.return_value = (None, "missing_earnings_revision_data:earnings_momentum")

        result = compute_equity_quant_signals.invoke({"ticker": "ZEROPE", "market": "US"})
        signals = QuantSignals.model_validate(json.loads(result))
        assert (signals.pe_ratio, signals.value_score) == (0.0, None)
        assert "negative_earnings:pe_undefined" in signals.data_quality_flags


class TestGetInfoCached:
    def test_caches_successful_result(self):
        with patch("tools.market.company_data.yahoo_source.read_info") as mock_yf_info:
            mock_yf_info.return_value = {"shortName": "Test Co", "quoteType": "EQUITY", "maxAge": 1}
            result1 = get_company_info("TESTCO")
            result2 = get_company_info("TESTCO")
            assert result1 == {"shortName": "Test Co", "quoteType": "EQUITY", "maxAge": 1}
            assert result2 == {"shortName": "Test Co", "quoteType": "EQUITY", "maxAge": 1}
            mock_yf_info.assert_called_once()

    def test_caches_failure_short_ttl(self):
        with patch("tools.market.company_data.yahoo_source.read_info") as mock_yf_info:
            mock_yf_info.side_effect = RuntimeError("network down")
            with pytest.raises(Exception):
                get_company_info("BADCO")
            with pytest.raises(Exception):
                get_company_info("BADCO")
            mock_yf_info.assert_called_once()


class TestComputeEquityQuantSignalsErrorPath:
    @patch("tools.market.equity_analysis.inputs.resolve_asset")
    def test_exception_returns_error_string_not_raise(self, mock_resolve):
        mock_resolve.side_effect = RuntimeError("boom")
        result = compute_equity_quant_signals.invoke({"ticker": "BROKEN", "market": "US"})
        assert "QUANT_EXECUTION_ERROR" in result or result.startswith("Error:")


class TestDuPontAndSloanAutopsyIntegration:
    """W05: Exercise DuPont/Sloan through real FinancialAutopsyPeriod models & verify provenance/flags."""

    def _run_with_periods(self, monkeypatch, periods):
        monkeypatch.setattr(
            "tools.market.equity_analysis.inputs.resolve_asset",
            lambda ticker, market_hint="US": _resolved_asset(ticker, market_hint),
        )
        snapshot = FinancialAutopsySnapshot(
            ticker="DUPONTCO",
            provider_symbol="DUPONTCO",
            market="US",
            currency="USD",
            unit="raw",
            retrieval_timestamp="2026-07-20 12:00:00",
            periods=periods,
            current_pe=15.0,
            source_tier="primary_best_effort",
            period_type=periods[0].period_type if periods else "annual",
        )
        monkeypatch.setattr(
            "tools.market.equity_analysis.inputs.get_financial_autopsy",
            lambda resolved: FinancialAutopsyFetchResult(asset=resolved, status="success", snapshot=snapshot),
        )
        monkeypatch.setattr(
            "tools.market.company_data.yahoo_source.read_info",
            lambda sym: {"shortName": "DuPont Co", "currentPrice": 100.0, "numberOfAnalystOpinions": 5},
        )
        monkeypatch.setattr("tools.market.equity_analysis.inputs._get_price_history", lambda *args, **kwargs: pd.DataFrame())
        monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_beta", lambda *args, **kwargs: (1.0, _VALID_QUALITY))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_volatility", lambda *args, **kwargs: (20.0, _VALID_QUALITY))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_mdd", lambda *args, **kwargs: (-10.0, _VALID_QUALITY))
        monkeypatch.setattr(
            "tools.market.equity_analysis.inputs.compute_technical_indicators",
            lambda *args, **kwargs: ({"rsi_14": 50.0, "macd_signal": "neutral"}, _VALID_QUALITY),
        )
        monkeypatch.setattr("tools.market.equity_analysis.inputs.fetch_peer_metrics", lambda *args, **kwargs: [])
        monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_price_percentile", lambda *args, **kwargs: (50.0, 0.0, _VALID_QUALITY))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.fetch_earnings_revision_data", lambda *args, **kwargs: (None, None))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.load_latest_macro_observables", lambda: {})
        monkeypatch.setattr("tools.market.equity_analysis.valuation.compute_dcf_valuation", lambda *args, **kwargs: (None, []))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_smart_money_flags", lambda *args, **kwargs: (SmartMoneyFlags(), []))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_canonical_insider_conviction", lambda *args, **kwargs: (None, []))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_tactical_setup", lambda *args, **kwargs: (None, []))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.extract_verified_earnings_guidance", lambda *args, **kwargs: (None, []))
        monkeypatch.setattr("tools.market.equity_analysis.inputs.load_latest_macro_regime_context", lambda: None)
        raw = compute_equity_quant_signals.invoke({"ticker": "DUPONTCO", "market": "US"})
        return QuantSignals.model_validate(json.loads(raw))

    def test_selects_comparable_prior_period_and_emits_provenance(self, monkeypatch):
        periods = [
            FinancialAutopsyPeriod(
                fiscal_period_end="2026-06-30",
                period_type="annual",
                net_income=120.0,
                total_revenue=1000.0,
                total_assets=2000.0,
                stockholders_equity=800.0,
                operating_cash_flow=200.0,
                source_tier="primary_best_effort",
            ),
            # Interleaved quarterly period must be skipped in favor of annual_2025
            FinancialAutopsyPeriod(
                fiscal_period_end="2026-03-31",
                period_type="quarterly",
                total_assets=9999.0,
                source_tier="primary_best_effort",
            ),
            FinancialAutopsyPeriod(
                fiscal_period_end="2025-06-30",
                period_type="annual",
                total_assets=1000.0,
                source_tier="primary_best_effort",
            ),
        ]
        signals = self._run_with_periods(monkeypatch, periods)
        assert signals.dupont_breakdown is not None
        assert signals.dupont_breakdown["roe_pct"] == pytest.approx(15.0, abs=0.01)
        assert signals.dupont_breakdown["is_published_reconciled"] is True
        assert signals.dupont_breakdown["fiscal_period_end"] == "2026-06-30"
        assert signals.sloan_accrual is not None
        assert signals.sloan_accrual["assets_basis"] == "two_period_average"
        assert signals.sloan_accrual["prior_fiscal_period_end"] == "2025-06-30"
        assert signals.metric_basis["dupont_3factor"] == "annual:2026-06-30"
        assert signals.metric_basis["sloan_accrual"] == "two_period_average:annual:2026-06-30"

    def test_non_comparable_prior_falls_back_to_ending_assets_and_flags_bad_inputs(self, monkeypatch):
        # 1) Mixed period types only -> must use "single_period_ending" assets, never quarterly prior for annual current
        periods_mixed = [
            FinancialAutopsyPeriod(
                fiscal_period_end="2026-06-30",
                period_type="annual",
                net_income=1.0,
                total_revenue=100.0,
                total_assets=10_000_000.0,
                stockholders_equity=10.0,
                operating_cash_flow=1.0,
                source_tier="primary_best_effort",
            ),
            FinancialAutopsyPeriod(
                fiscal_period_end="2026-03-31",
                period_type="quarterly",
                total_assets=500.0,
                source_tier="primary_best_effort",
            ),
        ]
        signals = self._run_with_periods(monkeypatch, periods_mixed)
        assert signals.sloan_accrual is not None
        assert signals.sloan_accrual["assets_basis"] == "single_period_ending"
        assert signals.sloan_accrual["prior_fiscal_period_end"] is None
        assert "dupont_display_reconciliation_gap:quality" in signals.data_quality_flags
        assert signals.dupont_breakdown["is_published_reconciled"] is False

        # 2) Non-positive denominators & assets -> explicit quality flags, never silent None without provenance
        periods_bad = [
            FinancialAutopsyPeriod(
                fiscal_period_end="2026-06-30",
                period_type="annual",
                net_income=50.0,
                total_revenue=0.0,
                total_assets=-10.0,
                stockholders_equity=100.0,
                operating_cash_flow=40.0,
                source_tier="primary_best_effort",
            ),
        ]
        signals_bad = self._run_with_periods(monkeypatch, periods_bad)
        assert signals_bad.dupont_breakdown is None
        assert signals_bad.sloan_accrual is None
        assert "dupont_unavailable:non_positive_denominator" in signals_bad.data_quality_flags
        assert "sloan_unavailable:non_positive_assets" in signals_bad.data_quality_flags
        assert signals_bad.metric_basis["dupont_3factor"] == "unavailable_non_positive_denominator"
        assert signals_bad.metric_basis["sloan_accrual"] == "unavailable_non_positive_assets"

        # 3) Non-finite input raises inside calculation -> explicit calculation_failed flags & provenance
        periods_nan = [
            FinancialAutopsyPeriod(
                fiscal_period_end="2026-06-30",
                period_type="annual",
                net_income=float("nan"),
                total_revenue=1000.0,
                total_assets=2000.0,
                stockholders_equity=500.0,
                operating_cash_flow=50.0,
                source_tier="primary_best_effort",
            ),
        ]
        signals_nan = self._run_with_periods(monkeypatch, periods_nan)
        assert signals_nan.dupont_breakdown is None
        assert signals_nan.sloan_accrual is None
        assert "dupont_calculation_failed:quality" in signals_nan.data_quality_flags
        assert "sloan_calculation_failed:quality" in signals_nan.data_quality_flags
        assert signals_nan.metric_basis["dupont_3factor"] == "calculation_failed"
        assert signals_nan.metric_basis["sloan_accrual"] == "calculation_failed"


def test_signal_audit_consensus_and_pit_wiring(monkeypatch, tmp_vault):
    """Step 3.4: Signal maturity embargo guard, consensus gap, and PIT bands are wired into quant tool."""
    monkeypatch.setattr("tools.market.equity_analysis.inputs.resolve_asset", lambda ticker, market_hint="US": _resolved_asset(ticker, market_hint))
    immature_snapshot = FinancialAutopsySnapshot(
        ticker="IMMATURE",
        provider_symbol="IMMATURE",
        market="US",
        currency="USD",
        unit="raw",
        retrieval_timestamp="2026-06-30 12:00:00",
        periods=[
            FinancialAutopsyPeriod(
                fiscal_period_end="2026-06-30",
                period_type="annual",
                net_income=100.0,
                total_revenue=1000.0,
                total_assets=2000.0,
                stockholders_equity=800.0,
                source_tier="primary_best_effort",
            )
        ],
        current_pe=20.0,
        source_tier="primary_best_effort",
        period_type="annual",
    )
    monkeypatch.setattr(
        "tools.market.equity_analysis.inputs.get_financial_autopsy",
        lambda resolved: FinancialAutopsyFetchResult(asset=resolved, status="success", snapshot=immature_snapshot),
    )
    monkeypatch.setattr("tools.market.company_data.yahoo_source.read_info", lambda sym: {"shortName": "Immature Co", "currentPrice": 50.0})
    dates = pd.date_range(end=pd.Timestamp("2026-07-01", tz="UTC"), periods=10, freq="B")
    monkeypatch.setattr(
        "tools.market.equity_analysis.inputs._get_price_history",
        lambda *args, **kwargs: pd.DataFrame(
            {"Close": [50.0] * len(dates), "High": [51.0] * len(dates), "Low": [49.0] * len(dates), "Open": [50.0] * len(dates), "Volume": [1000] * len(dates)},
            index=dates,
        ),
    )
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_beta", lambda *args, **kwargs: (1.0, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_volatility", lambda *args, **kwargs: (20.0, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_mdd", lambda *args, **kwargs: (-10.0, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_technical_indicators", lambda *args, **kwargs: ({"rsi_14": 50.0, "macd_signal": "neutral"}, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.fetch_peer_metrics", lambda *args, **kwargs: [])
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_price_percentile", lambda *args, **kwargs: (50.0, 0.0, _VALID_QUALITY))
    monkeypatch.setattr(
        "tools.market.equity_analysis.inputs.fetch_earnings_revision_data",
        lambda *args, **kwargs: (
            {"up_last_30d": 3, "down_last_30d": 1, "estimate_current": 5.0, "estimate_30d_ago": 4.8, "revenue_growth_next_year_pct": 12.0},
            None,
        ),
    )
    monkeypatch.setattr("tools.market.equity_analysis.inputs.load_latest_macro_observables", lambda: {})
    from schemas.micro_quant_schemas import ReverseDCFResult
    monkeypatch.setattr(
        "tools.market.equity_analysis.valuation.compute_institutional_reverse_dcf",
        lambda *args, **kwargs: (ReverseDCFResult(status="available", is_eligible=True, market_implied_growth_pct=18.0), []),
    )
    monkeypatch.setattr("tools.market.equity_analysis.valuation.compute_dcf_valuation", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_smart_money_flags", lambda *args, **kwargs: (SmartMoneyFlags(), []))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_canonical_insider_conviction", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_tactical_setup", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.extract_verified_earnings_guidance", lambda *args, **kwargs: (None, ["missing_earnings_call_transcript"]))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.load_latest_macro_regime_context", lambda: None)

    raw = compute_equity_quant_signals.invoke({"ticker": "IMMATURE", "market": "US"})
    signals = QuantSignals.model_validate(json.loads(raw))

    # The period ended a day before the last price: the accounts cannot have been out for 2 days
    assert signals.metric_basis["signal_maturity"] == "immature_disclosure"
    assert "immature_financial_disclosure:signal_audit" in signals.data_quality_flags
    assert "missing_earnings_call_transcript" in signals.data_quality_flags
    assert signals.evidence_snapshot is not None
    assert signals.evidence_snapshot.derived_features["signal_maturity_passed"] is False
    assert set(signals.evidence_snapshot.derived_features["company_data"]) == {"profile"}  # the accounts are made up here

    # Consensus expectation gap: market_implied 18.0 - consensus 12.0 = +6.0
    assert signals.metric_basis["consensus_expectation"] == "available"
    cons_feat = signals.evidence_snapshot.derived_features["consensus_expectation"]
    assert cons_feat["expectation_gap_pct"] == pytest.approx(6.0, abs=0.01)

    # PIT bands queried from isolated tmp_vault ledger
    assert signals.metric_basis["pit_multiple_bands"] == "unavailable"
    assert signals.metric_basis["pit_observations_count"] == "0"


def test_dupont_and_sloan_scan_past_incomplete_latest_period(monkeypatch):
    """Option 2: When periods[0] lacks net_income / equity / ocf, scan forward to first complete comparable period."""
    periods = [
        FinancialAutopsyPeriod(
            fiscal_period_end="2026-09-30",
            period_type="quarterly",
            total_revenue=1500.0,
            net_income=None,
            total_assets=None,
            stockholders_equity=None,
            operating_cash_flow=None,
            source_tier="primary_best_effort",
        ),
        FinancialAutopsyPeriod(
            fiscal_period_end="2025-12-31",
            period_type="annual",
            net_income=120.0,
            total_revenue=1000.0,
            total_assets=2000.0,
            stockholders_equity=800.0,
            operating_cash_flow=200.0,
            source_tier="primary_best_effort",
        ),
        FinancialAutopsyPeriod(
            fiscal_period_end="2024-12-31",
            period_type="annual",
            net_income=100.0,
            total_revenue=900.0,
            total_assets=1000.0,
            stockholders_equity=700.0,
            operating_cash_flow=180.0,
            source_tier="primary_best_effort",
        ),
    ]
    helper = TestDuPontAndSloanAutopsyIntegration()
    signals = helper._run_with_periods(monkeypatch, periods)
    assert signals.dupont_breakdown is not None
    assert signals.dupont_breakdown["fiscal_period_end"] == "2025-12-31"
    assert signals.dupont_breakdown["roe_pct"] == pytest.approx(15.0, abs=0.01)
    assert signals.sloan_accrual is not None
    assert signals.sloan_accrual["assets_basis"] == "two_period_average"
    assert signals.sloan_accrual["prior_fiscal_period_end"] == "2024-12-31"


def test_tax_rate_outlier_normalized_to_statutory_and_semi_industry_kpis_wired(monkeypatch):
    """Outlier tax rates (>35% or <5%) normalize to statutory 21% US and wire industry/ttm to sector KPIs."""
    monkeypatch.setattr(
        "tools.market.equity_analysis.inputs.resolve_asset",
        lambda ticker, market_hint="US": _resolved_asset(ticker, market_hint),
    )
    periods = [
        FinancialAutopsyPeriod(
            fiscal_period_end="2025-12-31",
            period_type="annual",
            total_revenue=50_000.0,
            gross_profit=20_000.0,
            operating_income=5_000.0,
            ebit=5_000.0,
            interest_expense=1_000.0,
            tax_expense=1_531.0,
            income_before_tax=1_557.0,  # 98.3% extreme outlier tax
            capital_expenditure=12_000.0,
            operating_cash_flow=10_000.0,
            free_cash_flow=-2_000.0,
            stockholders_equity=40_000.0,
            total_debt=20_000.0,
            source_tier="primary_best_effort",
        )
    ]
    ttm_p = FinancialAutopsyPeriod(
        fiscal_period_end="2026-09-30 (TTM)",
        period_type="ttm",
        total_revenue=55_000.0,
        gross_profit=27_500.0,         # 50% TTM GM
        operating_income=9_000.0,
        capital_expenditure=11_000.0,  # 20% TTM CapEx intensity
        operating_cash_flow=18_000.0,
        free_cash_flow=7_000.0,        # 38.9% FCF conversion
        source_tier="filing_authoritative",
    )
    snapshot = FinancialAutopsySnapshot(
        ticker="INTC",
        provider_symbol="INTC",
        market="US",
        currency="USD",
        unit="raw",
        retrieval_timestamp="2026-10-01 12:00:00",
        periods=periods,
        ttm_period=ttm_p,
        current_pe=25.0,
        source_tier="primary_best_effort",
        period_type="annual",
    )
    monkeypatch.setattr(
        "tools.market.equity_analysis.inputs.get_financial_autopsy",
        lambda resolved: FinancialAutopsyFetchResult(asset=resolved, status="success", snapshot=snapshot),
    )
    monkeypatch.setattr(
        "tools.market.company_data.yahoo_source.read_info",
        lambda sym: {
            "shortName": "Intel Corp",
            "sector": "Technology",
            "industry": "Semiconductors",
            "currentPrice": 60.0,
            "totalCash": 10_000.0,
            "totalDebt": 20_000.0,
        },
    )
    monkeypatch.setattr("tools.market.equity_analysis.inputs._get_price_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_beta", lambda *args, **kwargs: (1.2, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_volatility", lambda *args, **kwargs: (35.0, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_mdd", lambda *args, **kwargs: (-30.0, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_technical_indicators", lambda *args, **kwargs: ({"rsi_14": 50.0, "macd_signal": "neutral"}, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.fetch_peer_metrics", lambda *args, **kwargs: [])
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_price_percentile", lambda *args, **kwargs: (50.0, 0.0, _VALID_QUALITY))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.fetch_earnings_revision_data", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.load_latest_macro_observables", lambda: {})

    captured_dcf_kwargs = {}
    def _fake_dcf(**kwargs):
        captured_dcf_kwargs.update(kwargs)
        return (None, [])

    monkeypatch.setattr("tools.market.equity_analysis.valuation.compute_dcf_valuation", _fake_dcf)
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_smart_money_flags", lambda *args, **kwargs: (SmartMoneyFlags(), []))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_canonical_insider_conviction", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.compute_tactical_setup", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.extract_verified_earnings_guidance", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr("tools.market.equity_analysis.inputs.load_latest_macro_regime_context", lambda: None)

    raw = compute_equity_quant_signals.invoke({"ticker": "INTC", "market": "US"})
    signals = QuantSignals.model_validate(json.loads(raw))

    assert "tax_policy:normalized_statutory" in signals.data_quality_flags
    assert captured_dcf_kwargs["tax_rate"] == pytest.approx(0.21)
    assert captured_dcf_kwargs["ebit"] == pytest.approx(9_000.0)
    kpi_names = [k["name"] for k in (signals.sector_kpis or {}).get("kpis", [])]
    assert "Gross Margin (%)" in kpi_names
    assert "CapEx Intensity (CapEx / Revenue %)" in kpi_names
    assert "Rule of 40 (Growth + FCF Margin)" not in kpi_names

