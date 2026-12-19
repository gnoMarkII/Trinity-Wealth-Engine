"""Phase B (US): ERP lineage, FCFF bridge, revenue consensus and growth-linked reinvestment."""
from datetime import date, datetime, timezone
from decimal import Decimal

import pandas as pd
import pytest

from core.equity_analytics.erp_policy import US_IMPLIED_ERP_PCT, us_erp_policy
from schemas.macro_schemas import MarketObservable
from tools.market.consensus_engine import probe_consensus_runtime
from tools.market.dcf_valuation import (
    _calculate_per_share_value,
    _extract_obs_erp,
    _growth_reinvestment_rate,
    compute_dcf_valuation,
)

_TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _obs(obs_id, value, indicator="x", meta=None, method=None):
    return MarketObservable(
        observable_id=obs_id, asset_bucket="equities", region="US", indicator=indicator, value=str(value),
        unit="%", observed_at=_TODAY, source_file="t", is_valid=True,
        metadata=meta or {}, calculation_method=method or "",
    )


def _rf():
    return {"obs_us_dgs10": _obs("obs_us_dgs10", 4.25, indicator="10-Year Treasury Yield")}


class TestErpLineage:
    def test_fed_model_gap_is_never_used_as_capm_premium(self):
        reg = {"obs_erp_gspc": _obs("obs_erp_gspc", 0.95, meta={"is_rich": True},
                                    method="(1 / ForwardPE) - 10Y Treasury Yield")}
        erp, ref = _extract_obs_erp(reg)
        assert erp == float(US_IMPLIED_ERP_PCT)
        assert ref.startswith("erp_policy:damodaran_implied_erp_")
        assert ref != "obs_erp_gspc"

    def test_fed_model_gap_above_threshold_is_also_ignored(self):
        erp, ref = _extract_obs_erp({"obs_erp_gspc": _obs("obs_erp_gspc", 2.4)})
        assert ref.startswith("erp_policy:")

    def test_observed_capm_erp_wins_over_policy(self):
        erp, ref = _extract_obs_erp({"obs_capm_erp": _obs("obs_capm_erp", 5.1)})
        assert (erp, ref) == (5.1, "obs_capm_erp")

    def test_policy_staleness(self):
        assert not us_erp_policy(today=date(2026, 12, 19)).is_stale
        assert us_erp_policy(today=date(2027, 3, 1)).is_stale

    def test_dcf_discloses_policy_erp_and_keeps_richness_signal(self):
        reg = {**_rf(), "obs_erp_gspc": _obs("obs_erp_gspc", 0.95)}
        result, flags = compute_dcf_valuation(
            ticker="X", market="US", current_price=100.0, beta=1.0, fcf_per_share=5.0,
            market_cap=10_000.0, total_debt=0.0, interest_expense=None, tax_rate=0.21,
            fcf_cagr_3y=None, macro_registry=reg,
        )
        assert result.erp_pct == float(US_IMPLIED_ERP_PCT)
        assert "erp_policy_constant:dcf" in flags
        assert "rich_market_valuation_low_erp:dcf" in flags
        assert any(r.startswith("erp_policy:") for r in result.observable_refs)
        assert "obs_erp_gspc" not in result.observable_refs


class TestFcffBridge:
    _kw = dict(ticker="X", market="US", current_price=100.0, beta=1.0, fcf_per_share=5.0,
               market_cap=10_000.0, tax_rate=0.20, fcf_cagr_3y=None)

    def _run(self, **over):
        reg = {**_rf(), "obs_capm_erp": _obs("obs_capm_erp", 5.0)}
        return compute_dcf_valuation(**{**self._kw, **over}, macro_registry=reg)

    def test_after_tax_interest_is_added_back_before_wacc_discounting(self):
        with_int, f1 = self._run(total_debt=2_000.0, interest_expense=100.0)
        without, f2 = self._run(total_debt=2_000.0, interest_expense=None)
        assert "fcff_interest_unavailable:dcf" in f2 and "fcff_interest_unavailable:dcf" not in f1
        # 100 shares, interest 100 x (1 - 0.20) = 0.80 / share of extra base cash flow.
        assert with_int.scenarios["base"].target_price > without.scenarios["base"].target_price

    def test_add_back_matches_hand_calculation(self):
        res, flags = self._run(total_debt=2_000.0, interest_expense=100.0)
        assert "generic_base_growth_assumption:dcf" in flags  # base g = 5 %
        w, g, g_t = res.wacc_pct / 100.0, 0.05, 0.025
        fcff = 5.0 + 100.0 * (1 - 0.20) / 100.0  # 5.80 per share
        step = (g - g_t) / 3
        rates = [g, g, g - step, g - 2 * step, g_t]  # years 1-2 at g, linear fade to g_t in year 5
        idx, level = [], 1.0
        for r in rates:
            level *= 1 + r
            idx.append(level)
        pv = sum(fcff * idx[t - 1] / (1 + w) ** (t - 0.5) for t in range(1, 6))
        tv = fcff * idx[-1] * (1 + g_t) / (w - g_t) / (1 + w) ** 4.5  # mid-year consistent TV
        net_cash_ps = (0.0 - 2_000.0) / 100.0
        assert res.scenarios["base"].target_price == pytest.approx(pv + tv + net_cash_ps, abs=0.02)

    def test_debt_free_company_is_unchanged(self):
        a, fa = self._run(total_debt=0.0, interest_expense=100.0)
        b, _ = self._run(total_debt=0.0, interest_expense=None)
        assert a.scenarios["base"].target_price == b.scenarios["base"].target_price
        assert "fcff_interest_unavailable:dcf" not in fa


class TestRevenueConsensus:
    class _Tk:
        eps_revisions = pd.DataFrame({"upLast30days": [3], "downLast30days": [1]}, index=["0y"])
        eps_trend = pd.DataFrame({"current": [8.0], "30daysAgo": [7.8]}, index=["0y"])
        growth_estimates = pd.DataFrame({"stockTrend": [0.0483, 0.1231, None], "indexTrend": [0.3, 0.17, 0.12]},
                                        index=["0y", "+1y", "LTG"])
        revenue_estimate = pd.DataFrame({"avg": [528e9, 571e9], "growth": [0.1041, 0.0807], "currency": ["USD", "USD"]},
                                        index=["0y", "+1y"])

    def test_reads_revenue_consensus_and_eps_trend_column(self):
        data, _ = probe_consensus_runtime("AAPL", ticker_obj=self._Tk())
        assert data["revenue_growth_next_year_pct"] == pytest.approx(8.07)
        assert data["earnings_growth_next_year_pct"] == pytest.approx(12.31)
        assert data["earnings_growth_next_5y_pct"] is None

    def test_missing_revenue_table_keeps_eps_consensus(self):
        class Tk(self._Tk):
            revenue_estimate = None
        data, _ = probe_consensus_runtime("AAPL", ticker_obj=Tk())
        assert data["revenue_growth_next_year_pct"] is None
        assert data["trend_0y"]["current_estimate"] == 8.0


class TestGrowthLinkedReinvestment:
    _kw = dict(ebit_margin=0.20, base_revenue=1000.0, tax_rate=0.20, reinvestment_rate=0.10,
               wacc_dec=0.09, g_terminal=0.025, net_cash_debt=0.0, shares_out=10.0)

    def test_reinvestment_rate_is_growth_over_roic(self):
        assert _growth_reinvestment_rate(0.10, 0.20) == pytest.approx(0.5)
        assert _growth_reinvestment_rate(0.50, 0.20) == pytest.approx(0.9)  # bounded
        assert _growth_reinvestment_rate(-0.05, 0.20) == 0.0

    def test_year_one_reinvestment_and_ronic_terminal(self):
        _, proj, sum_pv, tv_pv, _ = _calculate_per_share_value(revenue_growth=0.10, base_roic=0.20, **self._kw)
        y1 = proj[0]
        # Revenue 1100, EBIT 220, NOPAT 176; reinvest 176 x 0.10 / 0.20 = 88 -> FCF 88.
        assert y1.projected_nopat == pytest.approx(176.0)
        assert y1.projected_reinvestment_currency == pytest.approx(88.0, abs=0.01)
        assert y1.projected_fcf == pytest.approx(88.0, abs=0.01)
        # Terminal: RONIC = (0.20 + 0.09) / 2 = 0.145; FCF_T = NOPAT5 x (1 - 0.025 / 0.145).
        nopat5 = proj[-1].projected_nopat
        fcf_t = nopat5 * (1.0 - 0.025 / 0.145)
        expected_tv_pv = fcf_t * 1.025 / (0.09 - 0.025) * (1.09 ** -4.5)
        assert tv_pv == pytest.approx(expected_tv_pv, rel=1e-6)

    def test_higher_roic_means_higher_value_for_same_growth(self):
        low, *_ = _calculate_per_share_value(revenue_growth=0.15, base_roic=0.10, **self._kw)
        high, *_ = _calculate_per_share_value(revenue_growth=0.15, base_roic=0.40, **self._kw)
        assert high > low

    def test_without_roic_keeps_fixed_rate(self):
        _, proj, *_ = _calculate_per_share_value(revenue_growth=0.10, base_roic=None, **self._kw)
        assert proj[0].projected_reinvestment_currency == pytest.approx(17.6, abs=0.01)


def test_policy_value_is_decimal():
    assert isinstance(us_erp_policy().erp_pct, Decimal)


class TestCostOfCapitalGuards:
    def test_blume_adjustment(self):
        from tools.market.dcf_valuation import blume_adjusted_beta
        assert blume_adjusted_beta(-0.02) == Decimal("0.32")
        assert blume_adjusted_beta(1.0) == Decimal("1.00")
        assert blume_adjusted_beta(1.5) == Decimal("1.34")

    def test_historical_kd_below_marginal_is_floored(self):
        from tools.market.dcf_valuation import marginal_cost_of_debt
        assert marginal_cost_of_debt(3.77, 6.10) == (6.10, True)
        assert marginal_cost_of_debt(7.0, 6.10) == (7.0, False)
        assert marginal_cost_of_debt(None, 6.10) == (6.10, False)
        assert marginal_cost_of_debt(25.0, 6.10) == (6.10, False)

    def _att_like(self, beta):
        reg = {**_rf(), "obs_capm_erp": _obs("obs_capm_erp", 4.62)}
        # AT&T-like: low price, heavy debt, cheap legacy coupons (interest / debt = 3.8 %).
        return compute_dcf_valuation(
            ticker="T", market="US", current_price=23.6, beta=beta, fcf_per_share=2.65,
            market_cap=169e9, total_debt=150e9, interest_expense=5.7e9, tax_rate=0.21,
            fcf_cagr_3y=None, macro_registry=reg, ebit=24e9,
        )

    def test_near_zero_raw_beta_no_longer_collapses_cost_of_equity(self):
        result, flags = self._att_like(beta=-0.02)
        assert "blume_adjusted_beta:dcf" in flags
        assert "kd_floored_to_marginal:dcf" in flags
        assert result.cost_of_equity_pct > result.risk_free_rate_pct
        assert result.cost_of_debt_pct > result.risk_free_rate_pct
        assert result.wacc_pct > 5.0

    def test_cost_of_equity_below_rf_invalidates_even_with_negative_beta(self):
        result, flags = self._att_like(beta=-1.5)  # Blume beta -0.67 -> Ke < rf
        assert "cost_of_equity_below_risk_free" in result.invalidation_reasons
        assert result.scenarios == {}


class TestGenericDcfGrowthPath:
    def test_growth_fades_to_terminal_by_year_five(self):
        from tools.market.dcf_valuation import _faded_growth_index
        idx = _faded_growth_index(Decimal("0.20"), Decimal("0.025"))
        rates = [idx[0] - 1] + [idx[i] / idx[i - 1] - 1 for i in range(1, 5)]
        step = (Decimal("0.20") - Decimal("0.025")) / 3
        expected = [Decimal("0.20"), Decimal("0.20"), Decimal("0.20") - step, Decimal("0.20") - 2 * step, Decimal("0.025")]
        for got, exp in zip(rates, expected):
            assert got == pytest.approx(exp, abs=Decimal("1e-12"))

    def _run(self, **over):
        reg = {**_rf(), "obs_capm_erp": _obs("obs_capm_erp", 4.62)}
        kw = dict(ticker="T", market="US", current_price=23.6, beta=0.46, fcf_per_share=1.78,
                  market_cap=159e9, total_debt=180e9, interest_expense=6.8e9, tax_rate=0.21,
                  fcf_cagr_3y=None, macro_registry=reg, ebit=24e9,
                  forward_eps=2.594, trailing_eps=1.87)  # depressed trailing EPS: +39 % "growth"
        kw.update(over)
        return compute_dcf_valuation(**kw)

    def test_revenue_consensus_beats_eps_proxy(self):
        res, flags = self._run(consensus_revenue_growth_pct=1.8)
        assert "revenue_consensus_base_growth:dcf" in flags
        assert "eps_proxy_base_growth:dcf" not in flags
        # A slow-growth, heavily indebted telco must not get a multi-bagger target.
        assert res.scenarios["base"].upside_pct < 200.0

    def test_eps_proxy_is_capped_and_faded(self):
        capped, flags = self._run()
        assert "eps_proxy_base_growth:dcf" in flags
        same, _ = self._run(forward_eps=10.0)  # +435 % proxy hits the same 20 % cap
        assert capped.scenarios["base"].target_price == same.scenarios["base"].target_price

    def test_sensitivity_base_cell_matches_base_scenario(self):
        res, _ = self._run(consensus_revenue_growth_pct=5.0)
        base_cells = [c for row in res.sensitivity_matrix.grid for c in row if c.is_base]
        assert base_cells and base_cells[0].target_price == pytest.approx(res.scenarios["base"].target_price, abs=0.05)
