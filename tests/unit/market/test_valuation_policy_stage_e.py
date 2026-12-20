"""Stage E policy: Damodaran monthly ERP feed, shared valuation bands, scenario margin shifts."""
from datetime import date, timedelta
from decimal import Decimal

import pytest

from core.equity_analytics.erp_policy import is_erp_observation_stale, parse_damodaran_implied_erp
from core.equity_analytics.valuation_bands import scenario_margin_shock
from schemas.macro_schemas import MarketObservable
from tools.macro.valuation import build_damodaran_erp_observable
from tools.market.dcf_valuation import _erp_lineage_flags, _extract_obs_erp, compute_institutional_reverse_dcf

HOME_TEXT = (
    "Equity Risk Premiums (Data, Updates and Papers)\n\nImplied ERP on December 1, 2026 = 4.62% "
    "(Trailing 12 month, with adjusted payout); 3.97% (Trailing 12 month cash yield); 6.08% "
    "(Average CF yield last 10 years)"
)


def test_parser_reads_adjusted_payout_series_and_date():
    assert parse_damodaran_implied_erp(HOME_TEXT) == (Decimal("4.62"), date(2026, 12, 1))


def test_parser_handles_html_spacing():
    html_text = "Implied ERP on  January\n 1,  2027 =\n4.31 %  ( Trailing 12 month,  with adjusted payout )"
    assert parse_damodaran_implied_erp(html_text) == (Decimal("4.31"), date(2027, 1, 1))


@pytest.mark.parametrize("text", [
    None, "", "Implied ERP on December 1, 2026 = 3.97% (Trailing 12 month cash yield)",
    "Implied ERP on December 1, 2026 = 14.62% (Trailing 12 month, with adjusted payout)",
    "Implied ERP on Decembr 1, 2026 = 4.62% (Trailing 12 month, with adjusted payout)",
])
def test_parser_rejects_missing_wrong_series_or_implausible(text):
    assert parse_damodaran_implied_erp(text) is None


def test_observable_built_from_page_without_network():
    html = f"<html><body><p>{HOME_TEXT.replace('4.62%', '<b>4.62%</b>')}</p></body></html>"
    obs = build_damodaran_erp_observable(page_fetcher=lambda url: html)
    assert obs.observable_id == "obs_us_damodaran_erp"
    assert obs.value == "4.62" and obs.observed_at == "2026-12-01"
    assert build_damodaran_erp_observable(page_fetcher=lambda url: None) is None
    assert build_damodaran_erp_observable(page_fetcher=lambda url: "<html>new layout</html>") is None


def _erp_obs(value: str, observed: date) -> MarketObservable:
    return MarketObservable(
        observable_id="obs_us_damodaran_erp", asset_bucket="equities", region="US",
        indicator="US Implied ERP", value=value, unit="%", observed_at=observed.isoformat(),
        source_file="t", provider="Damodaran Online", is_valid=True,
    )


def test_observable_wins_over_policy_constant_and_flags_staleness():
    fresh = {"obs_us_damodaran_erp": _erp_obs("4.31", date.today() - timedelta(days=10))}
    value, erp_id = _extract_obs_erp(fresh)
    assert value == 4.31 and erp_id == "obs_us_damodaran_erp"
    assert _erp_lineage_flags(erp_id, fresh) == []
    old = {"obs_us_damodaran_erp": _erp_obs("4.31", date.today() - timedelta(days=90))}
    assert _erp_lineage_flags("obs_us_damodaran_erp", old) == ["erp_observable_stale:dcf"]
    assert "erp_policy_constant:dcf" in _erp_lineage_flags(_extract_obs_erp({})[1], {})


def test_staleness_limit_is_sixty_days():
    today = date(2027, 3, 1)
    assert not is_erp_observation_stale(today - timedelta(days=60), today)
    assert is_erp_observation_stale(today - timedelta(days=61), today)


@pytest.mark.parametrize("margin, shock", [(0.053, 0.01), (0.10, 0.015), (0.20, 0.03), (0.50, 0.03), (-0.02, 0.01)])
def test_scenario_margin_shock_scales_with_margin(margin, shock):
    assert scenario_margin_shock(margin) == pytest.approx(shock)


def test_low_margin_bear_case_keeps_value():
    macro = {
        "obs_dgs10": MarketObservable(
            observable_id="obs_dgs10", asset_bucket="fixed_income", region="US", indicator="DGS10",
            value="4.50", unit="%", observed_at=date.today().isoformat(), source_file="t", is_valid=True,
        ),
    }
    result, _ = compute_institutional_reverse_dcf(
        ticker="UNHX", market="US", current_price=347.0, shares_outstanding=0.9e9, base_revenue=449.7e9,
        base_ebit_margin_pct=5.32, beta=0.6, total_debt=74.3e9, cash_and_equivalents=28.5e9,
        macro_registry=macro, sector="Healthcare", forecast_revenue_growth_pct=7.0, base_roic_pct=15.8,
    )
    values = result.fixed_parameters["scenario_intrinsic_today"]
    assert values["bear"] > 0.4 * values["base"]  # a 1-point shift, not 3 points off a 5 % margin
    assert values["bear"] < values["base"] < values["bull"]


def test_observable_from_real_page_markup():
    # Markup as served on 2026-12-19: the tags split the value from its "%" sign.
    html = (
        '<p><strong>Implied ERP on December 1, 2026 </strong>= 4.62<span class="MsoNormal">% '
        "(Trailing 12 month, with adjusted payout); 3.97% (Trailing 12 month cash yield)</span></p>"
    )
    obs = build_damodaran_erp_observable(page_fetcher=lambda url: html)
    assert (obs.value, obs.observed_at) == ("4.62", "2026-12-01")


def test_cyclical_convergence_target_shift_scales_with_margin():
    from tools.market.dcf_valuation import _calculate_per_share_value

    def year5_margin(scenario, shock):
        _, projections, _, _, _ = _calculate_per_share_value(
            revenue_growth=0.03, ebit_margin=0.05, base_revenue=100e9, tax_rate=0.21, reinvestment_rate=0.3,
            wacc_dec=0.09, g_terminal=0.025, net_cash_debt=0.0, shares_out=1e9, staged_fade=True,
            scenario=scenario, target_terminal_margin=0.05, scenario_margin_shock_pts=shock,
        )
        return projections[-1].projected_ebit_margin_pct

    # 5 % margin -> 1-point shock -> target shifted by 2/3 pt (was a flat 2 pts).
    low = scenario_margin_shock(0.05)
    assert year5_margin("bear", low) == pytest.approx(5.0 - 0.667, abs=0.01)
    assert year5_margin("bull", low) == pytest.approx(5.0 + 0.667, abs=0.01)
    assert year5_margin("bear", 0.03) == pytest.approx(3.0, abs=0.01)  # 3-pt max keeps the old 2 pts
