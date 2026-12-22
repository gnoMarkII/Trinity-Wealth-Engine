"""Unit tests for Pure Domain PVD Allocation Optimizer & NAV Risk Metrics."""
from decimal import Decimal
import pytest

from core.portfolio.fund_performance_calculator import build_fund_return_series
from core.portfolio.fund_performance_models import FundFacts
from core.portfolio_advisory.pvd_allocator import (
    compute_nav_risk_metrics,
    evaluate_custom_pvd_weights,
    optimize_pvd_allocation,
    trim_fund_return_series,
)
from core.portfolio_advisory.pvd_models import (
    AiFundSignal,
    PvdFundMetrics,
    PvdFundSpec,
    PvdOptimizationInput,
)
from core.portfolio_advisory.pvd_presets import (
    BBLAM_SINSA_PRESET,
    infer_asset_class_and_region,
    infer_fx_hedge_mode,
    parse_bulk_fund_lines,
)


def _sample_funds(overrides=None):
    overrides = overrides or {}
    specs = []
    for p in BBLAM_SINSA_PRESET:
        ov = overrides.get(p.fund_code, {})
        specs.append(
            PvdFundSpec(
                fund_code=p.fund_code,
                display_name=p.display_name,
                proxy_symbol=p.proxy_symbol,
                asset_class=p.asset_class,
                region=p.region,
                fx_hedged=p.fx_hedged,
                selection_mode=ov.get("selection_mode", "include"),
                locked_weight_pct=ov.get("locked_weight_pct"),
                min_weight_pct=ov.get("min_weight_pct", Decimal("0")),
                max_weight_pct=ov.get("max_weight_pct", Decimal("100")),
            )
        )
    return specs


def _sample_metrics(current_weights=None):
    current_weights = current_weights or {
        "PVD_SINSA_GLOB": Decimal("30"),
        "PVD_SINSA_GTO": Decimal("20"),
        "PVD_SINSA_CARE": Decimal("10"),
        "PVD_SINSA_ASIA": Decimal("10"),
        "PVD_SINSA_BTP": Decimal("10"),
        "PVD_SINSA_GOLD": Decimal("5"),
        "PVD_SINSA_FI": Decimal("10"),
        "PVD_SINSA1": Decimal("5"),
    }
    return {
        "PVD_SINSA_GLOB": PvdFundMetrics(
            fund_code="PVD_SINSA_GLOB",
            current_weight_pct=current_weights.get("PVD_SINSA_GLOB", Decimal("0")),
            current_value_thb=current_weights.get("PVD_SINSA_GLOB", Decimal("0")) * Decimal("10000"),
            annualized_vol_pct=Decimal("14.8"),
            is_vol_estimated=False,
            sector_weights_pct={
                "Information Technology": Decimal("36"),
                "Financials": Decimal("18"),
                "Health Care": Decimal("14"),
                "Industrials": Decimal("12"),
            },
            top_stock_weights_pct={"MSFT": Decimal("5.8"), "GOOGL": Decimal("4.9"), "NVDA": Decimal("4.0")},
            has_look_through=True,
        ),
        "PVD_SINSA_GTO": PvdFundMetrics(
            fund_code="PVD_SINSA_GTO",
            current_weight_pct=current_weights.get("PVD_SINSA_GTO", Decimal("0")),
            current_value_thb=current_weights.get("PVD_SINSA_GTO", Decimal("0")) * Decimal("10000"),
            annualized_vol_pct=Decimal("21.5"),
            is_vol_estimated=False,
            sector_weights_pct={
                "Information Technology": Decimal("50.5"),
                "Consumer Discretionary": Decimal("13.6"),
                "Communication Services": Decimal("12.0"),
            },
            top_stock_weights_pct={"NVDA": Decimal("7.4"), "GOOGL": Decimal("7.2"), "TSM": Decimal("6.5")},
            has_look_through=True,
        ),
        "PVD_SINSA_CARE": PvdFundMetrics(
            fund_code="PVD_SINSA_CARE",
            current_weight_pct=current_weights.get("PVD_SINSA_CARE", Decimal("0")),
            current_value_thb=current_weights.get("PVD_SINSA_CARE", Decimal("0")) * Decimal("10000"),
            annualized_vol_pct=Decimal("13.2"),
            is_vol_estimated=False,
            sector_weights_pct={"Health Care": Decimal("100")},
            top_stock_weights_pct={"LLY": Decimal("8.2"), "UNH": Decimal("7.5")},
            has_look_through=True,
        ),
        "PVD_SINSA_ASIA": PvdFundMetrics(
            fund_code="PVD_SINSA_ASIA",
            current_weight_pct=current_weights.get("PVD_SINSA_ASIA", Decimal("0")),
            current_value_thb=current_weights.get("PVD_SINSA_ASIA", Decimal("0")) * Decimal("10000"),
            annualized_vol_pct=Decimal("16.9"),
            is_vol_estimated=False,
            sector_weights_pct={"Information Technology": Decimal("32"), "Financials": Decimal("24")},
            top_stock_weights_pct={"TSM": Decimal("9.2")},
            has_look_through=True,
        ),
        "PVD_SINSA_BTP": PvdFundMetrics(
            fund_code="PVD_SINSA_BTP",
            current_weight_pct=current_weights.get("PVD_SINSA_BTP", Decimal("0")),
            current_value_thb=current_weights.get("PVD_SINSA_BTP", Decimal("0")) * Decimal("10000"),
            annualized_vol_pct=Decimal("15.4"),
            is_vol_estimated=False,
            sector_weights_pct={"Financials": Decimal("26"), "Energy": Decimal("22")},
            has_look_through=True,
        ),
        "PVD_SINSA_GOLD": PvdFundMetrics(
            fund_code="PVD_SINSA_GOLD",
            current_weight_pct=current_weights.get("PVD_SINSA_GOLD", Decimal("0")),
            current_value_thb=current_weights.get("PVD_SINSA_GOLD", Decimal("0")) * Decimal("10000"),
            annualized_vol_pct=Decimal("13.5"),
            is_vol_estimated=False,
            sector_weights_pct={"Gold": Decimal("100")},
            has_look_through=True,
        ),
        "PVD_SINSA_FI": PvdFundMetrics(
            fund_code="PVD_SINSA_FI",
            current_weight_pct=current_weights.get("PVD_SINSA_FI", Decimal("0")),
            current_value_thb=current_weights.get("PVD_SINSA_FI", Decimal("0")) * Decimal("10000"),
            annualized_vol_pct=Decimal("2.1"),
            is_vol_estimated=False,
            sector_weights_pct={"Fixed Income": Decimal("100")},
            has_look_through=True,
        ),
        "PVD_SINSA1": PvdFundMetrics(
            fund_code="PVD_SINSA1",
            current_weight_pct=current_weights.get("PVD_SINSA1", Decimal("0")),
            current_value_thb=current_weights.get("PVD_SINSA1", Decimal("0")) * Decimal("10000"),
            annualized_vol_pct=Decimal("0.4"),
            is_vol_estimated=False,
            sector_weights_pct={"Cash": Decimal("100")},
            has_look_through=True,
        ),
    }


@pytest.mark.parametrize("step", [Decimal("1"), Decimal("5"), Decimal("10")])
def test_exact_100_percent_closure_across_steps(step):
    inp = PvdOptimizationInput(
        portfolio_id="port_pvd",
        pvd_total_nav_thb=Decimal("1000000"),
        monthly_contribution_thb=Decimal("15000"),
        funds=_sample_funds(),
        metrics_by_code=_sample_metrics(),
        scope="standalone",
        step_size_pct=step,
        min_active_weight_pct=Decimal("5"),
        max_active_funds=5,
    )
    res = optimize_pvd_allocation(inp)
    assert res.is_valid is True
    assert not res.blocking_errors
    total = sum(res.existing_weights_pct.values(), Decimal("0"))
    assert total == Decimal("100.00")
    dca_total = sum(res.monthly_dca_weights_pct.values(), Decimal("0"))
    assert dca_total == Decimal("100.00")
    for w in res.existing_weights_pct.values():
        assert (w % step) == Decimal("0")
        if w > Decimal("0"):
            assert w >= step


def test_exclude_held_and_non_held_funds():
    funds = _sample_funds(
        {
            "PVD_SINSA_BTP": {"selection_mode": "exclude"},
            "PVD_SINSA_GTO": {"selection_mode": "exclude"},
        }
    )
    inp = PvdOptimizationInput(
        portfolio_id="port_pvd",
        pvd_total_nav_thb=Decimal("1000000"),
        monthly_contribution_thb=Decimal("15000"),
        funds=funds,
        metrics_by_code=_sample_metrics(),
        scope="standalone",
        step_size_pct=Decimal("1"),
    )
    res = optimize_pvd_allocation(inp)
    assert res.is_valid is True
    assert res.existing_weights_pct["PVD_SINSA_BTP"] == Decimal("0.00")
    assert res.existing_weights_pct["PVD_SINSA_GTO"] == Decimal("0.00")
    assert res.monthly_dca_weights_pct["PVD_SINSA_BTP"] == Decimal("0.00")
    assert res.switch_recommended is True

    by_code = {r.fund_code: r for r in res.recommendations}
    assert by_code["PVD_SINSA_BTP"].action_code == "SWITCH_OUT_EXCLUDED"
    assert by_code["PVD_SINSA_GTO"].action_code == "SWITCH_OUT_EXCLUDED"


def test_lock_weight_and_redistribution_when_asset_class_excluded():
    funds = _sample_funds(
        {
            "PVD_SINSA_GOLD": {"selection_mode": "exclude"},
            "PVD_SINSA_CARE": {"selection_mode": "lock", "locked_weight_pct": Decimal("15")},
        }
    )
    inp = PvdOptimizationInput(
        portfolio_id="port_pvd",
        pvd_total_nav_thb=Decimal("1000000"),
        monthly_contribution_thb=Decimal("15000"),
        funds=funds,
        metrics_by_code=_sample_metrics(),
        scope="standalone",
        step_size_pct=Decimal("1"),
    )
    res = optimize_pvd_allocation(inp)
    assert res.is_valid is True
    assert res.existing_weights_pct["PVD_SINSA_CARE"] == Decimal("15.00")
    assert res.existing_weights_pct["PVD_SINSA_GOLD"] == Decimal("0.00")
    assert sum(res.existing_weights_pct.values(), Decimal("0")) == Decimal("100.00")
    assert any("ทองคำ" in w for w in res.warnings)


def test_blocking_errors_for_invalid_locks_and_all_excluded():
    # Locked > 100
    funds_over = _sample_funds(
        {
            "PVD_SINSA_GLOB": {"selection_mode": "lock", "locked_weight_pct": Decimal("60")},
            "PVD_SINSA_FI": {"selection_mode": "lock", "locked_weight_pct": Decimal("50")},
        }
    )
    res_over = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds_over,
            metrics_by_code=_sample_metrics(),
        )
    )
    assert res_over.is_valid is False
    assert any("เกิน 100%" in err for err in res_over.blocking_errors)

    # All excluded
    funds_none = _sample_funds({p.fund_code: {"selection_mode": "exclude"} for p in BBLAM_SINSA_PRESET})
    res_none = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds_none,
            metrics_by_code=_sample_metrics(),
        )
    )
    assert res_none.is_valid is False
    assert res_none.blocking_errors


def test_min_active_weight_and_max_active_funds_prevent_dust():
    inp = PvdOptimizationInput(
        portfolio_id="port_pvd",
        pvd_total_nav_thb=Decimal("1000000"),
        monthly_contribution_thb=Decimal("10000"),
        funds=_sample_funds(),
        metrics_by_code=_sample_metrics(),
        scope="standalone",
        step_size_pct=Decimal("1"),
        min_active_weight_pct=Decimal("8"),
        max_active_funds=4,
    )
    res = optimize_pvd_allocation(inp)
    assert res.is_valid is True
    active_weights = [w for w in res.existing_weights_pct.values() if w > Decimal("0")]
    assert len(active_weights) <= 4
    assert all(w >= Decimal("8.00") for w in active_weights)


def test_total_wealth_completion_penalizes_heavy_external_tech_overlap():
    base_kwargs = dict(
        portfolio_id="port_pvd",
        pvd_total_nav_thb=Decimal("1000000"),
        monthly_contribution_thb=Decimal("10000"),
        funds=_sample_funds(),
        metrics_by_code=_sample_metrics(),
        step_size_pct=Decimal("1"),
        min_active_weight_pct=Decimal("5"),
        max_active_funds=6,
    )
    standalone_res = optimize_pvd_allocation(PvdOptimizationInput(scope="standalone", **base_kwargs))
    total_wealth_res = optimize_pvd_allocation(
        PvdOptimizationInput(
            scope="total_wealth",
            external_nav_thb=Decimal("3000000"),
            external_sector_weights_pct={"Technology": Decimal("52"), "Financials": Decimal("15")},
            external_stock_weights_pct={"NVDA": Decimal("14"), "GOOGL": Decimal("8")},
            **base_kwargs,
        )
    )
    assert total_wealth_res.existing_weights_pct["PVD_SINSA_GTO"] <= standalone_res.existing_weights_pct["PVD_SINSA_GTO"]


def test_total_wealth_completion_adjusts_asset_class_budgets_and_blends_exposure():
    base_kwargs = dict(
        portfolio_id="port_pvd",
        pvd_total_nav_thb=Decimal("400000"),
        monthly_contribution_thb=Decimal("10000"),
        funds=_sample_funds(),
        metrics_by_code=_sample_metrics(),
        risk_profile="growth",  # 75% equity / 15% fixed / 10% gold
        step_size_pct=Decimal("1"),
        min_active_weight_pct=Decimal("5"),
        max_active_funds=5,
    )
    standalone_res = optimize_pvd_allocation(PvdOptimizationInput(scope="standalone", **base_kwargs))
    assert standalone_res.is_valid is True
    # Under standalone with 15% fixed target (>= 5% min active), Fixed Income/Money Market bucket must be preserved under max_active_funds=5
    standalone_fixed_w = (
        standalone_res.existing_weights_pct["PVD_SINSA_FI"]
        + standalone_res.existing_weights_pct["PVD_SINSA1"]
    )
    assert standalone_fixed_w > Decimal("0")
    assert standalone_res.after_exposure.total_evaluated_nav_thb == Decimal("400000.00")

    # External portfolios (600,000 THB) hold 50% Equity / 35% Fixed / 15% Gold -> external fixed exceeds 150k total target
    total_wealth_res = optimize_pvd_allocation(
        PvdOptimizationInput(
            scope="total_wealth",
            external_nav_thb=Decimal("600000"),
            external_asset_class_weights_pct={"equity": Decimal("50"), "fixed": Decimal("35"), "gold": Decimal("15")},
            external_sector_weights_pct={
                "Technology": Decimal("24"),
                "Fixed Income": Decimal("25"),
                "Cash": Decimal("10"),
                "Gold": Decimal("15"),
            },
            external_stock_weights_pct={"NVDA": Decimal("5"), "MSFT": Decimal("6")},
            **base_kwargs,
        )
    )
    assert total_wealth_res.is_valid is True
    assert total_wealth_res.after_exposure.total_evaluated_nav_thb == Decimal("1000000.00")
    # Since external fixed (150k >= 150k target) and gold (90k vs 100k target) already fill defensive buckets,
    # total_wealth puts much more equity into PVD than standalone, changing both weights and exposure mix
    tw_fixed_w = (
        total_wealth_res.existing_weights_pct["PVD_SINSA_FI"]
        + total_wealth_res.existing_weights_pct["PVD_SINSA1"]
    )
    assert total_wealth_res.existing_weights_pct != standalone_res.existing_weights_pct
    assert tw_fixed_w < standalone_fixed_w
    assert total_wealth_res.after_exposure.fixed_income_pct != standalone_res.after_exposure.fixed_income_pct


def test_mixed_fund_decomposition_splits_equity_and_fixed_income():
    mixed_spec = PvdFundSpec(
        fund_code="PVD_MIX30",
        display_name="กองผสมสมดุล 30/70",
        asset_class="MIXED",
        region="Global",
        equity_ratio_override=Decimal("0.30"),
    )
    mixed_metrics = PvdFundMetrics(
        fund_code="PVD_MIX30",
        current_weight_pct=Decimal("100"),
        current_value_thb=Decimal("1000000"),
        annualized_vol_pct=Decimal("7.5"),
        is_vol_estimated=False,
    )
    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="port_pvd",
            pvd_total_nav_thb=Decimal("1000000"),
            monthly_contribution_thb=Decimal("10000"),
            funds=[mixed_spec],
            metrics_by_code={"PVD_MIX30": mixed_metrics},
            scope="standalone",
        )
    )
    assert res.is_valid is True
    assert res.after_exposure.equity_pct == Decimal("30.00")
    assert res.after_exposure.fixed_income_pct == Decimal("70.00")


def test_ai_signal_clamped_strictly_to_5_percent():
    funds = _sample_funds({"PVD_SINSA_GLOB": {"min_weight_pct": Decimal("5")}})
    inp = PvdOptimizationInput(
        portfolio_id="port_pvd",
        pvd_total_nav_thb=Decimal("1000000"),
        monthly_contribution_thb=Decimal("10000"),
        funds=funds,
        metrics_by_code=_sample_metrics(),
        scope="standalone",
        max_active_funds=None,
        min_active_weight_pct=Decimal("0"),
        ai_signals={
            "PVD_SINSA_CARE": AiFundSignal(
                fund_code="PVD_SINSA_CARE",
                conviction_tilt_pct=Decimal("42.0"),  # Adversarial out-of-bounds tilt
                fx_alignment="favorable",
                rationale="Strong healthcare thesis",
            ),
            "PVD_SINSA_GLOB": AiFundSignal(
                fund_code="PVD_SINSA_GLOB",
                conviction_tilt_pct=Decimal("-99.0"),
                fx_alignment="unfavorable",
                rationale="Near-term valuation headwind",
            ),
        },
    )
    res = optimize_pvd_allocation(inp)
    assert res.is_valid is True
    assert res.ai_signals_applied is True
    assert sum(res.existing_weights_pct.values(), Decimal("0")) == Decimal("100.00")
    by_code = {r.fund_code: r for r in res.recommendations}
    assert by_code["PVD_SINSA_CARE"].ai_signal.conviction_tilt_pct == Decimal("5")
    assert by_code["PVD_SINSA_CARE"].attribution.ai_tilt_pct == Decimal("5.00")
    assert by_code["PVD_SINSA_GLOB"].ai_signal.conviction_tilt_pct == Decimal("-5")
    assert by_code["PVD_SINSA_GLOB"].attribution.ai_tilt_pct == Decimal("-5.00")


def test_smart_monthly_dca_biases_underweight_when_drift_below_threshold():
    # Current weights close to target (drift < 15%) -> switch_recommended=False, Smart DCA differs
    funds = [
        PvdFundSpec(fund_code="PVD_A", display_name="A", asset_class="EQUITY_GLOBAL"),
        PvdFundSpec(fund_code="PVD_B", display_name="B", asset_class="FIXED_INCOME"),
    ]
    metrics = {
        "PVD_A": PvdFundMetrics(fund_code="PVD_A", current_weight_pct=Decimal("73"), annualized_vol_pct=Decimal("14")),
        "PVD_B": PvdFundMetrics(fund_code="PVD_B", current_weight_pct=Decimal("27"), annualized_vol_pct=Decimal("2")),
    }
    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("10000"),
            funds=funds,
            metrics_by_code=metrics,
            scope="standalone",
            risk_profile="growth",  # 75 equity / 15 fixed (+10 gold redistributed -> ~83/17)
            min_switch_drift_pct=Decimal("15"),
            min_active_weight_pct=Decimal("5"),
        )
    )
    assert res.is_valid is True
    assert res.switch_recommended is False
    # Underweight PVD_A should get even more DCA weight than its target
    assert res.monthly_dca_weights_pct["PVD_A"] >= res.existing_weights_pct["PVD_A"]


def test_evaluate_custom_pvd_weights_what_if():
    inp = PvdOptimizationInput(
        portfolio_id="port_pvd",
        pvd_total_nav_thb=Decimal("1000000"),
        monthly_contribution_thb=Decimal("10000"),
        funds=_sample_funds(),
        metrics_by_code=_sample_metrics(),
        scope="standalone",
    )
    res = evaluate_custom_pvd_weights(
        inp,
        {"PVD_SINSA_GLOB": Decimal("50"), "PVD_SINSA_CARE": Decimal("30"), "PVD_SINSA_FI": Decimal("20")},
    )
    assert res.is_valid is True
    assert res.existing_weights_pct["PVD_SINSA_GLOB"] == Decimal("50.00")
    assert res.after_exposure.equity_pct == Decimal("80.00")
    assert res.after_exposure.fixed_income_pct == Decimal("20.00")

    bad_res = evaluate_custom_pvd_weights(inp, {"PVD_SINSA_GLOB": Decimal("50")})
    assert bad_res.is_valid is False
    assert bad_res.blocking_errors


def test_compute_nav_risk_metrics_and_presets_helpers():
    series_a = [(f"2026-01-{d:02d}", Decimal(str(10 + d * 0.05))) for d in range(1, 26)]
    series_b = [(f"2026-01-{d:02d}", Decimal(str(10 + d * 0.02 + (0.1 if d % 2 else -0.1)))) for d in range(1, 26)]
    metrics, corr = compute_nav_risk_metrics({"A": series_a, "B": series_b}, min_observations=20)
    assert "A" in metrics and "B" in metrics
    assert metrics["A"]["annualized_vol_pct"] > Decimal("0")
    assert ("A", "B") in corr

    ac, reg, eq_r = infer_asset_class_and_region("PVD_MIX30 กองผสม 30/70")
    assert ac == "MIXED"
    assert eq_r == Decimal("0.30")
    assert infer_fx_hedge_mode("TLNDQINCOME-UH", "Nasdaq Unhedged", "TLNDQINCOME-UH", "EQUITY_US") == "unhedged"
    parsed = parse_bulk_fund_lines("1. PVD_SP500 | S&P 500\nPVD_GOLD, ทองคำ")
    assert parsed == [("PVD_SP500", "S&P 500"), ("PVD_GOLD", "ทองคำ")]


def test_core_satellite_guardrails_preserve_global_core_and_cap_satellites():
    from core.portfolio_advisory.pvd_presets import BBLAM_SINSA_FULL_20

    funds = [
        PvdFundSpec(
            fund_code=p.fund_code,
            display_name=p.display_name,
            proxy_symbol=p.proxy_symbol,
            asset_class=p.asset_class,
            region=p.region,
            fx_hedged=p.fx_hedged,
        )
        for p in BBLAM_SINSA_FULL_20
    ]
    # Simulate Reflation macro where broad non-tech leading sectors favor low-vol satellites (IRFO, ASEN)
    metrics = {}
    for p in BBLAM_SINSA_FULL_20:
        vol = Decimal("15.0")
        sectors = {"Information Technology": Decimal("25"), "Financials": Decimal("20")}
        if p.fund_code == "PVD_SINSA_IRFO":
            vol = Decimal("9.5")
            sectors = {"Real Estate": Decimal("100")}
        elif p.fund_code == "PVD_SINSA_ASEN":
            vol = Decimal("11.0")
            sectors = {"Financials": Decimal("40"), "Industrials": Decimal("20"), "Consumer Staples": Decimal("15")}
        elif p.fund_code == "PVD_SINSA_GLOB":
            vol = Decimal("13.2")
            sectors = {"Information Technology": Decimal("22"), "Financials": Decimal("16"), "Health Care": Decimal("14")}
        elif p.asset_class == "FIXED_INCOME":
            vol = Decimal("0.7")
            sectors = {"Fixed Income": Decimal("100")}
        elif p.asset_class == "MONEY_MARKET":
            vol = Decimal("0.1")
            sectors = {"Cash": Decimal("100")}
        elif p.asset_class == "GOLD":
            vol = Decimal("21.4")
            sectors = {"Gold": Decimal("100")}
        metrics[p.fund_code] = PvdFundMetrics(
            fund_code=p.fund_code,
            annualized_vol_pct=vol,
            sector_weights_pct=sectors,
        )

    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="port_b9daad",
            pvd_total_nav_thb=Decimal("400000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            scope="standalone",
            strategy="macro_tilted",
            risk_profile="axis",
            axis_asset_targets={"equity": Decimal("70"), "fixed": Decimal("20"), "gold": Decimal("10")},
            step_size_pct=Decimal("5"),
            min_active_weight_pct=Decimal("5"),
            max_active_funds=5,
            use_macro_tilt=True,
            macro_regime="Reflation",
            macro_leading_sectors=["XLC", "XLY", "XLF", "XLI", "XLB", "XLV", "XLP", "XLU", "XLRE"],
            macro_lagging_sectors=["XLK"],
        )
    )
    assert res.is_valid is True
    assert sum(res.existing_weights_pct.values(), Decimal("0")) == Decimal("100.00")
    assert res.existing_weights_pct["PVD_SINSA_GLOB"] >= Decimal("40.00")
    assert res.existing_weights_pct["PVD_SINSA_IRFO"] <= Decimal("20.00")
    assert res.existing_weights_pct["PVD_SINSA_ASEN"] <= Decimal("20.00")


def test_fixed_income_priority_over_money_market_except_stagflation():
    funds = [
        PvdFundSpec(fund_code="PVD_SINSA_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL"),
        PvdFundSpec(fund_code="PVD_SINSA1", display_name="Money Market", asset_class="MONEY_MARKET"),
        PvdFundSpec(fund_code="PVD_SINSA_FI", display_name="Fixed Income", asset_class="FIXED_INCOME"),
    ]
    metrics = {
        "PVD_SINSA_GLOB": PvdFundMetrics(fund_code="PVD_SINSA_GLOB", annualized_vol_pct=Decimal("13.5")),
        "PVD_SINSA1": PvdFundMetrics(fund_code="PVD_SINSA1", annualized_vol_pct=Decimal("0.10")),
        "PVD_SINSA_FI": PvdFundMetrics(fund_code="PVD_SINSA_FI", annualized_vol_pct=Decimal("0.70")),
    }
    res_reflation = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            risk_profile="growth",
            max_active_funds=2,
            min_active_weight_pct=Decimal("5"),
            macro_regime="Reflation",
        )
    )
    assert res_reflation.existing_weights_pct["PVD_SINSA_FI"] > Decimal("0")
    assert res_reflation.existing_weights_pct["PVD_SINSA1"] == Decimal("0")

    res_stag = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            risk_profile="growth",
            max_active_funds=2,
            min_active_weight_pct=Decimal("5"),
            macro_regime="Stagflation",
        )
    )
    assert res_stag.existing_weights_pct["PVD_SINSA1"] > Decimal("0")
    assert res_stag.existing_weights_pct["PVD_SINSA_FI"] == Decimal("0")


def test_quality_return_drawdown_and_incumbency_buffer():
    from core.portfolio_advisory.pvd_allocator import _score_auto_fund

    funds = [
        PvdFundSpec(fund_code="PVD_A", display_name="Held High Sharpe", asset_class="EQUITY_THEMATIC"),
        PvdFundSpec(fund_code="PVD_B", display_name="Unheld Low Sharpe High DD", asset_class="EQUITY_THEMATIC"),
    ]
    metrics_a = PvdFundMetrics(
        fund_code="PVD_A",
        current_weight_pct=Decimal("12"),
        annualized_vol_pct=Decimal("15.0"),
        return_1y_pct=Decimal("18.0"),
        max_drawdown_pct=Decimal("-10.0"),
    )
    metrics_b = PvdFundMetrics(
        fund_code="PVD_B",
        current_weight_pct=Decimal("0"),
        annualized_vol_pct=Decimal("15.0"),
        return_1y_pct=Decimal("-4.0"),
        max_drawdown_pct=Decimal("-28.0"),
    )
    inp = PvdOptimizationInput(
        portfolio_id="p",
        pvd_total_nav_thb=Decimal("100000"),
        monthly_contribution_thb=Decimal("0"),
        funds=funds,
        metrics_by_code={"PVD_A": metrics_a, "PVD_B": metrics_b},
    )
    sc_a = _score_auto_fund(funds[0], metrics_a, inp)
    sc_b = _score_auto_fund(funds[1], metrics_b, inp)
    assert sc_a["quality_component"] > sc_b["quality_component"]
    assert sc_a["incumbency_bonus"] == Decimal("0.04")
    assert sc_b["incumbency_bonus"] == Decimal("0")
    assert sc_a["score"] > sc_b["score"]


def test_correlation_aware_diversification_prefers_less_correlated_satellite():
    funds = [
        PvdFundSpec(fund_code="CORE", display_name="Core Global", asset_class="EQUITY_GLOBAL"),
        PvdFundSpec(fund_code="SAT_CORR", display_name="Highly Correlated Sat", asset_class="EQUITY_THEMATIC"),
        PvdFundSpec(fund_code="SAT_DIV", display_name="Diversifying Sat", asset_class="EQUITY_THEMATIC"),
    ]
    metrics = {
        c: PvdFundMetrics(fund_code=c, annualized_vol_pct=Decimal("14.0"))
        for c in ("CORE", "SAT_CORR", "SAT_DIV")
    }
    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            pairwise_correlations={
                ("CORE", "SAT_CORR"): Decimal("0.92"),
                ("CORE", "SAT_DIV"): Decimal("0.15"),
                ("SAT_CORR", "SAT_DIV"): Decimal("0.20"),
            },
            risk_profile="aggressive",
            max_active_funds=2,
            min_active_weight_pct=Decimal("5"),
        )
    )
    assert res.existing_weights_pct["CORE"] > Decimal("0")
    assert res.existing_weights_pct["SAT_DIV"] > Decimal("0")
    assert res.existing_weights_pct["SAT_CORR"] == Decimal("0")


def test_true_erc_risk_parity_equalizes_risk_contributions():
    from core.portfolio_advisory.risk_parity import (
        compute_risk_contributions_and_parity,
        solve_equal_risk_contribution_weights,
    )

    vols = {"A": Decimal("15.0"), "B": Decimal("15.0"), "C": Decimal("15.0")}
    corr = {
        ("A", "B"): Decimal("0.85"),
        ("A", "C"): Decimal("0.10"),
        ("B", "C"): Decimal("0.10"),
    }
    erc_w = solve_equal_risk_contribution_weights(
        volatilities=vols,
        pairwise_correlations=corr,
        default_correlation=Decimal("0.30"),
        shrinkage_factor=Decimal("0.00"),
    )
    assert sum(erc_w.values(), Decimal("0")) == Decimal("100.00")
    # Uncorrelated asset C must receive higher weight than pair A/B despite equal vols
    assert erc_w["C"] > erc_w["A"]
    assert abs(erc_w["A"] - erc_w["B"]) <= Decimal("0.05")

    trc = compute_risk_contributions_and_parity(
        weights=erc_w,
        volatilities=vols,
        pairwise_correlations=corr,
        default_correlation=Decimal("0.30"),
        shrinkage_factor=Decimal("0.00"),
    )
    # Each of 3 assets contributes ~33.33% risk
    for code in ("A", "B", "C"):
        assert abs(trc.risk_contributions_pct[code] - Decimal("33.33")) <= Decimal("0.50")


def test_risk_parity_proportional_slots_prevent_redundant_fixed_income_clones():
    from core.portfolio_advisory.pvd_presets import BBLAM_SINSA_FULL_20

    funds = [
        PvdFundSpec(
            fund_code=p.fund_code,
            display_name=p.display_name,
            proxy_symbol=p.proxy_symbol,
            asset_class=p.asset_class,
            region=p.region,
            fx_hedged=p.fx_hedged,
        )
        for p in BBLAM_SINSA_FULL_20
    ]
    metrics = {}
    for p in BBLAM_SINSA_FULL_20:
        vol = Decimal("16.0")
        if p.asset_class in ("FIXED_INCOME", "MONEY_MARKET"):
            vol = Decimal("0.5")
        elif p.asset_class == "GOLD":
            vol = Decimal("20.0")
        elif p.fund_code == "PVD_SINSA_GLOB":
            vol = Decimal("13.2")
        metrics[p.fund_code] = PvdFundMetrics(fund_code=p.fund_code, annualized_vol_pct=vol)

    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="port_b9daad",
            pvd_total_nav_thb=Decimal("400000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            scope="standalone",
            strategy="risk_parity",
            risk_profile="axis",
            axis_asset_targets={"equity": Decimal("70"), "fixed": Decimal("20"), "gold": Decimal("10")},
            step_size_pct=Decimal("1"),
            min_active_weight_pct=Decimal("5"),
            max_active_funds=5,
        )
    )
    assert res.is_valid is True
    active_fixed = [
        r.fund_code for r in res.recommendations
        if r.recommended_weight_pct > Decimal("0") and r.asset_class in ("FIXED_INCOME", "MONEY_MARKET")
    ]
    active_equity = [
        r.fund_code for r in res.recommendations
        if r.recommended_weight_pct > Decimal("0") and r.asset_class not in ("FIXED_INCOME", "MONEY_MARKET", "GOLD")
    ]
    assert active_fixed == ["PVD_SINSA_FI"]
    assert len(active_equity) == 3
    assert "PVD_SINSA_GLOB" in active_equity
    assert res.existing_weights_pct["PVD_SINSA_GOLD"] > Decimal("0")


def test_real_expense_ratio_differentiation_and_full_20_ter_catalog():
    from core.portfolio_advisory.pvd_allocator import _score_auto_fund
    from core.portfolio_advisory.pvd_presets import BBLAM_SINSA_FULL_20, KNOWN_PVD_EXPENSE_RATIO_PCT

    for p in BBLAM_SINSA_FULL_20:
        assert p.fund_code in KNOWN_PVD_EXPENSE_RATIO_PCT
        assert KNOWN_PVD_EXPENSE_RATIO_PCT[p.fund_code] > Decimal("0")

    f_low_ter = PvdFundSpec(fund_code="PVD_SINSA_CARE", display_name="Care 1.38%", asset_class="EQUITY_THEMATIC")
    f_high_ter = PvdFundSpec(fund_code="PVD_SINSA_FTUR", display_name="Future 1.92%", asset_class="EQUITY_THEMATIC")
    m_low = PvdFundMetrics(fund_code="PVD_SINSA_CARE", annualized_vol_pct=Decimal("15.0"))
    m_high = PvdFundMetrics(fund_code="PVD_SINSA_FTUR", annualized_vol_pct=Decimal("15.0"))
    inp = PvdOptimizationInput(
        portfolio_id="p",
        pvd_total_nav_thb=Decimal("100000"),
        monthly_contribution_thb=Decimal("0"),
        funds=[f_low_ter, f_high_ter],
        metrics_by_code={"PVD_SINSA_CARE": m_low, "PVD_SINSA_FTUR": m_high},
    )
    assert _score_auto_fund(f_low_ter, m_low, inp)["score"] > _score_auto_fund(f_high_ter, m_high, inp)["score"]


def test_multi_year_cagr_and_dampened_1y_return_scoring():
    from datetime import date, timedelta
    from core.portfolio_advisory.pvd_allocator import _score_auto_fund

    # 2 years (~730 calendar days) of daily NAV points -> computes return_multi_year_pct
    start = date(2024, 12, 1)
    series_2y = []
    for i in range(0, 731, 7):
        d_str = (start + timedelta(days=i)).isoformat()
        val = Decimal("10") * (Decimal("1.10") ** (Decimal(i) / Decimal("365.25")))
        series_2y.append((d_str, val.quantize(Decimal("0.0001"))))

    nav_map, _ = compute_nav_risk_metrics({"STEADY": series_2y}, min_observations=20)
    assert nav_map["STEADY"]["return_multi_year_pct"] is not None
    assert abs(nav_map["STEADY"]["return_multi_year_pct"] - Decimal("10.0")) <= Decimal("0.5")

    f_steady = PvdFundSpec(fund_code="F_STEADY", display_name="Steady CAGR", asset_class="EQUITY_THEMATIC")
    f_spike = PvdFundSpec(fund_code="F_SPIKE", display_name="1Y Spike Only", asset_class="EQUITY_THEMATIC")
    m_steady = PvdFundMetrics(
        fund_code="F_STEADY",
        annualized_vol_pct=Decimal("15.0"),
        return_multi_year_pct=Decimal("14.0"),
        return_1y_pct=Decimal("14.0"),
    )
    m_spike = PvdFundMetrics(
        fund_code="F_SPIKE",
        annualized_vol_pct=Decimal("15.0"),
        return_multi_year_pct=Decimal("4.0"),
        return_1y_pct=Decimal("60.0"),  # Should be dampened and down-weighted vs 65% multi-year CAGR
    )
    inp = PvdOptimizationInput(
        portfolio_id="p",
        pvd_total_nav_thb=Decimal("100000"),
        monthly_contribution_thb=Decimal("0"),
        funds=[f_steady, f_spike],
        metrics_by_code={"F_STEADY": m_steady, "F_SPIKE": m_spike},
    )
    assert _score_auto_fund(f_steady, m_steady, inp)["quality_component"] > _score_auto_fund(f_spike, m_spike, inp)["quality_component"]


def test_regional_concentration_cap_limits_combined_asia_em_satellites():
    funds = [
        PvdFundSpec(fund_code="CORE_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL", region="Global"),
        PvdFundSpec(fund_code="ASIA_1", display_name="ASEAN", asset_class="EQUITY_ASIA_EM", region="Asia"),
        PvdFundSpec(fund_code="ASIA_2", display_name="Japan", asset_class="EQUITY_ASIA_EM", region="Japan"),
        PvdFundSpec(fund_code="ASIA_3", display_name="China", asset_class="EQUITY_ASIA_EM", region="China"),
    ]
    metrics = {
        "CORE_GLOB": PvdFundMetrics(fund_code="CORE_GLOB", annualized_vol_pct=Decimal("14.0")),
        "ASIA_1": PvdFundMetrics(fund_code="ASIA_1", annualized_vol_pct=Decimal("10.0")),
        "ASIA_2": PvdFundMetrics(fund_code="ASIA_2", annualized_vol_pct=Decimal("10.5")),
        "ASIA_3": PvdFundMetrics(fund_code="ASIA_3", annualized_vol_pct=Decimal("11.0")),
    }
    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            risk_profile="aggressive",  # 88% equity
            max_active_funds=4,
            min_active_weight_pct=Decimal("5"),
        )
    )
    assert res.is_valid is True
    asia_sum = (
        res.existing_weights_pct["ASIA_1"]
        + res.existing_weights_pct["ASIA_2"]
        + res.existing_weights_pct["ASIA_3"]
    )
    assert asia_sum <= Decimal("25.00")
    assert res.existing_weights_pct["CORE_GLOB"] >= Decimal("63.00")


def test_satellite_asset_class_group_cap_limits_combined_reit_weight():
    funds = [
        PvdFundSpec(fund_code="CORE_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL", region="Global"),
        PvdFundSpec(fund_code="REIT_1", display_name="Global Infra", asset_class="REIT", region="Global"),
        PvdFundSpec(fund_code="REIT_2", display_name="Asia Infra", asset_class="REIT", region="Global"),
    ]
    metrics = {
        "CORE_GLOB": PvdFundMetrics(fund_code="CORE_GLOB", annualized_vol_pct=Decimal("14.0")),
        "REIT_1": PvdFundMetrics(fund_code="REIT_1", annualized_vol_pct=Decimal("10.0")),
        "REIT_2": PvdFundMetrics(fund_code="REIT_2", annualized_vol_pct=Decimal("10.5")),
    }
    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            risk_profile="aggressive",  # 88% equity
            max_active_funds=3,
            min_active_weight_pct=Decimal("5"),
        )
    )
    assert res.is_valid is True
    reit_sum = res.existing_weights_pct["REIT_1"] + res.existing_weights_pct["REIT_2"]
    assert reit_sum <= Decimal("20.00")
    assert res.existing_weights_pct["CORE_GLOB"] >= Decimal("68.00")


def test_greedy_slot_selection_diversifies_away_from_duplicate_reit_satellite():
    funds = [
        PvdFundSpec(fund_code="CORE_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL", region="Global"),
        PvdFundSpec(fund_code="REIT_1", display_name="Global Infra", asset_class="REIT", region="Global"),
        PvdFundSpec(fund_code="REIT_2", display_name="Asia Infra", asset_class="REIT", region="Global"),
        PvdFundSpec(fund_code="CARE", display_name="Global Healthcare", asset_class="EQUITY_THEMATIC", region="Global"),
    ]
    metrics = {
        "CORE_GLOB": PvdFundMetrics(fund_code="CORE_GLOB", annualized_vol_pct=Decimal("14.0")),
        "REIT_1": PvdFundMetrics(fund_code="REIT_1", annualized_vol_pct=Decimal("10.0")),
        "REIT_2": PvdFundMetrics(fund_code="REIT_2", annualized_vol_pct=Decimal("10.2")),
        "CARE": PvdFundMetrics(fund_code="CARE", annualized_vol_pct=Decimal("11.2")),
    }
    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            risk_profile="aggressive",
            max_active_funds=3,
            min_active_weight_pct=Decimal("5"),
        )
    )
    assert res.is_valid is True
    active_reits = [c for c in ("REIT_1", "REIT_2") if res.existing_weights_pct[c] > Decimal("0")]
    assert len(active_reits) == 1
    assert res.existing_weights_pct["CARE"] > Decimal("0")


def test_risk_parity_fixed_bucket_prefers_intermediate_bond_over_ultra_short():
    funds = [
        PvdFundSpec(fund_code="PVD_SINSA_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL", region="Global"),
        PvdFundSpec(fund_code="PVD_SINSA_FI", display_name="BFPVD", asset_class="FIXED_INCOME", region="Thailand"),
        PvdFundSpec(fund_code="PVD_SINSA_TNTV", display_name="B-TNTV", asset_class="FIXED_INCOME", region="Thailand"),
        PvdFundSpec(fund_code="PVD_SINSA1", display_name="MMF", asset_class="MONEY_MARKET", region="Thailand"),
        PvdFundSpec(fund_code="PVD_SINSA_GOLD", display_name="Gold", asset_class="GOLD", region="Global"),
    ]
    metrics = {
        "PVD_SINSA_GLOB": PvdFundMetrics(fund_code="PVD_SINSA_GLOB", annualized_vol_pct=Decimal("14.0")),
        "PVD_SINSA_FI": PvdFundMetrics(fund_code="PVD_SINSA_FI", annualized_vol_pct=Decimal("0.68")),
        "PVD_SINSA_TNTV": PvdFundMetrics(fund_code="PVD_SINSA_TNTV", annualized_vol_pct=Decimal("0.10")),
        "PVD_SINSA1": PvdFundMetrics(fund_code="PVD_SINSA1", annualized_vol_pct=Decimal("0.08")),
        "PVD_SINSA_GOLD": PvdFundMetrics(fund_code="PVD_SINSA_GOLD", annualized_vol_pct=Decimal("15.0")),
    }
    res_reflation = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            strategy="risk_parity",
            risk_profile="axis",
            axis_asset_targets={"equity": Decimal("46"), "fixed": Decimal("44"), "gold": Decimal("10")},
            macro_regime="Reflation",
            max_active_funds=5,
            min_active_weight_pct=Decimal("1"),
        )
    )
    assert res_reflation.is_valid is True
    assert res_reflation.existing_weights_pct["PVD_SINSA_FI"] > res_reflation.existing_weights_pct["PVD_SINSA_TNTV"]

    res_stagflation = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            strategy="risk_parity",
            risk_profile="axis",
            axis_asset_targets={"equity": Decimal("46"), "fixed": Decimal("44"), "gold": Decimal("10")},
            macro_regime="Stagflation",
            max_active_funds=5,
            min_active_weight_pct=Decimal("1"),
        )
    )
    assert res_stagflation.is_valid is True
    assert res_stagflation.existing_weights_pct["PVD_SINSA1"] > res_stagflation.existing_weights_pct["PVD_SINSA_FI"]


def test_risk_parity_attribution_reports_exact_erc_delta_and_honest_bucket_labels():
    funds = [
        PvdFundSpec(fund_code="PVD_SINSA_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL", region="Global"),
        PvdFundSpec(fund_code="PVD_SINSA_IRFO", display_name="Asia Infra", asset_class="REIT", region="Asia"),
        PvdFundSpec(fund_code="PVD_SINSA_FI", display_name="BFPVD", asset_class="FIXED_INCOME", region="Thailand"),
        PvdFundSpec(fund_code="PVD_SINSA_GOLD", display_name="Gold", asset_class="GOLD", region="Global"),
    ]
    metrics = {
        "PVD_SINSA_GLOB": PvdFundMetrics(fund_code="PVD_SINSA_GLOB", annualized_vol_pct=Decimal("16.0")),
        "PVD_SINSA_IRFO": PvdFundMetrics(fund_code="PVD_SINSA_IRFO", annualized_vol_pct=Decimal("9.5")),
        "PVD_SINSA_FI": PvdFundMetrics(fund_code="PVD_SINSA_FI", annualized_vol_pct=Decimal("0.68")),
        "PVD_SINSA_GOLD": PvdFundMetrics(fund_code="PVD_SINSA_GOLD", annualized_vol_pct=Decimal("20.0")),
    }
    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code=metrics,
            strategy="risk_parity",
            risk_profile="axis",
            axis_asset_targets={"equity": Decimal("75"), "fixed": Decimal("15"), "gold": Decimal("10")},
            max_active_funds=4,
            min_active_weight_pct=Decimal("5"),
        )
    )
    assert res.is_valid is True
    recs = {r.fund_code: r for r in res.recommendations}

    # Fixed and Gold buckets use Risk-Balanced SAA/Duration rather than fake +1.00% ERC delta
    fi_attr = recs["PVD_SINSA_FI"].attribution
    assert fi_attr.risk_parity_adjustment_pct == Decimal("0.00")
    assert fi_attr.saa_base_pct == recs["PVD_SINSA_FI"].recommended_weight_pct
    assert "ERC Risk-Parity" not in fi_attr.summary_reason
    assert "Risk-Balanced (Duration)" in fi_attr.summary_reason

    gd_attr = recs["PVD_SINSA_GOLD"].attribution
    assert gd_attr.risk_parity_adjustment_pct == Decimal("0.00")
    assert gd_attr.saa_base_pct == recs["PVD_SINSA_GOLD"].recommended_weight_pct
    assert "ERC Risk-Parity" not in gd_attr.summary_reason
    assert "Risk-Balanced" in gd_attr.summary_reason

    # Multi-fund equity bucket carries real ERC Risk-Parity label and near-zero sum of deltas
    eq_deltas = (
        recs["PVD_SINSA_GLOB"].attribution.risk_parity_adjustment_pct
        + recs["PVD_SINSA_IRFO"].attribution.risk_parity_adjustment_pct
    )
    assert abs(eq_deltas) <= Decimal("0.02")
    assert "ERC Risk-Parity" in recs["PVD_SINSA_GLOB"].attribution.summary_reason
    assert "ERC Risk-Parity" in recs["PVD_SINSA_IRFO"].attribution.summary_reason


def test_thai_equity_competes_fairly_without_hardcoded_penalty():
    """Domestic Thai equity with superior risk-adjusted returns & low TER competes as satellite across strategies."""
    funds = [
        PvdFundSpec(fund_code="PVD_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL", region="Global"),
        PvdFundSpec(
            fund_code="PVD_THAI",
            display_name="Thai Equity",
            asset_class="EQUITY_TH",
            region="Thailand",
            expense_ratio_pct=Decimal("0.60"),
        ),
        PvdFundSpec(
            fund_code="PVD_ASIA",
            display_name="Weak Asia",
            asset_class="EQUITY_ASIA_EM",
            region="Asia",
            expense_ratio_pct=Decimal("2.10"),
        ),
        PvdFundSpec(fund_code="PVD_FI", display_name="Bond", asset_class="FIXED_INCOME", region="Thailand"),
        PvdFundSpec(fund_code="PVD_GOLD", display_name="Gold", asset_class="GOLD", region="Global"),
    ]
    metrics = {
        "PVD_GLOB": PvdFundMetrics(
            fund_code="PVD_GLOB",
            annualized_vol_pct=Decimal("14.0"),
            return_multi_year_pct=Decimal("8.0"),
            return_1y_pct=Decimal("7.0"),
            max_drawdown_pct=Decimal("-12.0"),
        ),
        "PVD_THAI": PvdFundMetrics(
            fund_code="PVD_THAI",
            annualized_vol_pct=Decimal("12.0"),
            return_multi_year_pct=Decimal("14.0"),
            return_1y_pct=Decimal("12.0"),
            max_drawdown_pct=Decimal("-9.0"),
        ),
        "PVD_ASIA": PvdFundMetrics(
            fund_code="PVD_ASIA",
            annualized_vol_pct=Decimal("22.0"),
            return_multi_year_pct=Decimal("1.0"),
            return_1y_pct=Decimal("-3.0"),
            max_drawdown_pct=Decimal("-28.0"),
        ),
        "PVD_FI": PvdFundMetrics(fund_code="PVD_FI", annualized_vol_pct=Decimal("1.2")),
        "PVD_GOLD": PvdFundMetrics(fund_code="PVD_GOLD", annualized_vol_pct=Decimal("15.0")),
    }
    for strat in ("macro_tilted", "strategic_core", "risk_parity"):
        res = optimize_pvd_allocation(
            PvdOptimizationInput(
                portfolio_id="p_thai",
                pvd_total_nav_thb=Decimal("200000"),
                monthly_contribution_thb=Decimal("5000"),
                funds=funds,
                metrics_by_code=metrics,
                strategy=strat,
                risk_profile="growth",
                use_macro_tilt=(strat == "macro_tilted"),
                macro_regime="Reflation",
                max_active_funds=4,
                min_active_weight_pct=Decimal("5"),
            )
        )
        assert res.is_valid is True
        w_thai = res.existing_weights_pct["PVD_THAI"]
        assert Decimal("5") <= w_thai <= Decimal("18"), f"{strat} gave Thai={w_thai}"
        assert res.existing_weights_pct["PVD_ASIA"] == Decimal("0.00")


def test_macro_region_score_normalizes_iso_and_alias_keys():
    """Macro region scores using ISO/alias keys (TH, US, JP, CN) must score matching funds."""
    from core.portfolio_advisory.pvd_allocator import _score_auto_fund

    inp = PvdOptimizationInput(
        portfolio_id="p_reg",
        pvd_total_nav_thb=Decimal("100000"),
        monthly_contribution_thb=Decimal("0"),
        funds=[],
        metrics_by_code={},
        strategy="macro_tilted",
        use_macro_tilt=True,
        macro_regime="Reflation",
        macro_region_scores={
            "TH": Decimal("0.50"),
            "US": Decimal("0.40"),
            "JP": Decimal("0.30"),
            "CN": Decimal("-0.40"),
        },
    )
    thai = PvdFundSpec(fund_code="F_TH", display_name="Thai", asset_class="EQUITY_TH", region="Thailand")
    usa = PvdFundSpec(fund_code="F_US", display_name="USA", asset_class="EQUITY_US", region="USA")
    jp = PvdFundSpec(fund_code="F_JP", display_name="Japan", asset_class="EQUITY_ASIA_EM", region="Japan")
    cn = PvdFundSpec(fund_code="F_CN", display_name="China", asset_class="EQUITY_ASIA_EM", region="China")
    m = PvdFundMetrics(fund_code="X", annualized_vol_pct=Decimal("15.0"))

    assert _score_auto_fund(thai, m, inp)["macro_component"] > Decimal("0")
    assert _score_auto_fund(usa, m, inp)["macro_component"] > Decimal("0")
    assert _score_auto_fund(jp, m, inp)["macro_component"] > Decimal("0")
    assert _score_auto_fund(cn, m, inp)["macro_component"] < Decimal("0")


def test_mixed_and_single_region_funds_not_treated_as_core_equity():
    """MIXED, country-specific Europe/Japan funds are satellites; MIXED is deprioritized vs pure building blocks."""
    from core.portfolio_advisory.pvd_allocator import _is_core_equity

    ac_jp, reg_jp, _ = infer_asset_class_and_region("B-NIPPON Japan Equity Fund")
    assert ac_jp == "EQUITY_ASIA_EM"
    assert reg_jp == "Japan"

    jp_spec = PvdFundSpec(fund_code="PVD_JP", display_name="Japan", asset_class=ac_jp, region=reg_jp)
    eu_spec = PvdFundSpec(fund_code="PVD_EU", display_name="Europe", asset_class="EQUITY_GLOBAL", region="Europe")
    mix_spec = PvdFundSpec(
        fund_code="PVD_MIX", display_name="B-SENIOR", asset_class="MIXED", region="Thailand", equity_ratio_override=Decimal("0.30")
    )
    glob_spec = PvdFundSpec(fund_code="PVD_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL", region="Global")
    fi_spec = PvdFundSpec(fund_code="PVD_FI", display_name="Bond", asset_class="FIXED_INCOME", region="Thailand")

    assert _is_core_equity(glob_spec) is True
    assert _is_core_equity(jp_spec) is False
    assert _is_core_equity(eu_spec) is False
    assert _is_core_equity(mix_spec) is False

    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p_mix",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=[glob_spec, mix_spec, fi_spec],
            metrics_by_code={
                "PVD_GLOB": PvdFundMetrics(fund_code="PVD_GLOB", annualized_vol_pct=Decimal("14.0")),
                "PVD_MIX": PvdFundMetrics(fund_code="PVD_MIX", annualized_vol_pct=Decimal("8.0")),
                "PVD_FI": PvdFundMetrics(fund_code="PVD_FI", annualized_vol_pct=Decimal("1.5")),
            },
            strategy="strategic_core",
            risk_profile="balanced",
            max_active_funds=2,
            min_active_weight_pct=Decimal("5"),
        )
    )
    assert res.is_valid is True
    assert res.existing_weights_pct["PVD_GLOB"] > Decimal("0")
    assert res.existing_weights_pct["PVD_FI"] > Decimal("0")
    assert res.existing_weights_pct["PVD_MIX"] == Decimal("0.00")


def test_risk_parity_respects_zero_gold_axis_target():
    """Risk-parity must not force gold > 0% when user Axis explicitly targets gold = 0%."""
    funds = [
        PvdFundSpec(fund_code="PVD_GLOB", display_name="Global", asset_class="EQUITY_GLOBAL", region="Global"),
        PvdFundSpec(fund_code="PVD_FI", display_name="Bond", asset_class="FIXED_INCOME", region="Thailand"),
        PvdFundSpec(fund_code="PVD_GOLD", display_name="Gold", asset_class="GOLD", region="Global"),
    ]
    res = optimize_pvd_allocation(
        PvdOptimizationInput(
            portfolio_id="p_nogold",
            pvd_total_nav_thb=Decimal("100000"),
            monthly_contribution_thb=Decimal("0"),
            funds=funds,
            metrics_by_code={
                "PVD_GLOB": PvdFundMetrics(fund_code="PVD_GLOB", annualized_vol_pct=Decimal("15.0")),
                "PVD_FI": PvdFundMetrics(fund_code="PVD_FI", annualized_vol_pct=Decimal("1.5")),
                "PVD_GOLD": PvdFundMetrics(fund_code="PVD_GOLD", annualized_vol_pct=Decimal("14.0")),
            },
            strategy="risk_parity",
            risk_profile="axis",
            axis_asset_targets={"equity": Decimal("80"), "fixed": Decimal("20"), "gold": Decimal("0")},
            max_active_funds=3,
            min_active_weight_pct=Decimal("5"),
        )
    )
    assert res.is_valid is True
    assert res.existing_weights_pct["PVD_GOLD"] == Decimal("0.00")
    assert res.after_exposure.gold_pct == Decimal("0.00")
    assert res.after_exposure.equity_pct == Decimal("65.00")
    assert res.after_exposure.fixed_income_pct == Decimal("35.00")


def test_high_sharpe_global_infra_outranks_low_return_reit_in_macro_tilted_while_risk_parity_favors_low_vol():
    """High risk-adjusted return infra beats low-CAGR REIT in macro_tilted, while risk_parity keeps low-vol/corr REIT."""
    funds = [
        PvdFundSpec(fund_code="PVD_SINSA_GLOB", display_name="Global Core", asset_class="EQUITY_GLOBAL", region="Global", expense_ratio_pct=Decimal("1.38")),
        PvdFundSpec(fund_code="PVD_SINSA_FI", display_name="Bond", asset_class="FIXED_INCOME", region="Thailand", expense_ratio_pct=Decimal("0.42")),
        PvdFundSpec(fund_code="PVD_SINSA_GOLD", display_name="Gold", asset_class="GOLD", region="Global", expense_ratio_pct=Decimal("0.79")),
        PvdFundSpec(fund_code="PVD_SINSA_GINF", display_name="Global Infra", asset_class="REIT", region="Global", expense_ratio_pct=Decimal("1.28")),
        PvdFundSpec(fund_code="PVD_SINSA_IRFO", display_name="Asia Infra REIT", asset_class="REIT", region="Asia", expense_ratio_pct=Decimal("1.40")),
    ]
    metrics = {
        "PVD_SINSA_GLOB": PvdFundMetrics(
            fund_code="PVD_SINSA_GLOB",
            annualized_vol_pct=Decimal("13.24"),
            return_multi_year_pct=Decimal("5.03"),
            return_1y_pct=Decimal("2.58"),
            max_drawdown_pct=Decimal("-13.12"),
        ),
        "PVD_SINSA_FI": PvdFundMetrics(
            fund_code="PVD_SINSA_FI",
            annualized_vol_pct=Decimal("0.68"),
            return_multi_year_pct=Decimal("2.58"),
            return_1y_pct=Decimal("1.67"),
            max_drawdown_pct=Decimal("-0.83"),
        ),
        "PVD_SINSA_GOLD": PvdFundMetrics(
            fund_code="PVD_SINSA_GOLD",
            annualized_vol_pct=Decimal("21.51"),
            return_multi_year_pct=Decimal("16.05"),
            return_1y_pct=Decimal("-7.14"),
            max_drawdown_pct=Decimal("-30.05"),
        ),
        "PVD_SINSA_GINF": PvdFundMetrics(
            fund_code="PVD_SINSA_GINF",
            annualized_vol_pct=Decimal("11.62"),
            return_multi_year_pct=Decimal("11.62"),
            return_1y_pct=Decimal("12.53"),
            max_drawdown_pct=Decimal("-9.77"),
            sector_weights_pct={
                "Utilities": Decimal("53.5"),
                "Industrials": Decimal("23.1"),
                "Energy": Decimal("20.8"),
                "Real Estate": Decimal("2.6"),
            },
        ),
        "PVD_SINSA_IRFO": PvdFundMetrics(
            fund_code="PVD_SINSA_IRFO",
            annualized_vol_pct=Decimal("9.67"),
            return_multi_year_pct=Decimal("2.92"),
            return_1y_pct=Decimal("0.61"),
            max_drawdown_pct=Decimal("-10.95"),
            sector_weights_pct={"Real Estate": Decimal("100.0")},
        ),
    }
    corrs = {
        ("PVD_SINSA_GINF", "PVD_SINSA_GLOB"): Decimal("0.43"),
        ("PVD_SINSA_GLOB", "PVD_SINSA_IRFO"): Decimal("0.09"),
    }
    common_kwargs = dict(
        portfolio_id="p_infra",
        pvd_total_nav_thb=Decimal("400000"),
        monthly_contribution_thb=Decimal("0"),
        funds=funds,
        metrics_by_code=metrics,
        pairwise_correlations=corrs,
        scope="standalone",
        risk_profile="axis",
        axis_asset_targets={"equity": Decimal("75"), "fixed": Decimal("15"), "gold": Decimal("10")},
        macro_regime="Reflation",
        macro_leading_sectors=["XLRE", "XLU", "XLI"],
        macro_lagging_sectors=["XLE"],
        max_active_funds=4,
        min_active_weight_pct=Decimal("5"),
    )

    macro_res = optimize_pvd_allocation(PvdOptimizationInput(strategy="macro_tilted", **common_kwargs))
    assert macro_res.is_valid is True
    assert macro_res.existing_weights_pct["PVD_SINSA_GINF"] > Decimal("0")
    assert macro_res.existing_weights_pct["PVD_SINSA_IRFO"] == Decimal("0.00")

    rp_res = optimize_pvd_allocation(PvdOptimizationInput(strategy="risk_parity", **common_kwargs))
    assert rp_res.is_valid is True
    assert rp_res.existing_weights_pct["PVD_SINSA_IRFO"] > Decimal("0")
    assert rp_res.existing_weights_pct["PVD_SINSA_GINF"] == Decimal("0.00")


def test_trim_fund_return_series_keeps_gaps_that_overlap_the_window():
    nav = [("2023-12-29", Decimal("10")), ("2024-06-28", Decimal("10")), ("2024-12-30", Decimal("10")),
           ("2025-12-30", Decimal("11")), ("2026-12-18", Decimal("12"))]
    facts = FundFacts(dividends=(), annual_returns_pct=((2024, Decimal("5")),))
    full = build_fund_return_series(nav, facts)

    # Trimming before building loses the 2023 year-end needed to see the 2024 gap.
    assert build_fund_return_series(nav[2:], facts).dividend_data_quality == "COMPLETE"
    overlapping = trim_fund_return_series(full, 756)
    assert (overlapping.dividend_data_quality, overlapping.mismatched_years) == ("PARTIAL", (2024,))
    assert [d for d, _ in overlapping.series] == ["2024-12-30", "2025-12-30", "2026-12-18"]
    # A gap that ended before the window cannot affect the metrics.
    recent = trim_fund_return_series(full, 400)
    assert (recent.dividend_data_quality, recent.mismatched_years) == ("COMPLETE", ())


def test_nav_risk_metrics_1y_matches_fund_page_window():
    """No NAV on the anniversary: use the last NAV before it, never a closer one after it."""
    from core.portfolio.fund_performance_calculator import compute_single_fund_performance

    nav = [
        ("2025-12-15", Decimal("10")),  # last NAV before the 2025-12-18 anniversary
        ("2025-12-19", Decimal("12")),  # nearer to it, but inside the year
        *((f"2026-{month:02d}-15", Decimal("11")) for month in range(1, 12)),
        ("2026-12-18", Decimal("13")),
    ]
    metrics, _ = compute_nav_risk_metrics({"A": nav}, min_observations=5)
    assert metrics["A"]["return_1y_pct"] == Decimal("30.00")
    assert compute_single_fund_performance("A", nav, min_observations=5).returns.return_1y_pct == Decimal("30.00")

    # History that starts after the anniversary has no 1Y return, as on the fund page.
    metrics, _ = compute_nav_risk_metrics({"A": nav[1:]}, min_observations=5)
    assert metrics["A"]["return_1y_pct"] is None
