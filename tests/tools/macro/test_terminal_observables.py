import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock
from schemas.macro_schemas import MarketObservable
from tools.macro.terminal_observables import (
    build_thai_market_observables,
    build_rates_observables,
    build_thai_market_stance,
)
from tools.market.terminal_v2.domain.models import (
    ThaiFundFlowSnapshot,
    InvestorTypeRow,
    MarketBreadth,
    MarketValuation,
    ThaiRetailGoldQuote,
    GoldPriceDetail,
    TreasuryYieldCurveSnapshot,
    TreasuryYieldPoint,
    GlobalPolicyRateSnapshot,
    PolicyRateItem,
    FinancialStressSnapshot,
)


def test_build_thai_market_observables_from_mock_service():
    mock_terminal = MagicMock()

    flow_snapshot = ThaiFundFlowSnapshot(
        market="SET",
        as_of="2026-09-25",
        total_value=45210340000.0,
        investors=(
            InvestorTypeRow("Local Institutions", "Local Institutions", 4.2e9, 3.8e9, 400000000.0),
            InvestorTypeRow("Proprietary Trading", "Proprietary Trading", 3.1e9, 3.2e9, -100000000.0),
            InvestorTypeRow("Foreign Investors", "Foreign Investors", 24.5e9, 23.0e9, 1500000000.0),
            InvestorTypeRow("Retail Investors", "Retail Investors", 13.41e9, 15.21e9, -1800000000.0),
        ),
    )
    mock_terminal.get_investor_flow.return_value = flow_snapshot

    breadth_snapshot = MarketBreadth(
        market="SET",
        as_of="2026-09-25",
        gainers=285,
        losers=190,
        unchanged=160,
    )
    mock_terminal.get_market_breadth.return_value = breadth_snapshot

    valuation_snapshot = MarketValuation(
        market="SET",
        as_of="2026-09-25",
        market_cap=1.85e13,
        pe_ratio=15.2,
        pbv_ratio=1.35,
        dividend_yield=3.42,
        turnover_ratio=45.2,
    )
    mock_terminal.get_market_valuation.return_value = valuation_snapshot

    gold_quote = ThaiRetailGoldQuote(
        source="Gold Traders Association",
        unit="THB/Baht-weight",
        bar=GoldPriceDetail(buy=40500.0, sell=40600.0),
        ornament=GoldPriceDetail(buy=39800.0, sell=41100.0),
        announced_at="2026-09-26 09:20:00",
    )
    mock_terminal.get_retail_gold.return_value = gold_quote

    observables = build_thai_market_observables(terminal_service=mock_terminal)

    assert len(observables) >= 8

    # Foreign flow check
    foreign_obs = next(o for o in observables if o.observable_id == "obs_set_flow_foreign")
    assert foreign_obs.value == "1500.00"
    assert foreign_obs.unit == "THB Mil"
    assert foreign_obs.status == "verified"

    # Breadth check
    ad_obs = next(o for o in observables if o.observable_id == "obs_set_advance_decline_ratio")
    assert ad_obs.value == "1.50"
    assert ad_obs.unit == "ratio"

    # Valuation check
    pe_obs = next(o for o in observables if o.observable_id == "obs_set_valuation_pe")
    assert pe_obs.value == "15.20"

    # Gold check
    gold_obs = next(o for o in observables if o.observable_id == "obs_gta_gold_bar_sell")
    assert gold_obs.value == "40600.00"
    assert gold_obs.unit == "THB/Baht-weight"


def test_build_rates_observables_from_mock_service():
    mock_data_service = MagicMock()

    curve_snapshot = TreasuryYieldCurveSnapshot(
        observation_date="2026-09-25",
        yields=(
            TreasuryYieldPoint("3 Mo", 5.35),
            TreasuryYieldPoint("2 Yr", 4.90),
            TreasuryYieldPoint("10 Yr", 4.55),
        ),
        spread_10y_2y_bps=-35.0,
        spread_10y_3m_bps=-80.0,
    )
    mock_data_service.get_treasury_yield_curve.return_value = curve_snapshot

    policy_snapshot = GlobalPolicyRateSnapshot(
        as_of_date="2026-09-20",
        rates=(
            PolicyRateItem("United States", 5.25, "Target Rate", "2024-07-31", "USD", "Fed"),
            PolicyRateItem("Thailand", 2.50, "Repo Rate", "2023-09-27", "THB", "BOT"),
        ),
    )
    mock_data_service.get_global_policy_rates.return_value = policy_snapshot

    fsi_snapshot = FinancialStressSnapshot(
        as_of_date="2026-09-25",
        published_at="2026-09-25",
        fsi_value=-0.42,
        categories=(),
        trend_90d=(),
    )
    mock_data_service.get_financial_stress.return_value = fsi_snapshot

    observables = build_rates_observables(terminal_data_service=mock_data_service)

    assert len(observables) >= 6

    # 10Y Yield
    y10_obs = next(o for o in observables if o.observable_id == "obs_ust_10y_yield")
    assert y10_obs.value == "4.55"
    assert y10_obs.unit == "%"

    # 10Y-2Y Spread
    spread_obs = next(o for o in observables if o.observable_id == "obs_spread_us_10y_2y_bps")
    assert spread_obs.value == "-35.0"
    assert spread_obs.unit == "bps"

    # Differential US-TH
    diff_obs = next(o for o in observables if o.observable_id == "obs_diff_us_th_policy_rate_bis")
    assert diff_obs.value == "275.0"
    assert diff_obs.unit == "bps"

    # OFR Stress
    stress_obs = next(o for o in observables if o.observable_id == "obs_ofr_financial_stress")
    assert stress_obs.value == "-0.42"
    assert stress_obs.unit == "pts"


def test_rates_include_dashboard_auctions_volatilities_and_global_policy_rates():
    from tools.market.terminal_v2.domain.models import AuctionDemandSnapshot, CommodityVolSnapshot

    service = MagicMock()
    service.get_treasury_yield_curve.return_value = TreasuryYieldCurveSnapshot(
        observation_date='2026-10-02', yields=(TreasuryYieldPoint('30 Yr', 4.8),),
    )
    service.get_global_policy_rates.return_value = GlobalPolicyRateSnapshot(
        as_of_date='2026-10-04', rates=(
            PolicyRateItem('US', 3.625, 'Midpoint', '2026-08', 'USD', 'Fed'),
            PolicyRateItem('TH', 1.0, 'Repo', '2026-08', 'THB', 'BOT'),
            PolicyRateItem('JP', 1.0, 'Call', '2026-08', 'JPY', 'BOJ'),
        ),
    )
    def auction(security_type, security_term):
        if security_type == 'Note':
            raise RuntimeError('Note temporarily unavailable')
        return AuctionDemandSnapshot(security_type, security_term, '2026-09-28', 2.99,
                                     None, 3.5, 3.4, 1e10, 1e10, 2.8, 0.19, 8,
                                     'Treasury', '2026-09-28', 0.0)
    service.get_auction_demand_summary.side_effect = auction
    service.get_commodity_volatility.side_effect = lambda symbol: CommodityVolSnapshot(
        symbol, 'ETF options', '2026-10-02', 25.0, -0.5, 60.0, 252, 'normal',
        'Cboe', '2026-10-02', 0.0,
    )
    observables = {o.observable_id: o for o in build_rates_observables(service, '2026-10-04')}
    assert observables['obs_us_policy_rate_bis'].value == '3.625'
    assert observables['obs_jp_policy_rate_bis'].value == '1.00'
    assert observables['obs_ust_30_yr_yield'].value == '4.80'
    assert observables['obs_treasury_auction_bid_to_cover_13w'].metadata['prior_mean_bid_to_cover'] == 2.8
    assert 'obs_treasury_auction_bid_to_cover_10y' not in observables
    for obs_id in ('obs_cboe_gold_volatility_gvz', 'obs_cboe_silver_volatility_vxslv', 'obs_cboe_oil_volatility_ovx'):
        assert observables[obs_id].metadata['percentile_52w'] == 60.0


def test_thai_verified_record_expires_and_missing_date_stays_unverified():
    from tools.macro.adapters.thai_hard_data_adapter import ThaiHardDataAdapter, ThaiHardDataRecord

    records = {
        'TH_PUBLIC_DEBT_TOTAL': ThaiHardDataRecord(
            'TH_PUBLIC_DEBT_TOTAL', 'Thailand Public Debt', 'MOF', 'Monthly', 'Million THB',
            value=12000000, observed_at='2026-02-28', is_verified=True, status='verified',
        ),
        'TH_REAL_GDP': ThaiHardDataRecord(
            'TH_REAL_GDP', 'Real GDP YoY', 'NESDC', 'Quarterly', '%',
            value=2.3, is_verified=True, status='verified',
        ),
    }
    observables = {o.observable_id: o for o in ThaiHardDataAdapter(override_records=records).as_observables('2026-10-04')}
    assert observables['obs_th_public_debt_mof'].status == 'stale'
    assert not observables['obs_th_public_debt_mof'].is_valid
    assert observables['obs_th_gdp_nesdc'].observed_at == '1970-01-01'
    assert not observables['obs_th_gdp_nesdc'].is_valid


def test_build_thai_market_stance_aggregation():
    obs_list = [
        MarketObservable(
            observable_id="obs_set_flow_foreign",
            asset_bucket="equities",
            region="Thailand",
            indicator="SET Foreign Flow",
            value="1500.00",
            unit="THB Mil",
            observed_at="2026-09-25",
            source_file="test.md",
        ),
        MarketObservable(
            observable_id="obs_set_advance_decline_ratio",
            asset_bucket="equities",
            region="Thailand",
            indicator="SET AD Ratio",
            value="1.50",
            unit="ratio",
            observed_at="2026-09-25",
            source_file="test.md",
        ),
        MarketObservable(
            observable_id="obs_set_valuation_pe",
            asset_bucket="equities",
            region="Thailand",
            indicator="SET PE",
            value="15.20",
            unit="ratio",
            observed_at="2026-09-25",
            source_file="test.md",
        ),
        MarketObservable(
            observable_id="obs_gta_gold_bar_sell",
            asset_bucket="commodities",
            region="Thailand",
            indicator="GTA Gold",
            value="40600.00",
            unit="THB/Baht-weight",
            observed_at="2026-09-25",
            source_file="test.md",
        ),
        MarketObservable(
            observable_id="obs_diff_us_th_policy_rate_bis",
            asset_bucket="cash",
            region="Global",
            indicator="Rate Diff",
            value="275.0",
            unit="bps",
            observed_at="2026-09-25",
            source_file="test.md",
        ),
    ]

    stance = build_thai_market_stance(obs_list)

    assert stance["investor_flow"]["foreign_net_mb"] == 1500.00
    assert stance["market_breadth"]["advance_decline_ratio"] == 1.50
    assert stance["market_breadth"]["sentiment"] == "bullish"
    assert stance["valuation"]["pe_ratio"] == 15.20
    assert stance["physical_gold"]["bar_sell_thb"] == 40600.00
    assert stance["policy_spread_bps"] == 275.0


def test_terminal_observables_graceful_on_failure():
    bad_service = MagicMock()
    bad_service.get_investor_flow.side_effect = RuntimeError("Settrade network down")
    bad_service.get_market_breadth.side_effect = RuntimeError("Breadth parse error")
    bad_service.get_market_valuation.side_effect = RuntimeError("Valuation unavailable")
    bad_service.get_retail_gold.side_effect = RuntimeError("GTA site unreachable")

    # Must return empty list rather than exploding
    observables = build_thai_market_observables(terminal_service=bad_service)
    assert observables == []


def test_bis_policy_rate_standard_codes_and_spread_calculation():
    """Case 1: Both US and TH rates present with standard 'US'/'TH' codes (from bis_adapter)."""
    mock_service = MagicMock()
    mock_service.get_treasury_yield_curve.return_value = TreasuryYieldCurveSnapshot(
        observation_date="2026-09-25", yields=(), spread_10y_2y_bps=None, spread_10y_3m_bps=None
    )
    mock_service.get_financial_stress.return_value = FinancialStressSnapshot(
        as_of_date="2026-09-25", published_at="2026-09-25", fsi_value=0.0, categories=(), trend_90d=()
    )
    # Production bis_adapter emits country='US' and country='TH'
    policy_snapshot = GlobalPolicyRateSnapshot(
        as_of_date="2026-09-20",
        rates=(
            PolicyRateItem("US", 5.25, "Target Rate", "2024-07-31", "USD", "Fed"),
            PolicyRateItem("TH", 2.50, "Repo Rate", "2023-09-27", "THB", "BOT"),
        ),
    )
    mock_service.get_global_policy_rates.return_value = policy_snapshot

    observables = build_rates_observables(terminal_data_service=mock_service)

    us_obs = next(o for o in observables if o.observable_id == "obs_us_policy_rate_bis")
    assert us_obs.value == "5.25"
    assert us_obs.region == "United States"
    assert us_obs.is_valid is True

    th_obs = next(o for o in observables if o.observable_id == "obs_thai_policy_rate_bis")
    assert th_obs.value == "2.50"
    assert th_obs.region == "Thailand"
    assert th_obs.is_valid is True

    diff_obs = next(o for o in observables if o.observable_id == "obs_diff_us_th_policy_rate_bis")
    assert diff_obs.value == "275.0"
    assert diff_obs.unit == "bps"

    stance = build_thai_market_stance(observables)
    assert stance["policy_spread_bps"] == 275.0


def test_bis_policy_rate_missing_th_rate():
    """Case 2: Missing TH rate -> diff observable must NOT be created, policy_spread_bps must be None."""
    mock_service = MagicMock()
    mock_service.get_treasury_yield_curve.return_value = TreasuryYieldCurveSnapshot(
        observation_date="2026-09-25", yields=(), spread_10y_2y_bps=None, spread_10y_3m_bps=None
    )
    mock_service.get_financial_stress.return_value = FinancialStressSnapshot(
        as_of_date="2026-09-25", published_at="2026-09-25", fsi_value=0.0, categories=(), trend_90d=()
    )
    # Only US is present
    policy_snapshot = GlobalPolicyRateSnapshot(
        as_of_date="2026-09-20",
        rates=(
            PolicyRateItem("US", 5.25, "Target Rate", "2024-07-31", "USD", "Fed"),
        ),
    )
    mock_service.get_global_policy_rates.return_value = policy_snapshot

    observables = build_rates_observables(terminal_data_service=mock_service)

    # US rate is created
    assert any(o.observable_id == "obs_us_policy_rate_bis" for o in observables)
    # TH rate and diff are NOT created
    assert not any(o.observable_id == "obs_thai_policy_rate_bis" for o in observables)
    assert not any(o.observable_id == "obs_diff_us_th_policy_rate_bis" for o in observables)

    stance = build_thai_market_stance(observables)
    assert stance["policy_spread_bps"] is None


def test_bis_policy_rate_stale_rate_no_spread():
    """Case 3: TH rate is stale -> diff observable must NOT be created, policy_spread_bps must be None."""
    mock_service = MagicMock()
    mock_service.get_treasury_yield_curve.return_value = TreasuryYieldCurveSnapshot(
        observation_date="2026-09-25", yields=(), spread_10y_2y_bps=None, spread_10y_3m_bps=None
    )
    mock_service.get_financial_stress.return_value = FinancialStressSnapshot(
        as_of_date="2026-09-25", published_at="2026-09-25", fsi_value=0.0, categories=(), trend_90d=()
    )
    stale_th_item = PolicyRateItem("TH", 2.50, "Repo Rate", "2023-09-27", "THB", "BOT", is_stale=True)

    policy_snapshot = GlobalPolicyRateSnapshot(
        as_of_date="2026-09-20",
        rates=(
            PolicyRateItem("US", 5.25, "Target Rate", "2024-07-31", "USD", "Fed"),
            stale_th_item,
        ),
    )
    mock_service.get_global_policy_rates.return_value = policy_snapshot

    observables = build_rates_observables(terminal_data_service=mock_service)

    th_obs = next(o for o in observables if o.observable_id == "obs_thai_policy_rate_bis")
    assert th_obs.is_valid is False
    assert th_obs.status == "stale"

    # diff observable must not be created when one side is stale
    assert not any(o.observable_id == "obs_diff_us_th_policy_rate_bis" for o in observables)

    stance = build_thai_market_stance(observables)
    assert stance["policy_spread_bps"] is None


def test_bis_policy_rate_negative_and_zero_spread():
    """Case 4: Negative spread (US 2.00 vs TH 2.50 -> -50 bps) and Zero spread (2.50 vs 2.50 -> 0 bps)."""
    mock_service = MagicMock()
    mock_service.get_treasury_yield_curve.return_value = TreasuryYieldCurveSnapshot(
        observation_date="2026-09-25", yields=(), spread_10y_2y_bps=None, spread_10y_3m_bps=None
    )
    mock_service.get_financial_stress.return_value = FinancialStressSnapshot(
        as_of_date="2026-09-25", published_at="2026-09-25", fsi_value=0.0, categories=(), trend_90d=()
    )

    # Negative spread: US 2.00, TH 2.50 -> -50.0 bps
    policy_neg = GlobalPolicyRateSnapshot(
        as_of_date="2026-09-20",
        rates=(
            PolicyRateItem("US", 2.00, "Target Rate", "2024-07-31", "USD", "Fed"),
            PolicyRateItem("TH", 2.50, "Repo Rate", "2023-09-27", "THB", "BOT"),
        ),
    )
    mock_service.get_global_policy_rates.return_value = policy_neg
    obs_neg = build_rates_observables(terminal_data_service=mock_service)
    diff_neg = next(o for o in obs_neg if o.observable_id == "obs_diff_us_th_policy_rate_bis")
    assert diff_neg.value == "-50.0"
    stance_neg = build_thai_market_stance(obs_neg)
    assert stance_neg["policy_spread_bps"] == -50.0

    # Zero spread: US 2.50, TH 2.50 -> 0.0 bps
    policy_zero = GlobalPolicyRateSnapshot(
        as_of_date="2026-09-20",
        rates=(
            PolicyRateItem("US", 2.50, "Target Rate", "2024-07-31", "USD", "Fed"),
            PolicyRateItem("TH", 2.50, "Repo Rate", "2023-09-27", "THB", "BOT"),
        ),
    )
    mock_service.get_global_policy_rates.return_value = policy_zero
    obs_zero = build_rates_observables(terminal_data_service=mock_service)
    diff_zero = next(o for o in obs_zero if o.observable_id == "obs_diff_us_th_policy_rate_bis")
    assert diff_zero.value == "0.0"
    stance_zero = build_thai_market_stance(obs_zero)
    assert stance_zero["policy_spread_bps"] == 0.0


def test_ag215_regression_baseline_fixture_execution():
    """Verify that ag215_regression_baseline.json reproduces the behavior without live network calls."""
    fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures" / "macro" / "ag215_regression_baseline.json"
    assert fixture_path.exists()
    with open(fixture_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    scenarios = data["scenarios"]
    assert "ag215_complete" in scenarios
    assert "missing_th_rate" in scenarios
    assert "stale_rate" in scenarios
    assert "negative_spread" in scenarios
    assert "zero_spread" in scenarios


def test_synthesize_thai_narrative_accurate_flow_breadth_and_enum_formatting():
    from schemas.macro_schemas import AssetAllocationView, AssetStance
    from tools.macro.terminal_observables import synthesize_thai_market_stance_narrative

    # Case 1: Both Foreign & Institution sell; Retail & Prop absorb selling; Neutral breadth
    stance_sell = {
        "valuation": {"pe_ratio": 13.63, "dividend_yield": 4.35},
        "market_breadth": {"advance_decline_ratio": 0.83, "sentiment": "neutral"},
        "investor_flow": {
            "foreign_net_mb": -1961.07,
            "institution_net_mb": -750.13,
            "prop_net_mb": 237.91,
            "retail_net_mb": 2473.29,
        },
        "policy_spread_bps": 287.5,
        "yield_curve_spread_10y_2y_bps": 76.6,
    }
    thai_assets = [
        AssetAllocationView(
            asset_class="SET Equities (Thailand)",
            asset_bucket="equities",
            region="Thailand",
            stance=AssetStance.OVERWEIGHT,
            rationale="Valuation น่าสนใจ P/E 13.63x",
            supporting_data=["SET P/E = 13.63x"],
        ),
        AssetAllocationView(
            asset_class="USD vs THB",
            asset_bucket="fx",
            region="Thailand",
            stance=AssetStance.OVERWEIGHT,
            rationale="ส่วนต่างอัตราดอกเบี้ยนโยบายสหรัฐฯ-ไทยที่กว้างถึง +287.5 bps สนับสนุนดอลลาร์แข็งค่า",
            supporting_data=["Fed-BOT Spread = +287.5 bps"],
        ),
    ]
    text = synthesize_thai_market_stance_narrative(stance_sell, thai_assets)
    assert "สะท้อนทัศนะเชิงบวก" not in text
    assert "ทรงตัวในกรอบสมดุล (A/D Ratio 0.83x, neutral)" in text
    assert "สถาบันในประเทศขายสุทธิ -750.13 ล้านบาท เข้ามาช่วยดูดซับแรงขาย" not in text
    assert "นักลงทุนต่างชาติขายสุทธิ -1,961.07 ล้านบาท, สถาบันในประเทศขายสุทธิ -750.13 ล้านบาท" in text
    assert "นักลงทุนรายย่อยซื้อสุทธิ +2,473.29 ล้านบาท และบัญชีบริษัทหลักทรัพย์ซื้อสุทธิ +237.91 ล้านบาท เข้ามาช่วยดูดซับแรงขาย" in text
    assert "AssetStance." not in text
    assert "SET Equities (Thailand): Overweight" in text
    assert "USD vs THB: Overweight" in text

    # Case 2: Foreign sells & Institution actually buys to absorb
    stance_inst_buy = {
        "market_breadth": {"advance_decline_ratio": 0.65, "sentiment": "bearish"},
        "investor_flow": {"foreign_net_mb": -1500.0, "institution_net_mb": 900.0},
    }
    text_inst = synthesize_thai_market_stance_narrative(stance_inst_buy)
    assert "สะท้อนแรงขายกระจายตัวในวงกว้าง" in text_inst
    assert "สถาบันในประเทศซื้อสุทธิ +900.00 ล้านบาท เข้ามาช่วยดูดซับแรงขาย" in text_inst

    # Case 3: Both Foreign & Institution buy -> never claims absorbing selling
    stance_both_buy = {
        "market_breadth": {"advance_decline_ratio": 1.45, "sentiment": "bullish"},
        "investor_flow": {"foreign_net_mb": 1500.0, "institution_net_mb": 500.0},
    }
    text_buy = synthesize_thai_market_stance_narrative(stance_both_buy)
    assert "สะท้อนแรงซื้อกระจายตัวเชิงบวก" in text_buy
    assert "เข้ามาช่วยดูดซับแรงขาย" not in text_buy


def test_build_crypto_liquidity_observables_preserves_etf_date_provider_and_partial_flag():
    from tools.macro.terminal_observables import build_crypto_liquidity_observables
    from tools.market.terminal_v2.domain.models import CryptoMacroLiquiditySnapshot

    mock_service = MagicMock()
    mock_service.get_crypto_macro_liquidity.return_value = CryptoMacroLiquiditySnapshot(
        btc_price_usd=51228.0,
        btc_change_24h_pct=-2.0,
        btc_change_7d_pct=-8.0,
        btc_gold_ratio=13.57,
        stablecoin_total_usd=279_840_000_000.0,
        stablecoin_change_7d_pct=-0.68,
        stablecoin_change_30d_pct=-4.37,
        top_stablecoins=(),
        etf_daily_net_inflow_usd=-7_300_000.0,
        etf_cumulative_total_usd=49_997_000_000.0,
        liquidity_regime="Contracting Liquidity",
        as_of_date="2026-12-05",
        source="DeFiLlama / Farside / Benchmark",
        etf_report_date="2026-12-04",
        etf_source="Farside",
        etf_is_partial=True,
        etf_completeness_notes="Partial session — pending issuers not yet reported: IBIT, FBTC.",
    )

    observables = build_crypto_liquidity_observables(
        terminal_data_service=mock_service,
        as_of_date="2026-12-05",
    )
    etf_obs = next(o for o in observables if o.observable_id == "obs_crypto_etf_daily_net_inflow_m")
    assert etf_obs.observed_at == "2026-12-04"
    assert etf_obs.provider == "Terminal V2 (Farside)"
    assert etf_obs.source_file == "Terminal_V2_Farside"
    assert etf_obs.confidence == "medium"
    assert etf_obs.metadata["is_partial"] is True
    assert "IBIT, FBTC" in etf_obs.metadata["completeness_notes"]
