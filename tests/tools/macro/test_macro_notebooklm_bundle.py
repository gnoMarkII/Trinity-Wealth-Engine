"""Unit tests for Macro NotebookLM Bundle Builder, Formatters, and Corpus Snapshot."""
import json
import tempfile
from pathlib import Path

import pytest

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from tools.macro.notebooklm.global_notes import format_global_and_catalog_notes
from tools.macro.notebooklm.news import format_news_and_references
from tools.macro.notebooklm.report import (
    format_current_macro_report,
    format_historical_reports,
    format_research_guide,
)
from tools.macro.notebooklm.sectors_appendix import format_sector_rotation, format_structured_appendix
from tools.macro.notebooklm.thai_market import format_thailand_market_observables
from tools.macro.notebooklm.us_market import format_us_market_observables
from tools.macro.notebooklm_bundle_builder import MacroExportBundleBuilder


@pytest.fixture
def sample_snapshot() -> MacroCorpusSnapshot:
    return MacroCorpusSnapshot(
        snapshot_at="2026-10-05T12:00:00Z",
        strategy_report_id="macro_strategy_2026-10-05",
        latest_report={
            "report_id": "macro_strategy_2026-10-05",
            "title": "Macro Strategy Report 2026-10-05",
            "content_md": "# Daily Macro Strategy Report\n\nRegime: Risk-On\nInflation: 2.3%",
            "overall_regime": "Risk-On",
            "time_horizon": "3-6 Months",
            "conviction_level": "High",
            "conviction_rationale": "Liquidity expanding across major central banks.",
            "evaluated_at": "2026-10-05T09:30:00Z",
            "asset_allocation": [
                {
                    "asset_class": "US Equities",
                    "region": "US",
                    "stance": "Overweight",
                    "confidence": "high",
                    "rationale": "Earnings growth resilient",
                }
            ],
            "pair_trades": [],
            "risk_scenarios": [],
            "focus_themes": ["Tech Resilience", "Steepening Curve"],
            "warnings": [],
        },
        historical_reports=[
            {
                "report_id": "macro_strategy_2026-10-04",
                "title": "Macro Strategy Report 2026-10-04",
                "evaluated_at": "2026-10-04T09:30:00Z",
                "overall_regime": "Neutral",
                "conviction_rationale": "Gold resilience continuing, dollar softening.",
            }
        ],
        catalog_notes=[
            {
                "id": "note_001",
                "title": "Fed Speech Analysis",
                "timestamp": "2026-10-05T08:00:00Z",
                "speaker": "Jerome Powell",
                "summary": "Fed remains data-dependent with balanced risks.",
                "tags": ["fed", "rates", "us"],
                "content": "Speech on monetary policy normalization.",
            }
        ],
        indicator_series=[
            {"indicator_id": "us_cpi", "as_of": "2026-09-01", "value": 2.4}
        ],
        market_observables={
            "yield_curve": {
                "observation_date": "2026-10-05",
                "yields": [
                    {"maturity": "2Y", "yield_percent": 3.95},
                    {"maturity": "10Y", "yield_percent": 4.12},
                ],
                "spread_10y_2y_bps": 17.0,
            },
            "financial_stress": {
                "latest_value": -0.85,
                "latest_date": "2026-10-04",
                "regime_label": "Normal/Low Stress",
            },
            "flow_set": {
                "market": "SET",
                "as_of": "2026-10-05",
                "investors": [
                    {"investor_type": "Foreign", "net_value": 1500000000},
                ],
            },
        },
        thailand_hard_data={
            "headline_cpi": 0.88,
            "core_cpi": 0.75,
            "gdp_growth_yoy": 2.8,
            "public_debt_to_gdp_pct": 63.85,
            "as_of_period": "2026-Q2",
        },
        sector_rotation={
            "leaders": ["ICT", "HELTH"],
            "laggards": ["ENERG", "COMM"],
            "summary": "Defensives and tech leading SET momentum.",
        },
        news_funnel={
            "pending": [
                {
                    "title": "Fed rate cut expectations firm up",
                    "publisher": "Bloomberg",
                    "cluster_label": "Monetary Policy",
                    "url": "https://example.com/fed",
                }
            ],
            "filtered": [],
        },
        metadata={
            "counts": {
                "historical_reports": 1,
                "catalog_notes": 1,
                "market_observables_cached": 3,
                "market_observables_total": 13,
            },
            "warnings": [],
        },
    )


def test_bundle_formatters(sample_snapshot):
    guide = format_research_guide(sample_snapshot)
    assert "# Macro Research Companion Guide & Evidence Catalog" in guide
    assert "System Role & Scope Invariant" in guide
    assert "Recommended Research Questions" in guide

    curr_rep = format_current_macro_report(sample_snapshot)
    assert "# Current Macro Strategy Report" in curr_rep
    assert "Risk-On" in curr_rep

    rep_hist = format_historical_reports(sample_snapshot)
    assert "Historical Macro Strategy Reports" in rep_hist
    assert "macro_strategy_2026-10-04" in rep_hist

    obs_us = format_us_market_observables(sample_snapshot)
    assert "US Macro Market Observables" in obs_us

    obs_th = format_thailand_market_observables(sample_snapshot)
    assert "Thailand Macro & Market Telemetry" in obs_th
    assert "63.85" in obs_th

    obs_global = format_global_and_catalog_notes(sample_snapshot)
    assert "Global & Regional Macro Telemetry" in obs_global

    sec_rot = format_sector_rotation(sample_snapshot)
    assert "Sector Rotation & Industry Relative Strength" in sec_rot

    news_ref = format_news_and_references(sample_snapshot)
    assert "Macro News Funnel & Content References" in news_ref
    assert "Fed rate cut expectations firm up" in news_ref

    appendix = format_structured_appendix(sample_snapshot)
    assert "Structured Appendix & Lineage Mappings" in appendix
    assert "Lineage Mappings" in appendix


def test_bundle_builder_generates_sources_and_deterministic_hash(sample_snapshot):
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = MacroExportBundleBuilder(export_root=Path(tmpdir))
        bundle_dir, content_hash, inventory = builder.build_bundle("export_test_001", sample_snapshot)

        assert bundle_dir.exists()
        assert (bundle_dir / "sources").exists()
        assert len(inventory["sources"]) == 9
        assert content_hash != ""

        # Verify all source files exist
        for s in inventory["sources"]:
            p = bundle_dir / s["relative_path"]
            assert p.exists()
            assert p.is_file()
            assert p.stat().st_size > 0

        # Verify manifest files
        corpus_path = bundle_dir / "corpus.json"
        assert corpus_path.exists()
        with open(corpus_path, "r", encoding="utf-8") as f:
            corpus_data = json.load(f)
            assert corpus_data["strategy_report_id"] == "macro_strategy_2026-10-05"

        inventory_path = bundle_dir / "inventory.json"
        assert inventory_path.exists()
        with open(inventory_path, "r", encoding="utf-8") as f:
            inv_data = json.load(f)
            assert inv_data["total_sources"] == 9
            assert inv_data["content_hash"] == content_hash

        # Idempotency / deterministic content_hash
        bundle_dir2, content_hash2, _ = builder.build_bundle("export_test_002", sample_snapshot)
        assert content_hash == content_hash2


def test_bundle_hash_changes_on_snapshot_difference(sample_snapshot):
    with tempfile.TemporaryDirectory() as tmpdir:
        builder = MacroExportBundleBuilder(export_root=Path(tmpdir))
        _, content_hash1, _ = builder.build_bundle("exp1", sample_snapshot)

        # Mutate sample_snapshot
        mutated_snapshot = MacroCorpusSnapshot(
            snapshot_at="2026-10-05T12:00:00Z",
            strategy_report_id="macro_strategy_2026-10-05_diff",
            latest_report={
                "report_id": "macro_strategy_2026-10-05_diff",
                "title": "Macro Strategy Report 2026-10-05 Modified",
                "content_md": "# Daily Macro Strategy Report\n\nRegime: Defensive\nInflation: 3.5%",
                "overall_regime": "Defensive",
                "evaluated_at": "2026-10-05T09:30:00Z",
            },
            historical_reports=[],
            catalog_notes=[],
            indicator_series=[],
            market_observables={},
            thailand_hard_data=sample_snapshot.thailand_hard_data,
            sector_rotation=sample_snapshot.sector_rotation,
            news_funnel=sample_snapshot.news_funnel,
            metadata={"counts": {}, "warnings": []},
        )
        _, content_hash2, _ = builder.build_bundle("exp2", mutated_snapshot)
        assert content_hash1 != content_hash2


def test_canonical_report_formatting_and_dict_observables():
    snapshot = MacroCorpusSnapshot(
        snapshot_at="2026-10-05T12:00:00Z",
        strategy_report_id="macro_strategy_canonical_001",
        latest_report={
            "strategy_report_id": "macro_strategy_canonical_001",
            "evaluated_at": "2026-10-05T09:00:00Z",
            "overall_regime": "Reflation",
            "time_horizon": "6-12 Months",
            "conviction_level": "high",
            "quant_narrative_alignment": "aligned",
            "conviction_rationale": "High conviction based on dual easing.",
            "asset_allocation": [
                {
                    "asset_class": "Commodities",
                    "stance": "Overweight",
                    "delta": "+5%",
                    "confidence": "high",
                    "rationale": "Broad commodity cycle bottoming.",
                    "supporting_data": ["BCOM trend positive"],
                },
                {
                    "asset_class": "Cash",
                    "stance": "Underweight",
                    "delta": "-5%",
                    "confidence": "medium",
                    "rationale": "Negative real rate environment.",
                },
            ],
            "focus_themes": ["Commodity Supercycle", "Emerging Market Carry"],
            "regime_probabilities": {"Reflation": "65%", "Goldilocks": "25%", "Stagflation": "10%"},
            "regime_evidence": [
                {
                    "dimension": "Monetary Policy",
                    "signal": "Dovish",
                    "evidence": "Global rate cuts accelerating",
                    "conflict": None,
                    "confidence": "high",
                }
            ],
            "observable_registry": {
                "bcom_index": {
                    "provider": "Bloomberg",
                    "indicator": "Commodity Spot",
                    "value": 105.4,
                    "unit": "Index",
                    "observed_at": "2026-10-05",
                    "status": "ok",
                },
                "fed_target_upper": {
                    "provider": "FRED",
                    "indicator": "Federal Funds Target",
                    "value": 4.5,
                    "unit": "%",
                    "observed_at": "2026-10-04",
                    "status": "ok",
                },
            },
        },
        historical_reports=[],
        catalog_notes=[],
        indicator_series=[],
        market_observables={},
        thailand_hard_data=None,
        sector_rotation=None,
        news_funnel={"pending": [], "filtered": []},
        metadata={"counts": {}, "warnings": []},
    )

    rendered = format_current_macro_report(snapshot)
    assert "Commodities" in rendered
    assert "Overweight" in rendered
    assert "Commodity Supercycle" in rendered
    assert "Emerging Market Carry" in rendered
    assert "Reflation" in rendered
    assert "bcom_index" in rendered
    assert "fed_target_upper" in rendered
    assert "Bloomberg" in rendered


def test_no_truncation_of_history_or_filtered_news():
    history = [
        {
            "strategy_report_id": f"hist_rep_{i}",
            "evaluated_at": f"2026-09-{i:02d}T00:00:00Z",
            "overall_regime": "Reflation",
            "conviction_level": "medium",
            "summary": f"Historical report summary for run {i}",
        }
        for i in range(1, 16)
    ]
    filtered_news = [
        {
            "id": f"news_{i}",
            "title": f"Filtered macro event {i}",
            "filter_reason": "Low institutional impact",
            "published_at": "2026-10-01",
        }
        for i in range(1, 26)
    ]

    snapshot = MacroCorpusSnapshot(
        snapshot_at="2026-10-05T12:00:00Z",
        strategy_report_id="test_no_truncation",
        latest_report=None,
        historical_reports=history,
        catalog_notes=[],
        indicator_series=[],
        market_observables={},
        thailand_hard_data=None,
        sector_rotation=None,
        news_funnel={"pending": [], "filtered": filtered_news},
        metadata={"counts": {}, "warnings": []},
    )

    hist_rendered = format_historical_reports(snapshot)
    for i in range(1, 16):
        assert f"hist_rep_{i}" in hist_rendered

    news_rendered = format_news_and_references(snapshot)
    for i in range(1, 26):
        assert f"news_{i}" in news_rendered


def test_market_observables_provider_cache_keys(tmp_path):
    from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache
    from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter

    cache = ThreadSafeTTLCache(default_ttl_seconds=3600)
    cache.set("ofr:fsi:latest", {"fsi_value": -0.45, "date": "2026-10-04"})
    cache.set("bis:policy_rates:latest", {"US": 4.5, "TH": 2.25})
    cache.set("cftc:cot:disagg:088691", {"commercial_net": -210000, "report_date": "2026-09-30"})
    cache.set("cboe:commodity_vol:OVX", {"symbol": "OVX", "value": 31.2})
    cache.set("treasury:debt:30", {"total_public_debt_mil": 36100000})
    cache.set("settrade:flow:SET", {"foreign_net_mb": 1420.5})
    cache.set("goldtraders:retail:quote", {"bar_sell": 43500})
    cache.set("settrade:stats:SET", {"pe_ratio": 16.2})
    cache.set("crypto:benchmark:btc", {"price_usd": 68500})

    adapter = MacroCorpusAdapter(vault_path=tmp_path, shared_cache=cache)
    obs = adapter._capture_market_observables()

    assert obs["ofr_financial_stress"]["status"] == "cached"
    assert obs["ofr_financial_stress"]["data"]["fsi_value"] == -0.45
    assert obs["global_policy_rates"]["status"] == "cached"
    assert obs["gold_cot"]["status"] == "cached"
    assert obs["commodity_volatility"]["status"] == "cached"
    assert obs["us_national_debt"]["status"] == "cached"
    assert obs["thai_investor_flow"]["status"] == "cached"
    assert obs["thai_retail_gold"]["status"] == "cached"
    assert obs["thai_market_valuation"]["status"] == "cached"
    assert obs["crypto_macro_liquidity"]["status"] == "cached"


def test_macro_canonical_schema_pair_trades_risk_scenarios_and_digest_parity(tmp_path):
    """Verify canonical PairTradeStrategy, RiskMitigationScenario, AssetAllocationView, Thailand flow, and @Digest rendering."""
    snap = MacroCorpusSnapshot(
        snapshot_at="2026-10-05T12:00:00Z",
        strategy_report_id="macro_canonical_parity",
        latest_report={
            "strategy_report_id": "macro_canonical_parity",
            "evaluated_at": "2026-10-05T11:30:00Z",
            "generated_by": "strategic_allocator",
            "regime": {"current_regime": "Goldilocks Expansion", "confidence": 0.78},
            "conviction_level": "medium",
            "conviction_rationale": "Soft-landing growth persists with disinflation.",
            "quant_narrative_alignment": "aligned",
            "asset_allocation": [
                {
                    "asset_class": "US Equities",
                    "stance": "Overweight",
                    "allocation_delta": "+5% vs Benchmark",
                    "region": "US",
                    "asset_bucket": "equities",
                    "time_horizon": "3-6M",
                    "confidence": "medium",
                    "why_not_high": "Valuations remain elevated at 21x forward P/E",
                    "rationale": "Earnings breadth widening.",
                    "supporting_data": ["S&P 500 EPS growth +11% YoY"],
                    "observable_refs": ["fred:DFII10"],
                }
            ],
            "pair_trades": [
                {
                    "long_leg": "US Quality Software (IGV)",
                    "short_leg": "US Small Cap Value (IWN)",
                    "thesis": "Lower rate sensitivity favors recurring cash flows.",
                    "catalyst": "Q3 earnings dispersion",
                    "risk": "Sharp re-acceleration in nominal yields",
                    "sizing_guidance": "medium_risk_budget",
                    "instrument_proxy": "IGV / IWN",
                    "hedge_ratio": "1.0x beta-adjusted",
                    "fx_handling": "USD neutral",
                    "time_horizon": "3M",
                    "entry_trigger": "Ratio breaks 50D SMA",
                    "stop_loss_trigger": "-4% relative drawdown",
                    "target_gain_or_rebalance": "+10% spread widening",
                    "max_drawdown_limit": "-5%",
                    "review_frequency": "weekly",
                    "confidence": "medium",
                    "supporting_data": ["IGV/IWN spread +1.2 SD"],
                    "observable_refs": ["fred:DGS10"],
                }
            ],
            "risk_scenarios": [
                {
                    "tail_risk": "Oil Spike Above $100/bbl",
                    "probability": "20%",
                    "impact": "High Negative",
                    "trigger_to_activate": "WTI spot > $92 for 3 consecutive closes",
                    "hedge_instruments": ["XLE Calls", "TIP ETF"],
                    "hedge_size": "2% NAV",
                    "cost_or_tradeoff": "35bps quarterly option decay",
                    "volume_threshold": ">500k contracts/day",
                    "unwind_or_cover_condition": "WTI reverts below $82",
                    "mitigation_strategy": "Rotate 3% from growth equities into energy & TIPS",
                    "early_warning_indicators": ["OVX > 45", "T5YIE > 2.6%"],
                    "supporting_data": ["EIA crude inventories -4.2M bbl"],
                }
            ],
            "thailand_market_stance": {
                "rationale": "Selective tourism recovery offset by sluggish manufacturing.",
                "investor_flow": {"foreign_net_mb": -1200.5, "institution_net_mb": 850.0, "retail_net_mb": 350.5},
                "market_breadth": {"advance_decline_ratio": 1.12, "sentiment": "balanced"},
                "valuation": {"pe_ratio": 16.2, "pbv_ratio": 1.38, "dividend_yield": 3.4},
                "physical_gold": {"bar_sell_thb": 43500, "unit": "THB per baht-weight"},
                "policy_spread_bps": 225,
                "yield_curve_spread_10y_2y_bps": 42.5,
            },
            "sector_analysis": [
                {
                    "sector_name": "Information Technology",
                    "stance": "Overweight",
                    "summary_th": "AI capex visibility intact",
                    "watch_conditions": ["Cloud YoY growth > 25%"],
                }
            ],
            "data_timestamp_notes": ["FRED series updated 2026-10-04"],
            "source_files": ["Macro_Strategy_Direction_2026-10-05.md"],
            "strategy_report_evidence": [{"claim": "Soft landing", "evidence": "Claims stable at 225k"}],
        },
        daily_digest={
            "as_of": "2026-10-05",
            "digest_type": "morning",
            "market_mood": "cautiously_bullish",
            "market_mood_summary": "Tech leadership offsets oil anxiety.",
            "transmission_chain": "Lower 10Y yields -> higher long-duration tech multiples",
            "top_portfolio_focus": ["NVDA", "MSFT"],
            "items": [
                {
                    "headline": "Fed minutes flag balanced risks",
                    "source": "WSJ",
                    "published_at": "2026-10-05",
                    "affected_tickers": ["NVDA"],
                    "category": "CENTRAL_BANK",
                    "thesis_signal": "supports",
                    "macro_impact_score": 8,
                    "asset_impact_score": 7,
                    "what_happened": "Committee debated 25bp pace.",
                    "why_it_matters": "Reduces tail risk of re-hiking.",
                    "youtube_corroboration": "corroborated",
                }
            ],
            "youtube_highlights": [
                {
                    "title": "Macro Liquidity Weekly",
                    "channel": "MacroVoices",
                    "published_at": "2026-10-04",
                    "alignment_with_news": "corroborates",
                    "alignment_note": "TGA drawdown supporting reserves",
                    "key_takeaways": ["Net liquidity rising into Q4"],
                }
            ],
        },
        market_observables={"us_yield_curve": {"dgs10": 4.2}},
        thailand_hard_data={"bot_policy_rate": 2.25},
        sector_rotation={"latest_snapshot": {"snapshot_id": "sr_1"}},
        news_funnel={"pending": [], "filtered": []},
        metadata={"counts": {}, "warnings": []},
    )

    rep_md = format_current_macro_report(snap)
    assert "+5% vs Benchmark" in rep_md
    assert "Valuations remain elevated at 21x forward P/E" in rep_md
    assert "US Quality Software (IGV)" in rep_md
    assert "US Small Cap Value (IWN)" in rep_md
    assert "-4% relative drawdown" in rep_md
    assert "Oil Spike Above $100/bbl" in rep_md
    assert "XLE Calls, TIP ETF" in rep_md
    assert "OVX > 45" in rep_md
    assert "Institution `850.0 MB`" in rep_md
    assert "P/BV `1.38x`" in rep_md
    assert "Thai Bond Yield Spread (10Y - 2Y):** `42.5 bps`" in rep_md
    assert "Sector Strategy Breakdown" in rep_md
    assert "AI capex visibility intact" in rep_md
    assert "FRED series updated 2026-10-04" in rep_md
    assert "Claims stable at 225k" in rep_md

    news_md = format_news_and_references(snap)
    assert "# Macro News Funnel & Content References" in news_md
    assert "Daily Intelligence Digest (2026-10-05 | morning)" in news_md
    assert "Reduces tail risk of re-hiking." in news_md
    assert "MacroVoices" in news_md

    app_md = format_structured_appendix(snap)
    assert "```json:daily_digest" in app_md
    assert "cautiously_bullish" in app_md

    # Verify full 9-source bundle preserves all canonical structured appendix fences expected by auditor
    bundle_dir, _, inv = MacroExportBundleBuilder(export_root=tmp_path / "canon_bundle").build_bundle("macro_canon_01", snap)
    assert inv["total_sources"] == 9
    appendix_text = (bundle_dir / "sources" / "structured-appendix-001.md").read_text(encoding="utf-8")
    for fence in (
        "```json:latest_report",
        "```json:market_observables",
        "```json:thailand_hard_data",
        "```json:sector_rotation",
        "```json:daily_digest",
    ):
        assert fence in appendix_text


def test_build_macro_notebooklm_export_service_wires_digest_provider(tmp_vault, monkeypatch):
    """Verify composition root build_macro_notebooklm_export_service wires _read_daily_digest_snapshot."""
    import api.dependencies as deps

    sentinel_digest = {"market_mood": "wired_macro_mood", "items": [{"headline": "Wired CPI"}], "youtube_highlights": []}
    monkeypatch.setattr(deps, "_read_daily_digest_snapshot", lambda: sentinel_digest)

    svc = deps.build_macro_notebooklm_export_service()
    snap = svc._corpus_reader.capture_snapshot()
    assert snap.daily_digest == sentinel_digest


def test_macro_corpus_adapter_digest_and_hash_sensitivity(tmp_path):
    """Verify MacroCorpusAdapter captures @Digest fail-open and hash includes catalog_notes & daily_digest."""
    from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter

    adapter = MacroCorpusAdapter(
        vault_path=tmp_path,
        digest_provider=lambda: {"market_mood": "risk_on", "items": [{"headline": "CPI cools"}], "youtube_highlights": []},
    )
    snap = adapter.capture_snapshot()
    assert snap.daily_digest and snap.daily_digest["market_mood"] == "risk_on"
    assert snap.metadata["counts"]["daily_digest_present"] is True
    assert snap.metadata["counts"]["daily_digest_items"] == 1

    def _boom_digest():
        raise RuntimeError("digest unavailable")

    bad_adapter = MacroCorpusAdapter(vault_path=tmp_path, digest_provider=_boom_digest)
    snap_bad = bad_adapter.capture_snapshot()
    assert snap_bad.daily_digest is None
    assert any("daily digest" in w.lower() for w in snap_bad.metadata["warnings"])

    builder = MacroExportBundleBuilder(export_root=tmp_path / "out")
    _, h1, _ = builder.build_bundle("macro_h1", snap)
    snap.catalog_notes = [{"title": "Europe Note", "snippet": "ECB cuts"}]
    _, h2, _ = builder.build_bundle("macro_h2", snap)
    snap.daily_digest = {"market_mood": "risk_off", "items": []}
    _, h3, _ = builder.build_bundle("macro_h3", snap)
    assert h1 != h2
    assert h2 != h3


def test_macro_canonical_dict_sector_analysis_evidence_digest_and_news_funnel():
    """Verify canonical production schemas from report_formatter, digest_service, and news_funnel."""
    snap = MacroCorpusSnapshot(
        snapshot_at="2026-10-06T08:00:00Z",
        strategy_report_id="macro_strategy_canon_2026-10-06",
        latest_report={
            "strategy_report_id": "macro_strategy_canon_2026-10-06",
            "evaluated_at": "2026-10-06T07:00:00Z",
            "overall_regime": "Reflation",
            "conviction_level": "high",
            "sector_analysis": {
                "analysis_status": "available",
                "snapshot_id": "sr_canon_1",
                "as_of_date": "2026-10-05",
                "summary_th": "กลุ่มพลังงานและเทคโนโลยีนำตลาด",
                "resolved_metrics": [
                    {
                        "ticker": "XLK",
                        "metric_ref": "rel_strength_1m",
                        "numeric_value": 4.2,
                        "unit": "%",
                        "horizon": "1M",
                        "metric_as_of": "2026-10-05",
                    }
                ],
                "fact_claims": [
                    {
                        "ticker": "XLK",
                        "claim_kind": "positive_excess",
                        "metric_ref": "rel_strength_1m",
                        "interpretation_th": "XLK Outperform SPY ต่อเนื่อง",
                    }
                ],
                "watch_conditions": [
                    {
                        "ticker": "XLE",
                        "metric_ref": "ovx",
                        "operator": ">",
                        "future_threshold": 45,
                        "unit": "idx",
                        "reason": "Energy volatility breakout",
                    }
                ],
                "validation_warnings": ["Check cyclical sample coverage"],
            },
            "strategy_report_evidence": {
                "note_id": "note_macro_01",
                "revision_id": "rev_2",
                "relative_path": "30_Knowledge_Base/Macroeconomics/Strategies/2026/10/Macro_Strategy_Direction_2026-10-06.md",
                "content_hash": "abc123def456",
            },
        },
        daily_digest={
            "date": "2026-10-06",
            "period": "morning",
            "generated_at": "2026-10-06T07:30:00+07:00",
            "market_mood": "mixed",
            "market_mood_summary": "ระมัดระวังก่อนตัวเลขเงินเฟ้อ",
            "transmission_chain": "CPI -> 10Y Yield -> Tech Valuation",
            "top_portfolio_focus": "Trim long duration and monitor FOMC",
            "items": [
                {
                    "thai_headline": "เฟดส่งสัญญาณคงดอกเบี้ย",
                    "what_happened": "คณะกรรมการส่วนใหญ่เห็นพ้องคงดอกเบี้ย",
                    "why_it_matters": "ช่วยพยุงหุ้นเติบโตระยะยาว",
                    "freshness_label": "🔥 สดใหม่",
                    "impact_type": "macro_general",
                    "thesis_signal": "thesis_reinforcer",
                    "macro_impact_score": 8,
                    "asset_impact_score": 6,
                    "affected_tickers": ["NVDA"],
                    "affected_sectors": ["XLK"],
                    "time_horizon": "short_term",
                    "source": "Reuters",
                    "published_at": "2026-10-06",
                    "link": "https://example.com/fed-hold",
                }
            ],
            "youtube_highlights": [
                {
                    "thai_title": "เจาะลึกสภาพคล่องดอลลาร์",
                    "channel": "MacroLab",
                    "published_at": "2026-10-05",
                    "mentioned_tickers": ["TLT", "QQQ"],
                    "alignment_with_news": "confirmed",
                    "alignment_note": "สอดคล้องกับข้อมูล TGA",
                    "key_takeaways": ["TGA drawdown slows into Q4"],
                }
            ],
        },
        news_funnel={
            "pending": [
                {
                    "event_id": "ev_p1",
                    "canonical_title": "PCE เงินเฟ้อชะลอตัว",
                    "publisher": "FT",
                    "macro_impact_score": 9,
                    "asset_impact_score": 7,
                    "comprehensive_summary": "Core PCE came in at 2.6% YoY",
                    "published_at": "2026-10-06",
                }
            ],
            "filtered": [
                {
                    "event_id": "ev_f1",
                    "canonical_title": "ข่าวลือหุ้นขนาดเล็ก",
                    "macro_impact_score": 2,
                    "asset_impact_score": 2,
                    "triage_reasoning": "ตรง blacklist: rumor",
                    "ingested_at": "2026-10-06",
                }
            ],
        },
        metadata={"counts": {}, "warnings": []},
    )

    rep_md = format_current_macro_report(snap)
    assert "## 11. Sector Strategy Breakdown" in rep_md
    assert "กลุ่มพลังงานและเทคโนโลยีนำตลาด" in rep_md
    assert "sr_canon_1" in rep_md
    assert "rel_strength_1m" in rep_md
    assert "XLK Outperform SPY ต่อเนื่อง" in rep_md
    assert "XLE ovx > 45 idx" in rep_md
    assert "Check cyclical sample coverage" in rep_md
    assert "note_macro_01" in rep_md
    assert "abc123def456" in rep_md

    news_md = format_news_and_references(snap)
    assert "Daily Intelligence Digest (2026-10-06 | morning)" in news_md
    assert "Generated At:** `2026-10-06T07:30:00`" in news_md
    assert "Top Portfolio Focus:** Trim long duration and monitor FOMC" in news_md
    assert "T, r, i, m" not in news_md
    assert "เฟดส่งสัญญาณคงดอกเบี้ย [🔥 สดใหม่]" in news_md
    assert "https://example.com/fed-hold" in news_md
    assert "เจาะลึกสภาพคล่องดอลลาร์ (MacroLab)" in news_md
    assert "Mentioned Tickers:** `TLT, QQQ`" in news_md
    assert "`ev_p1` | PCE เงินเฟ้อชะลอตัว | FT | Macro 9/10, Asset 7/10" in news_md
    assert "`ev_f1` | ข่าวลือหุ้นขนาดเล็ก | ตรง blacklist: rumor (Macro 2/10, Asset 2/10)" in news_md




def test_macro_formatter_covers_regional_dashboard_thailand_dict_and_terminal_v2_schemas():
    """Verify Macro Part 01/03/04/05/06/08 render live production schemas accurately."""
    snap = MacroCorpusSnapshot(
        snapshot_at="2026-11-15T12:00:00Z",
        strategy_report_id="Macro_2026-11-15",
        latest_report={
            "generated_at": "2026-11-15T06:00:00Z",
            "macro_regime": "Goldilocks Expansion",
            "regime_confidence": "HIGH",
            "regional_assessments": {
                "US": {"economic_state": "Soft Landing", "growth_score": 0.65, "confidence": 0.85, "coverage": 0.95},
                "TH": {"economic_state": "Tourism Recovery", "growth_score": 0.25, "confidence": 0.72, "coverage": 0.90},
            },
            "dashboard_indicators": [
                {"indicator_id": "us_10y", "label": "US 10Y Yield", "region": "US", "value": 4.28, "unit": "%", "status": "ELEVATED"},
                {"indicator_id": "vix", "label": "VIX", "region": "US", "value": 15.4, "unit": "pts", "status": "CALM"},
            ],
        },
        market_observables={
            "us_yield_curve": {
                "status": "cached",
                "as_of_date": "2026-11-14",
                "data": {
                    "observation_date": "2026-11-14",
                    "spread_10y_2y": 0.25,
                    "spread_10y_3m": -0.15,
                    "tenors": [
                        {"tenor": "2Y", "yield_pct": 4.03},
                        {"tenor": "10Y", "yield_pct": 4.28},
                    ],
                },
            },
            "ofr_financial_stress": {
                "status": "cached",
                "data": {"observation_date": "2026-11-14", "fsi_value": -0.45, "stress_level": "NORMAL"},
            },
            "gold_cot": {
                "status": "cached",
                "data": {
                    "report_date": "2026-11-11",
                    "published_at": "2026-11-14",
                    "commodity": "GOLD",
                    "open_interest": 510000,
                    "net_managed_money": 215000,
                    "managed_money": {"long_contracts": 250000, "short_contracts": 35000, "net_contracts": 215000},
                },
            },
            "nyfed_rates": {
                "status": "cached",
                "data": {
                    "as_of": "2026-11-14",
                    "rates": [{"code": "SOFR", "label": "SOFR", "effective_date": "2026-11-14", "rate_percent": 4.58, "volume_in_billions": 2100.0}],
                },
            },
            "finra_shortvol": {
                "status": "cached",
                "data": {"symbol": "SPY", "report_date": "2026-11-14", "short_pct": 48.5, "short_volume": 1200000, "finra_reported_total_volume": 2474226},
            },
            "thaibma_gov_curve": {
                "status": "cached",
                "data": {"observation_date": "2026-11-14", "yield_2y_pct": 2.15, "yield_10y_pct": 2.45},
            },
            "mof_th_public_debt": {
                "status": "cached",
                "data": {"reporting_month": "2026-09", "debt_to_gdp_pct": 63.8},
            },
            "sec_th_bond_issuance": {
                "status": "cached",
                "data": {"reporting_period": "2026-Q3", "total_offering_thb": 250000000000, "long_term_thb": 210000000000, "short_term_thb": 40000000000},
            },
            "global_policy_rates": {
                "status": "cached",
                "data": {
                    "as_of_date": "2026-11-14",
                    "rates": [{"central_bank": "Fed", "policy_rate_pct": 4.75}],
                    "spreads_vs_bot_repo": {"Fed": 2.5},
                },
            },
            "crypto_macro_liquidity": {
                "status": "cached",
                "data": {"btc": {"etf_daily_net_inflow_usd": 310000000, "etf_total_net_assets_usd": 65000000000}},
            },
            "btc_spot_etf_flows": {
                "status": "cached",
                "data": {"daily_net_inflow_usd": 310000000, "total_net_assets_usd": 65000000000, "as_of_date": "2026-11-14"},
            },
        },
        thailand_hard_data={
            "last_refreshed_at": "2026-11-14T10:00:00Z",
            "records": {
                "policy_rate_pct": {"label": "BOT Policy Rate", "value": 2.25, "unit": "%", "as_of": "2026-10"},
            },
        },
        sector_rotation={
            "as_of_date": "2026-11-14",
            "benchmark": "SPY",
            "rows": [
                {
                    "ticker": "XLK",
                    "sector_name": "Technology",
                    "quadrant": "Leading",
                    "rs_ratio": 103.5,
                    "rs_momentum": 101.8,
                    "return_4w_pct": 4.2,
                    "history": [{"date": f"2026-01-{i:02d}", "rs_ratio": 100.0} for i in range(1, 32)],
                    "relative_price_history": [1.0 + i * 0.01 for i in range(40)],
                }
            ],
        },
        metadata={"counts": {}, "warnings": []},
    )

    p1 = format_current_macro_report(snap)
    assert "## 13. Regional Macroeconomic Assessments" in p1
    assert "## 14. Current Quantitative Dashboard Indicators" in p1
    assert "Soft Landing" in p1
    assert "4.28" in p1

    p3 = format_us_market_observables(snap)
    assert "## 1. US Treasury Yield Curve" in p3
    assert "## 2. OFR Financial Stress Index (FSI)" in p3
    assert "215,000" in p3
    assert "NY Fed Reference Rates" in p3
    assert "FINRA Consolidated Short Volume" in p3

    p4 = format_thailand_market_observables(snap)
    assert "policy_rate_pct" in p4
    assert "2.25" in p4
    assert "ThaiBMA Government Yield Curve" in p4
    assert "MOF Thailand Public Debt" in p4
    assert "Corporate Bond Issuance" in p4

    p5 = format_global_and_catalog_notes(snap)
    assert "BIS Central Bank Policy Rates" in p5
    assert "Spot ETF" in p5

    p6 = format_sector_rotation(snap)
    assert "XLK" in p6
    assert "Leading" in p6

    p8 = format_structured_appendix(snap)
    parsed = json.loads(p8.split("```json:sector_rotation\n")[1].split("\n```")[0])
    row0 = parsed["rows"][0]
    assert len(row0["history"]) == 31
    assert len(row0["relative_price_history"]) == 40


def test_macro_corpus_adapter_peeks_expired_cache_and_maps_new_keys(tmp_path: Path):
    """Verify MacroCorpusAdapter reads expired TTL cache entries via peek for all added keys."""
    from dataclasses import dataclass
    from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter
    from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache

    @dataclass
    class _DummyQuote:
        symbol: str
        as_of: str

    cache = ThreadSafeTTLCache(default_ttl_seconds=60.0)
    cache.set("cftc:cot:disagg:084691", _DummyQuote(symbol="SILVER", as_of="2026-11-14"), ttl_seconds=-1.0)
    cache.set("nyfed:rates:latest", {"as_of": "2026-11-14", "sofr": 4.58}, ttl_seconds=-1.0)
    cache.set("finra:shortvol:latest", {"short_pct": 47.0}, ttl_seconds=-1.0)
    cache.set("thaibma:gov_curve:latest", {"yield_10y_pct": 2.4}, ttl_seconds=-1.0)
    cache.set("macro:crypto_liquidity", {"fed_net_liquidity_usd": 6_100_000_000_000}, ttl_seconds=-1.0)
    cache.set("farside:etf:btc", {"daily_net_inflow_usd": 250000000}, ttl_seconds=-1.0)
    cache.set("farside:etf:eth", {"daily_net_inflow_usd": 50000000}, ttl_seconds=-1.0)

    adapter = MacroCorpusAdapter(vault_path=tmp_path, shared_cache=cache)
    snap = adapter.capture_snapshot()

    assert snap.market_observables["silver_cot"]["status"].startswith("cached")
    assert snap.market_observables["silver_cot"]["data"]["symbol"] == "SILVER"
    assert snap.market_observables["nyfed_rates"]["data"]["sofr"] == 4.58
    assert snap.market_observables["finra_shortvol"]["data"]["short_pct"] == 47.0
    assert snap.market_observables["thaibma_gov_curve"]["data"]["yield_10y_pct"] == 2.4
    assert snap.market_observables["btc_spot_etf_flows"]["data"]["daily_net_inflow_usd"] == 250000000
    assert snap.market_observables["eth_spot_etf_flows"]["data"]["daily_net_inflow_usd"] == 50000000
    assert "farside:etf:btc" in snap.market_observables["crypto_macro_liquidity"]["data"]


def test_macro_complete_pipeline_weekly_digest_synthesized_funnel_and_all_observables(
    tmp_path: Path, monkeypatch
):
    """Verify weekly_digest, synthesized funnel, multi-year series, Treasury lists, SEC TH, Polymarket/FRED/Hyperliquid, and un-truncated formatters."""
    from tools.macro import news_funnel_store
    from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter
    from tools.macro.notebooklm_bundle_builder import MacroExportBundleBuilder
    from tools.macro.notebooklm.sectors_appendix import format_structured_appendix
    from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache

    # 1. Funnel store with pending (>160 char summary) AND synthesized events
    store_file = tmp_path / "news_funnel_store.json"
    monkeypatch.setattr(news_funnel_store, "resolve_store_path", lambda store_path=None: str(store_file))
    long_pending_summary = "P" * 210 + "END_PENDING_MARKER"
    news_funnel_store.save_triage_events(
        [
            {
                "event_id": "ev_pending_1",
                "canonical_title": "Pending Tariff Shock",
                "source": "Reuters",
                "macro_impact_score": 8,
                "comprehensive_summary": long_pending_summary,
                "links": ["https://example.com/p1"],
            },
            {
                "event_id": "ev_syn_1",
                "canonical_title": "Fed Balance Sheet Taper Slowdown",
                "source": "Bloomberg",
                "macro_impact_score": 9,
                "affected_tickers": ["TLT", "GLD"],
                "links": ["https://example.com/s1"],
            },
        ],
        store_path=str(store_file),
    )
    news_funnel_store.commit_event_synthesis_results(
        synthesized_event_ids=["ev_syn_1"],
        failed_event_ids=[],
        synthesis_payloads={
            "ev_syn_1": {
                "comprehensive_summary": "QT pace reduced; supports duration and gold.",
                "transmission_chain": "Lower net Treasury supply -> lower term premium",
            }
        },
        store_path=str(store_file),
    )
    assert len(news_funnel_store.get_synthesized_events(store_path=str(store_file))) == 1

    # 2. Vault report + multi-year (>1y) IndicatorSeries JSON on disk
    vault = tmp_path / "vault"
    strat_dir = vault / "30_Knowledge_Base" / "Macroeconomics" / "Strategies"
    series_dir = vault / "30_Knowledge_Base" / "Macroeconomics" / "Indicator_Series"
    strat_dir.mkdir(parents=True, exist_ok=True)
    series_dir.mkdir(parents=True, exist_ok=True)

    multi_year_points = [
        {"date": "2020-03-15", "value": 0.65},
        {"date": "2023-06-15", "value": 3.75},
        {"date": "2026-10-01", "value": 4.15},
    ]
    (series_dir / "us_10y_yield.json").write_text(
        json.dumps(
            {
                "indicator_id": "ind_us10y",
                "label": "US 10Y Yield",
                "unit": "%",
                "points": multi_year_points,
            }
        ),
        encoding="utf-8",
    )

    hist_long_alloc = "ALLOC_FULL_" + ("A" * 130) + "_END_ALLOC"
    hist_long_rat = "RAT_FULL_" + ("R" * 120) + "_END_RAT"
    latest_rep = {
        "report_id": "rep_cur",
        "snapshot_id": "Macro_Strategy_Direction_rep_cur",
        "evaluated_at": "2026-10-10",
        "regime": {"current_regime": "Goldilocks", "confidence": 0.85},
        "asset_allocation": [
            {
                "asset_class": "Equities",
                "stance": "OVERWEIGHT",
                "allocation_delta": "+5%",
                "rationale": "CURRENT_RAT_" + ("C" * 140) + "_END_CUR_RAT",
            }
        ],
        "dashboard_indicators": [
            {
                "indicator_id": "ind_us10y",
                "series_key": "us_10y_yield",
                "label": "US 10Y Yield",
                "unit": "%",
                "value": 4.15,
            }
        ],
    }
    hist_rep = {
        "strategy_report_id": "rep_prev_1",
        "evaluated_at": "2026-09-01",
        "overall_regime": "Reflation",
        "conviction_level": "high",
        "key_assumptions": ["Fed cuts twice in 2026"],
        "focus_themes": [{"title": "Hard Assets", "horizon": "12M", "thesis": "Real assets hedge deficits."}],
        "asset_allocation": [
            {
                "asset_class": hist_long_alloc,
                "stance": "OVERWEIGHT",
                "allocation_delta": "+4%",
                "rationale": hist_long_rat,
            }
        ],
        "pair_trades": [{"long_leg": "GLD", "short_leg": "TLT", "thesis": "Fiscal dominance", "confidence": "high"}],
        "risk_scenarios": [{"tail_risk": "Oil Spike", "probability": "20%", "impact": "High", "hedge_instruments": ["XLE"]}],
    }
    (strat_dir / "Macro_Strategy_Direction_rep_cur.json").write_text(json.dumps(latest_rep), encoding="utf-8")
    (strat_dir / "Macro_Strategy_Direction_rep_prev_1.json").write_text(json.dumps(hist_rep), encoding="utf-8")

    # 3. Shared cache with Treasury lists, SEC TH subfields, 12 ETF issuers, Polymarket, FRED CSV, Hyperliquid
    cache = ThreadSafeTTLCache(default_ttl_seconds=3600)
    cache.set(
        "treasury:auctions:10",
        [
            {
                "auction_date": "2026-10-08",
                "issue_date": "2026-10-15",
                "security_type": "Note",
                "security_term": "10-Year",
                "high_yield": 4.215,
                "bid_to_cover_ratio": 2.52,
                "offering_amount_usd": 39_000_000_000,
                "total_accepted_usd": 39_000_000_000,
            }
        ],
    )
    cache.set(
        "treasury:debt:30",
        [
            {
                "record_date": "2026-10-09",
                "total_public_debt_usd": 36_250_000_000_000.0,
                "debt_held_by_public_usd": 29_100_000_000_000.0,
                "intragovernmental_holdings_usd": 7_150_000_000_000.0,
            }
        ],
    )
    cache.set(
        "sec_th:mf_port:latest",
        {
            "reporting_period": "2026-08",
            "total_nav_thb": 5_200_000_000_000.0,
            "allocations": [
                {"asset_class": "Foreign Equity", "domestic_or_foreign": "Foreign", "value_thb": 1_800_000_000_000.0, "share_of_nav_pct": 34.6}
            ],
        },
    )
    cache.set(
        "sec_th:bond_stats:latest",
        {
            "reporting_period": "2026-08",
            "outstanding_thb": 17_000_000_000_000.0,
            "trading_value_thb": 980_000_000_000.0,
            "foreign_holding_thb": 920_000_000_000.0,
            "foreign_holding_pct": 5.4,
        },
    )
    cache.set(
        "sec_th:bond_issuance:latest",
        {
            "reporting_period": "2026-08",
            "total_offering_thb": 85_000_000_000.0,
            "long_term_thb": 60_000_000_000.0,
            "short_term_thb": 25_000_000_000.0,
            "top_sectors": [["Energy & Utilities", 32_000_000_000.0]],
        },
    )
    cache.set(
        "sec_th:industry_market_cap:SET:latest",
        {
            "market": "SET",
            "as_of": "2026-09-30",
            "reporting_period": "2026-Q3",
            "total_market_cap_thb": 17_400_000_000_000.0,
            "groups": [{"group_code": "TECH", "group_name_en": "Technology", "market_cap_thb": 2_900_000_000_000.0, "share_of_market_pct": 16.7}],
            "sectors": [{"sector_code": "ICT", "sector_name_en": "ICT Sector", "group_code": "TECH", "market_cap_thb": 2_300_000_000_000.0, "share_of_market_pct": 13.2}],
        },
    )
    cache.set(
        "farside:etf:btc",
        {
            "asset": "BTC",
            "report_date": "2026-10-09",
            "daily_total_usd": 300_000_000.0,
            "cumulative_total_usd": 20_000_000_000.0,
            "issuers": [
                {"ticker": f"ETF{i}", "institute": f"Inst{i}", "daily_net_inflow_usd": 1_000_000.0 * i}
                for i in range(1, 13)
            ],
        },
    )
    cache.set(
        "polymarket:markets:fed_cuts",
        [
            {
                "market_id": "pm_1",
                "question": "Will the Fed cut in Dec?",
                "outcomes": [{"label": "Yes", "price": 0.72}, {"label": "No", "price": 0.28}],
                "volume_24h_usd": 1_500_000.0,
                "end_date": "2026-12-18",
                "source_url": "https://polymarket.com/event/fed",
            }
        ],
    )
    cache.set(
        "fred:csv:CPIAUCSL",
        {
            "series_id": "CPIAUCSL",
            "label": "US CPI All Urban",
            "source": "FRED",
            "frequency": "Monthly",
            "unit": "Index",
            "points": [{"date": "2026-08-01", "value": 314.1}, {"date": "2026-09-01", "value": 314.8}],
        },
    )
    cache.set("hyperliquid:all_mids", {"BTC": 92500.0, "ETH": 3150.0})

    # 4. Hard data with >80 char notes & sector rotation with 25 transitions (>20) and 30 history points
    hard_path = vault / "30_Knowledge_Base" / "Macroeconomics" / "TH_Hard_Data.json"
    hard_path.write_text(
        json.dumps(
            {
                "last_refreshed_at": "2026-10-09",
                "records": [
                    {
                        "indicator": "BOT Policy Rate",
                        "authority": "BOT",
                        "period": "2026-09",
                        "value": 2.25,
                        "unit": "%",
                        "notes": "TH_NOTE_" + ("N" * 110) + "_END_TH_NOTE",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    from schemas.sector_rotation_schemas import (
        QuadrantTransitionEvent,
        RelativePricePoint,
        RotationPoint,
        SectorRotationSnapshot,
        SectorRow,
    )
    from tools.macro.adapters.sector_snapshot_adapter import SectorSnapshotStore

    sec_dir = vault / "sector_rot"
    sec_dir.mkdir(parents=True, exist_ok=True)
    sec_snap_model = SectorRotationSnapshot(
        input_digest="digest_test_1",
        snapshot_id="sr_test_2026_10_09",
        as_of_date="2026-10-09",
        coverage={"available": 1, "expected": 1},
        expected_sectors=1,
        available_sectors=1,
        benchmark_status="available",
        benchmark_returns_pct={"1w": 1.2, "1m": 2.4},
        rows=[
            SectorRow(
                ticker="XLK",
                name="Technology",
                status="available",
                quadrant="Leading",
                relative_strength=104.5,
                relative_trend=102.1,
                relative_momentum=101.4,
                momentum_direction="rising",
                returns_pct={"1w": 2.5, "1m": 4.8, "3m": 8.0, "ytd": 15.0},
                history={
                    "daily": [
                        RotationPoint(
                            as_of=f"2026-01-{i+1:02d}",
                            relative_trend=100.0 + i * 0.1,
                            relative_momentum=100.5 + i * 0.1,
                            quadrant="Leading",
                        )
                        for i in range(30)
                    ]
                },
                relative_price_history={
                    "daily": [
                        RelativePricePoint(as_of=f"2026-01-{i+1:02d}", sector_spy_rebased_100=100.0 + i)
                        for i in range(30)
                    ]
                },
                quadrant_transitions=[
                    QuadrantTransitionEvent(
                        event_id=f"tr_{i+1}",
                        timeframe="daily",
                        previous_valid_at=f"2026-02-{i+1:02d}",
                        changed_at=f"2026-02-{i+1:02d}",
                        confirmed_at=f"2026-02-{i+1:02d}",
                        from_quadrant="Improving",
                        to_quadrant="Leading",
                    )
                    for i in range(25)
                ],
            )
        ],
    )
    SectorSnapshotStore(sec_dir).save(sec_snap_model, {"source": "test_pipeline"})

    weekly_payload = {
        "digest_id": "weekly-2026-10-10",
        "from_date": "2026-10-03",
        "to_date": "2026-10-10",
        "generated_at": "2026-10-10T08:00:00Z",
        "executive_themes": ["Soft-landing resilience"],
        "portfolio_health_summary": "Balanced barbell positioning",
        "items": [{"thai_headline": "Weekly Fed Takeaways", "source": "FT", "what_happened": "Real yields stabilized."}],
        "youtube_highlights": [],
    }

    adapter = MacroCorpusAdapter(
        vault_path=vault,
        hard_data_path=hard_path,
        sector_dir=sec_dir,
        shared_cache=cache,
        weekly_digest_provider=lambda: weekly_payload,
    )
    snap = adapter.capture_snapshot()
    assert snap.weekly_digest == weekly_payload
    assert len(snap.news_funnel.get("synthesized", [])) == 1
    # Multi-year series retained (2020 point NOT sliced out by 1y cap)
    us10_pts = next(s["points"] for s in snap.indicator_series if s["series_key"] == "us_10y_yield")
    assert any(p["date"] == "2020-03-15" for p in us10_pts)
    assert "treasury_recent_auctions" in snap.market_observables
    assert "polymarket_markets" in snap.market_observables
    assert "fred_macro_series" in snap.market_observables
    assert "hyperliquid_perps" in snap.market_observables

    builder = MacroExportBundleBuilder(export_root=tmp_path / "bundles")
    b_dir, hash_1, inv = builder.build_bundle("macro_full_test", snap)
    assert inv["has_weekly_digest"] is True

    snap_changed_weekly = adapter.capture_snapshot()
    snap_changed_weekly.weekly_digest = {**weekly_payload, "portfolio_health_summary": "Defensive shift"}
    _, hash_2, _ = builder.build_bundle("macro_full_test_2", snap_changed_weekly)
    assert hash_1 != hash_2

    sources = b_dir / "sources"
    p0 = (sources / "00-research-guide.md").read_text(encoding="utf-8")
    p1 = (sources / "01-current-macro-report.md").read_text(encoding="utf-8")
    p2 = (sources / "reports-history-001.md").read_text(encoding="utf-8")
    p3 = (sources / "observables-us-001.md").read_text(encoding="utf-8")
    p4 = (sources / "observables-th-001.md").read_text(encoding="utf-8")
    p5 = (sources / "observables-global-001.md").read_text(encoding="utf-8")
    p6 = (sources / "sector-rotation-001.md").read_text(encoding="utf-8")
    p7 = (sources / "news-and-references-001.md").read_text(encoding="utf-8")
    p8 = format_structured_appendix(snap)

    assert "Weekly Digest" in p0
    assert "END_CUR_RAT" in p1
    assert "END_ALLOC" in p2 and "END_RAT" in p2 and "Fiscal dominance" in p2 and "Oil Spike" in p2 and "Fed cuts twice in 2026" in p2
    assert "US Treasury Completed Auction History" in p3 and "36,250,000,000,000" in p3 and "CPIAUCSL" in p3
    assert "Foreign Equity" in p4 and "980,000,000,000" in p4 and "Energy & Utilities" in p4 and "ICT Sector" in p4 and "END_TH_NOTE" in p4
    assert "ETF12" in p5 and "Will the Fed cut in Dec?" in p5 and "92500.0" in p5
    assert "2026-02-01" in p6 and "2026-02-25" in p6
    assert "END_PENDING_MARKER" in p7 and "Fed Balance Sheet Taper Slowdown" in p7 and "Weekly Fed Takeaways" in p7 and "Real yields stabilized." in p7
    assert "```json:weekly_digest" in p8 and "```json:historical_reports" in p8 and "```json:news_funnel" in p8
    # Full Part 08 preserves all untruncated sector_rotation daily history points
    sec_fence = p8.split("```json:sector_rotation\n")[1].split("\n```")[0]
    sec_parsed = json.loads(sec_fence)
    assert len(sec_parsed["latest_snapshot"]["rows"][0]["history"]["daily"]) == 30
    assert len(sec_parsed["latest_snapshot"]["rows"][0]["relative_price_history"]["daily"]) == 30


def test_build_macro_notebooklm_export_service_wires_weekly_digest_provider(tmp_vault, monkeypatch):
    """Verify composition root wires _read_weekly_digest_snapshot onto MacroCorpusAdapter."""
    import api.dependencies as deps

    sentinel_weekly = {"digest_id": "weekly-test", "portfolio_health_summary": "Healthy", "items": [], "youtube_highlights": []}
    monkeypatch.setattr(deps, "_read_weekly_digest_snapshot", lambda: sentinel_weekly)

    svc = deps.build_macro_notebooklm_export_service()
    snap = svc._corpus_reader.capture_snapshot()
    assert snap.weekly_digest == sentinel_weekly


def test_macro_regression_etf_case_treasury_cot_baselines_returns_and_appendix(tmp_path: Path, monkeypatch):
    """Verify Macro regression fixes: uppercase ETF keys, dynamic treasury prefix, TraderClass COT, returns_pct mapping, baselines, raw_candidates, and Part 05/08 completeness."""
    from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter

    # Build isolated vault using canonical Macroeconomics subdirectories
    vault = tmp_path / "vault"
    baselines_dir = vault / "30_Knowledge_Base" / "Macroeconomics" / "Baselines"
    baselines_dir.mkdir(parents=True)
    baseline_note = baselines_dir / "Macro_Baseline_2026-10-05.md"
    baseline_note.write_text(
        "---\nnote_id: macro-base-01\ntitle: Q4 Baseline\n---\nBaseline macro regime notes.\n",
        encoding="utf-8",
    )
    strat_dir = vault / "30_Knowledge_Base" / "Macroeconomics" / "Strategies"
    strat_dir.mkdir(parents=True)
    (strat_dir / "Macro_Strategy_Direction_2026-10-05.json").write_text(
        json.dumps({
            "strategy_report_id": "macro_strategy_2026-10-05",
            "evaluated_at": "2026-10-05",
            "overall_regime": "Risk-On",
            "narrative_summary": "Constructive liquidity backdrop.",
        }),
        encoding="utf-8",
    )
    (strat_dir / "Strategy_Report_2026-10-05.md").write_text("# Strategy MD\nFull narrative report.", encoding="utf-8")

    snaps_dir = vault / "30_Knowledge_Base" / "Macroeconomics" / "Daily_Snapshots"
    snaps_dir.mkdir(parents=True)
    (snaps_dir / "Macro_Observables_Snapshot_2026-10-05.json").write_text(
        json.dumps([
            {
                "observable_id": "vix",
                "provider": "fred",
                "indicator": "VIX",
                "value": 15.2,
                "unit": "pt",
                "observed_at": "2026-10-05",
            }
        ]),
        encoding="utf-8",
    )
    (vault / "30_Knowledge_Base" / "Macroeconomics" / "NarrativeContext_2026-10-05.json").write_text(
        json.dumps({"market_regime": "Expansion", "summary": "Growth holding up."}),
        encoding="utf-8",
    )

    # Isolated funnel store with raw_candidates matching NewsFunnelStoreAdapter interface
    class FakeFunnelStore:
        def pending(self):
            return []

        def filtered(self):
            return [{"title": "Fed Holds Rates", "source": "Reuters", "score": 9}]

        def synthesized(self):
            return []

        def raw_candidates(self):
            return [
                {"title": "Fed Holds Rates", "source": "Reuters"},
                {"title": "BoJ Minutes Detail", "source": "Nikkei"},
            ]

    monkeypatch.setattr(
        "tools.macro.adapters.macro_corpus_adapter.NewsFunnelStoreAdapter",
        lambda: FakeFunnelStore(),
    )

    # Fake cache with uppercase ETF key, dynamic treasury prefix, copper/platinum COT, MAI, and stale shortvol
    class FakeCache:
        def __init__(self, entries, stale_keys=()):
            self._entries = entries
            self._stale = set(stale_keys)

        def peek(self, key):
            if key not in self._entries:
                return None
            return {
                "data": self._entries[key],
                "cached_at": "2026-10-05T00:00:00Z",
                "is_expired": key in self._stale,
            }

        def snapshot_entries(self):
            return {k: self.peek(k) for k in self._entries}

    fake_cache = FakeCache(
        {
            "farside:etf:BTC": {"flow_usd_m": 420.5},
            "sosovalue:etf:ETH": {"flow_usd_m": 85.2},
            "treasury:debt:2026-10-01": {"total_public_debt_outstanding": 35.7e12},
            "cftc:cot:disagg:085692": {
                "report_date": "2026-10-01",
                "open_interest": 250000,
                "managed_money": {
                    "long_contracts": 80000,
                    "short_contracts": 45000,
                    "spread_contracts": 12000,
                    "change_long": 3500,
                    "change_short": -1200,
                },
            },
            "cftc:cot:disagg:076651": {"report_date": "2026-10-01", "open_interest": 70000},
            "settrade:flow:MAI": {"net_foreign_thb_m": 125.5},
            "finra:shortvol:latest": {
                "SPY": {"report_date": "2026-10-04", "short_pct": 48.0, "short_volume": 1000000, "finra_reported_total_volume": 2080000},
                "QQQ": {"report_date": "2026-10-04", "short_pct": 52.0, "short_volume": 800000, "finra_reported_total_volume": 1538000},
            },
        },
        stale_keys={"finra:shortvol:latest"},
    )

    monkeypatch.setenv("DIGEST_STORE_PATH", str(tmp_path / "missing_digest.json"))

    adapter = MacroCorpusAdapter(
        vault_path=vault,
        hard_data_path=tmp_path / "missing_hard_data.json",
        sector_dir=tmp_path / "sector_rotation",
        shared_cache=fake_cache,  # type: ignore[arg-type]
        digest_provider=lambda: {"summary": "Daily digest text"},
    )
    snap = adapter.capture_snapshot()

    assert "farside:etf:BTC" in snap.market_observables["btc_spot_etf_flows"]["cache_key"] or "farside:etf:BTC" in snap.market_observables["crypto_macro_liquidity"]["data"]
    assert "sosovalue:etf:ETH" in snap.market_observables["eth_spot_etf_flows"]["cache_key"]
    assert snap.market_observables["us_national_debt"]["cache_key"] == "treasury:debt:2026-10-01"
    assert snap.market_observables["us_national_debt"]["data"]["total_public_debt_outstanding"] == 35.7e12
    assert "copper_cot" in snap.market_observables
    assert "platinum_cot" in snap.market_observables
    assert snap.market_observables["thai_investor_flow_mai"]["status"] == "cached"
    assert snap.market_observables["finra_shortvol"]["is_expired"] is True
    assert len(snap.news_funnel["raw_candidates"]) == 2
    assert any("Macro_Baseline_2026-10-05" in str(n.get("relative_path", "")) for n in snap.catalog_notes)
    assert all(n.get("content_sha256") for n in snap.catalog_notes)
    assert len(snap.strategy_markdown_reports) >= 1
    assert len(snap.vault_observables_snapshots) >= 1

    # Add canonical sector rotation returns & indicator series error to test formatting
    snap_full = MacroCorpusSnapshot(
        snapshot_at=snap.snapshot_at,
        strategy_report_id=snap.strategy_report_id,
        latest_report=snap.latest_report,
        historical_reports=[],
        market_observables=snap.market_observables,
        catalog_notes=snap.catalog_notes,
        sector_rotation={
            "latest_snapshot": {
                "as_of": "2026-10-05",
                "rows": [
                    {
                        "ticker": "XLK",
                        "name": "Technology",
                        "returns_pct": {"1W_absolute_pct": 2.4, "1M_absolute_pct": 5.1, "3M_absolute_pct": 11.2, "1Y_absolute_pct": 28.0},
                    }
                ],
            }
        },
        news_funnel=snap.news_funnel,
        narrative_contexts=snap.narrative_contexts,
        strategy_markdown_reports=snap.strategy_markdown_reports,
        vault_observables_snapshots=snap.vault_observables_snapshots,
        indicator_series=[
            {
                "label": "CPI",
                "series_key": "cpi",
                "indicator_id": "CPI",
                "unit": "%",
                "points": [],
                "error": "stale upstream series",
            }
        ],
        metadata=snap.metadata,
    )

    part00 = format_research_guide(snap_full)
    assert "/29 Cached" in part00 or "Cached" in part00
    part03 = format_us_market_observables(snap_full)
    assert "cached (stale)" in part03
    assert "Copper" in part03 and "Platinum" in part03
    assert "12,000" in part03
    assert "SPY" in part03 and "QQQ" in part03
    assert "Vault Archived Macro Observables" in part03
    part04 = format_thailand_market_observables(snap_full)
    assert "MAI Venue Observables" in part04
    assert "125.5" in part04
    part05 = format_global_and_catalog_notes(snap_full)
    assert "macro-base-01" in part05
    assert "Growth holding up." in part05
    part06 = format_sector_rotation(snap_full)
    assert "+2.4" in part06
    part07 = format_news_and_references(snap_full)
    assert "BoJ Minutes Detail" in part07
    part08 = format_structured_appendix(snap_full)
    assert "stale upstream series" in part08
    assert "extended_macro_archive" in part08


def test_macro_full_retention_schema_and_runtime_wiring(tmp_path: Path, monkeypatch):
    """Verify full Macro fixes: runtime vault sector_dir, vault digest_store, composite unwrap, prop_net_mb, 6M/1Y/excess_pp, transitions, and coverage count."""
    from types import SimpleNamespace
    from api.schemas.macro_notebooklm import macro_export_record_to_dto
    from application.macro.notebooklm_export_ports import MacroExportRecord
    from tools.archivist.runtime_layout import runtime_root_for
    from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter
    from tools.macro.adapters.sector_snapshot_adapter import SectorSnapshotStore
    from tools.macro.notebooklm.global_notes import format_global_and_catalog_notes
    from tools.macro.notebooklm.news import format_news_and_references
    from tools.macro.notebooklm.report import format_current_macro_report
    from tools.macro.notebooklm.sectors_appendix import format_sector_rotation
    from tools.macro.notebooklm.us_market import format_us_market_observables
    from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache
    from schemas.sector_rotation_schemas import QuadrantTransitionEvent, SectorRotationSnapshot, SectorRow

    vault = tmp_path / "memories"
    strat_dir = vault / "30_Knowledge_Base" / "Macroeconomics" / "Strategies"
    snap_dir = vault / "30_Knowledge_Base" / "Macroeconomics" / "Daily_Snapshots"
    strat_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    (vault / "digest_store.json").write_text(
        json.dumps({
            "daily_history": {"2026-11-12": {"market_mood_summary": "Bond yields stable", "items": [{"thai_headline": "Hist Daily Headline", "what_happened": "CPI inline"}]}},
            "weekly_history": {"2026-W46": {"portfolio_health_summary": "Barbell intact", "items": [{"thai_headline": "Hist Weekly Headline", "what_happened": "Tech resilient"}]}},
            "cached_news_candidates": [{"title": "Pre-LLM Cached Candidate", "source": "Reuters", "published_at": "2026-11-12", "summary": "Cached summary"}],
            "cached_youtube_candidates": [{"title": "Cached YT Video", "channel": "MacroVoices", "published_at": "2026-11-12"}],
        }),
        encoding="utf-8",
    )

    # Seed runtime sector_rotation under runtime_root_for(vault) instead of legacy data/sector_rotation
    rt_sector = runtime_root_for(vault, create=True) / "sector_rotation"
    sr_snap = SectorRotationSnapshot(
        input_digest="dig_full",
        snapshot_id="sr_rt_latest",
        as_of_date="2026-11-13",
        coverage={"available": 1, "expected": 1},
        expected_sectors=1,
        available_sectors=1,
        benchmark_status="available",
        rows=[
            SectorRow(
                ticker="XLK",
                name="Technology",
                status="available",
                quadrant="Leading",
                relative_strength=112.0,
                relative_trend=103.0,
                relative_momentum=102.0,
                momentum_direction="rising",
                returns_pct={
                    "1W_absolute_pct": 1.5, "1M_absolute_pct": 3.2, "3M_absolute_pct": 7.4,
                    "6M_absolute_pct": 14.2, "1Y_absolute_pct": 28.5, "YTD_absolute_pct": 22.1,
                    "1W_excess_pp": 0.4, "1M_excess_pp": 1.1, "3M_excess_pp": 2.3,
                    "6M_excess_pp": 4.5, "1Y_excess_pp": 9.8, "YTD_excess_pp": 6.2,
                    "1W_relative_pct": 0.3, "1M_relative_pct": 1.0, "3M_relative_pct": 2.1,
                    "6M_relative_pct": 4.2, "1Y_relative_pct": 8.9, "YTD_relative_pct": 5.8,
                },
                quadrant_transitions=[
                    QuadrantTransitionEvent(
                        event_id="ev_conf", timeframe="weekly", previous_valid_at="2026-11-06",
                        changed_at="2026-11-13", confirmed_at="2026-11-13",
                        from_quadrant="Improving", to_quadrant="Leading", event_type="confirmed_transition",
                    ),
                    QuadrantTransitionEvent(
                        event_id="ev_prov", timeframe="daily", previous_valid_at="2026-11-12",
                        changed_at="2026-11-13", confirmed_at=None,
                        from_quadrant="Leading", to_quadrant="Weakening", event_type="transition",
                    ),
                ],
            )
        ],
    )
    SectorSnapshotStore(rt_sector).save(sr_snap, {"run_ref": "rt_proof"})

    (strat_dir / "Macro_Strategy_Direction_2026-11-14.json").write_text(
        json.dumps({
            "report_id": "strat_rt_1",
            "evaluated_at": "2026-11-14T08:00:00Z",
            "overall_regime": "Reflation",
            "conviction_level": "medium",
            "regime_probabilities": {"Reflation": 68.0},
            "thailand_market_stance": {
                "rationale": "Valuations attractive",
                "investor_flow": {"foreign_net_mb": 4355.85, "institution_net_mb": 382.25, "prop_net_mb": -257.34, "retail_net_mb": -4480.76},
            },
        }),
        encoding="utf-8",
    )
    for idx in range(2):
        (snap_dir / f"Macro_Observables_Snapshot_2026-11-1{4 - idx}.json").write_text(
            json.dumps([{"observable_id": f"obs_s{idx}", "provider": "FRED", "indicator": f"Ind {idx}", "value": 4.1 + idx, "unit": "%", "observed_at": f"2026-11-1{4 - idx}"}]),
            encoding="utf-8",
        )

    cache = ThreadSafeTTLCache(default_ttl_seconds=3600)
    cache.set("treasury:debt:30", [{"record_date": "2026-11-13", "total_public_debt_usd": 36_500_000_000_000.0, "debt_held_by_public_usd": 29_200_000_000_000.0, "intragovernmental_holdings_usd": 7_300_000_000_000.0}])
    cache.set("treasury:debt:5", [{"record_date": "2026-11-13", "total_public_debt_usd": 36_500_000_000_000.0}])
    cache.set("farside:etf:BTC", {"report_date": "2026-11-13", "source": "Farside", "daily_total_usd": 250_000_000, "cumulative_total_usd": 30_000_000_000, "issuers": [{"ticker": "IBIT", "daily_net_inflow_usd": 200_000_000}]})
    cache.set("sosovalue:etf:BTC", {"report_date": "2026-11-13", "source": "SoSoValue", "daily_total_usd": 255_000_000, "cumulative_total_usd": 30_100_000_000})
    cache.set("defillama:stablecoin:supply", {"total_circulating_usd": 190_000_000_000, "change_7d_pct": 1.2, "change_30d_pct": 4.5, "as_of_date": "2026-11-13", "top_stablecoins": [{"symbol": "USDT", "circulating_usd": 125_000_000_000}]})
    cache.set("crypto:benchmark:btc", {"price_usd": 91000.0, "change_24h_pct": 2.1, "change_7d_pct": 6.4, "gold_price_usd": 2650.0, "btc_gold_ratio": 34.34, "as_of_date": "2026-11-13"})
    cache.set("ofr:fsi:latest", {"observation_date": "2026-11-12", "fsi_value": -0.25, "trend_90d": [{"date": "2026-11-11", "value": -0.3}, {"date": "2026-11-12", "value": -0.25}]})

    monkeypatch.setenv("SECTOR_ROTATION_RUNTIME_DIR", "")
    monkeypatch.delenv("SECTOR_ROTATION_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("DIGEST_STORE_PATH", raising=False)

    adapter = MacroCorpusAdapter(vault_path=vault, shared_cache=cache)
    snap = adapter.capture_snapshot()

    assert snap.sector_rotation is not None
    assert snap.sector_rotation["latest_snapshot"]["snapshot_id"] == "sr_rt_latest"
    assert snap.sector_rotation["historical_snapshots"][0]["evidence_ref"] == {"run_ref": "rt_proof"}
    assert snap.digest_history is not None
    assert "2026-11-12" in snap.digest_history["daily_history"]

    p1 = format_current_macro_report(snap)
    assert "68%" in p1
    assert "Confidence: `N/A`" not in p1
    assert "Proprietary `-257.34 MB`" in p1

    p3 = format_us_market_observables(snap)
    assert "36,500,000,000,000.00" in p3
    assert "obs_s0" in p3 and "obs_s1" in p3
    assert "| Trend Date | FSI Value |" in p3

    p5 = format_global_and_catalog_notes(snap)
    assert "IBIT: +200,000,000" in p5
    assert "30d: `+4.50%`" in p5
    assert "USDT: $125,000,000,000" in p5
    assert "BTC/Gold:** `34.34`" in p5

    p6 = format_sector_rotation(snap)
    assert "6M / 1Y" in p6
    assert "+9.8" in p6 and "+8.9" in p6
    assert "## Confirmed Sector Quadrant Transitions" in p6
    assert "## Provisional / Single-Day Sector Quadrant Transitions" in p6

    p7 = format_news_and_references(snap)
    assert "Hist Daily Headline" in p7 and "Hist Weekly Headline" in p7
    assert "Pre-LLM Cached Candidate" in p7

    dto = macro_export_record_to_dto(
        MacroExportRecord(
            export_id="e1", request_key="r1", content_hash="h1",
            inventory={"counts": {"news_pending": 0, "news_filtered": 0, "news_raw_candidates": 243}},
        )
    )
    assert dto.coverage.news_events_count == 243


def test_compact_sector_rotation_deduplicates_historical_points_while_preserving_latest_and_deltas():
    from tools.macro.notebooklm.sectors_appendix import _compact_sector_rotation

    latest_snapshot = {
        "snapshot_id": "snap_latest",
        "rows": [
            {
                "sector_key": "XLK",
                "history": {
                    "daily": [
                        {"date": "2026-11-10", "rs_ratio": 101.2},
                        {"date": "2026-11-11", "rs_ratio": 102.4},
                    ]
                },
                "relative_price_history": [{"date": "2026-11-11", "rel": 1.05}],
            }
        ],
    }
    older_snapshot = {
        "snapshot_id": "snap_older",
        "evidence_ref": {"run_ref": "hist_1"},
        "snapshot": {
            "snapshot_id": "snap_older",
            "rows": [
                {
                    "sector_key": "XLK",
                    "history": {
                        "daily": [
                            {"date": "2026-11-09", "rs_ratio": 99.8},
                            {"date": "2026-11-10", "rs_ratio": 101.2},
                            {"date": "2026-11-11", "rs_ratio": 102.4},
                        ]
                    },
                    "relative_price_history": [{"date": "2026-11-11", "rel": 1.05}],
                }
            ],
        },
    }
    compacted = _compact_sector_rotation({
        "latest_snapshot": latest_snapshot,
        "snapshot": latest_snapshot,
        "historical_snapshots": [older_snapshot],
    })
    assert "snapshot" not in compacted
    assert len(compacted["latest_snapshot"]["rows"][0]["history"]["daily"]) == 2
    hist_entry = compacted["historical_snapshots"][0]
    assert hist_entry["evidence_ref"] == {"run_ref": "hist_1"}
    hist_row = hist_entry["snapshot"]["rows"][0]
    assert hist_row["history_deduped_against_latest"] is True
    assert "history" not in hist_row
    assert "relative_price_history" not in hist_row
    assert "relative_price_history_delta" not in hist_row
    # Only the non-duplicate historical delta point (2026-11-09) stays under history_delta
    assert [pt["date"] for pt in hist_row["history_delta"]["daily"]] == ["2026-11-09"]


def test_macro_notebooklm_sanitizes_warnings_spread_units_country_routing_and_sector_bloat(tmp_path: Path):
    from tools.macro.adapters.macro_corpus_adapter import MacroCorpusAdapter
    from tools.macro.notebooklm.global_notes import format_global_and_catalog_notes
    from tools.macro.notebooklm.report import format_current_macro_report, format_research_guide
    from tools.macro.notebooklm.sectors_appendix import _compact_sector_rotation, format_structured_appendix
    from tools.macro.notebooklm.thai_market import format_thailand_market_observables
    from tools.macro.notebooklm.us_market import format_us_market_observables
    from tools.market.terminal_v2.application.cache import ThreadSafeTTLCache

    # 1. Verify cache_warmer + hard_data_provider hooks on MacroCorpusAdapter
    cache = ThreadSafeTTLCache(default_ttl_seconds=3600)
    warmed = []

    def _warmer():
        warmed.append(True)
        cache.set("bis:policy_rates:latest", {
            "as_of_date": "2026-12-03",
            "rates": [
                {"country": "US", "central_bank": "Fed", "currency": "USD", "rate_value": 3.875, "effective_date": "2026-11"},
                {"country": "TH", "central_bank": "BOT", "currency": "THB", "rate_value": 1.0, "effective_date": "2026-10"},
            ],
            "spreads_vs_bot_repo": {"US": 287.5, "TH": 0.0},
        })
        cache.set("mof_th:public_debt:latest", {
            "reporting_month": "2026-08-31",
            "total_debt_thb": 13191837860000.0,
            "debt_to_gdp_pct": 67.94,
            "fx_rate_usd_thb": 33.87,
            "is_stale": True,
            "stale_reason": "MOF 503 fallback",
        })

    def _hard_data():
        return {
            "as_of_date": "2026-12-03",
            "last_refreshed_at": "2026-12-03T00:00:00Z",
            "records": [
                {"series_id": "TH_REAL_GDP", "indicator_name": "Thailand Real GDP YoY", "value": 2.3, "period": "2026-Q2", "unit": "% YoY", "status": "verified"},
                {"series_id": "TH_CORE_CPI_YOY", "indicator_name": "Thailand Core CPI YoY", "value": 0.5, "period": "2026-08", "unit": "% YoY", "status": "stale", "gap_reason": "อายุเกิน 90 วัน"},
            ],
        }

    adapter = MacroCorpusAdapter(
        vault_path=tmp_path,
        shared_cache=cache,
        cache_warmer=_warmer,
        hard_data_provider=_hard_data,
    )
    warmed_snap = adapter.capture_snapshot()
    assert warmed == [True]
    assert warmed_snap.market_observables["global_policy_rates"]["status"] == "cached"
    assert warmed_snap.thailand_hard_data["records"][1]["status"] == "stale"

    # 2. Verify sanitizer, bps spread unit, country-routed archived observables, and raw evidence summary
    raw_evidence_body = (
        "---\nentity_type: macro_snapshot\n---\n"
        + json.dumps({
            "archive_schema": "sector-rotation-evidence-v1",
            "normalized_prices": {
                "SPY": {"2021-10-01": 406.1, "2026-12-02": 695.5},
                "XLK": {"2021-10-01": 150.2, "2026-12-02": 240.3},
            },
        })
    )
    snap = MacroCorpusSnapshot(
        snapshot_at="2026-12-03T10:00:00Z",
        strategy_report_id="macro_sanitize_test",
        latest_report={
            "strategy_report_id": "macro_sanitize_test",
            "evaluated_at": "2026-12-01T21:34:35",
            "overall_regime": "Reflation",
            "conviction_level": "medium",
            "validation_warnings": [
                "[CREDIT_SPREAD_WARNING] Legacy HYG false positive",
                "Genuine data freshness notice",
            ],
            "asset_allocation": [
                {
                    "asset_class": "USD vs THB",
                    "region": "Thailand",
                    "stance": "Overweight",
                    "confidence": "medium",
                    "rationale": (
                        "ส่วนต่างอัตราดอกเบี้ยนโยบายสหรัฐฯ-ไทยที่กว้างถึง ยังคงเป็นปัจจัยหลัก "
                        "(ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้ จึงยังประเมินส่วนต่างไม่ได้)"
                    ),
                    "why_not_high": "ความมั่นใจถูกจำกัดไว้เพราะไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบาย (Fed-BoT) ที่ตรวจสอบได้ในระบบ",
                }
            ],
            "regional_assessments": {
                "United States": {"economic_state": "Reflation", "growth_score": 0.33, "inflation_score": -1.0, "monetary_score": 0.5, "confidence": 0.9},
                "China": {"economic_state": "Unknown", "growth_score": None, "inflation_score": None, "monetary_score": None, "confidence": 0.0},
            },
            "observable_registry": {
                "obs_country_macro_snapshot_bamlh0a0hym2_20261201": {"observable_id": "obs_country_macro_snapshot_bamlh0a0hym2_20261201", "region": "United States", "indicator": "High Yield Bond Spread", "value": "3.68 % pts", "unit": "%", "is_valid": True},
                "obs_country_macro_snapshot_cp0000ez19m086nest_20261201": {"observable_id": "obs_country_macro_snapshot_cp0000ez19m086nest_20261201", "region": "Euro Area", "indicator": "Euro Area CPI YoY", "value": "4.01 % YoY", "unit": "%", "is_valid": True},
                "obs_diff_us_th_policy_rate_bis": {"observable_id": "obs_diff_us_th_policy_rate_bis", "region": "Global", "indicator": "US-TH Policy Spread", "value": "287.5", "unit": "bps", "is_valid": True},
            },
        },
        market_observables=warmed_snap.market_observables,
        thailand_hard_data=warmed_snap.thailand_hard_data,
        vault_observables_snapshots=[
            {
                "file_name": "Macro_Observables_Snapshot_2026-12-01.json",
                "observables": [
                    {"observable_id": "obs_country_macro_snapshot_pcepilfe_20261201", "provider": "FRED", "indicator": "Core PCE", "value": "3.26%", "unit": "%", "observed_at": "2026-12-01"},
                    {"observable_id": "obs_th_gdp_nesdc", "provider": "NESDC", "indicator": "Thailand Real GDP", "value": "2.30", "unit": "% YoY", "observed_at": "2026-Q2"},
                    {"observable_id": "obs_country_macro_snapshot_cp0000ez19m086nest_20261201", "provider": "FRED", "indicator": "Euro Area CPI", "value": "4.01%", "unit": "%", "observed_at": "2026-12-01"},
                ],
            }
        ],
        catalog_notes=[
            {
                "note_id": "sr_ev_1",
                "title": "US Sector Rotation 2026-09-30",
                "entity_type": "macro_snapshot",
                "relative_path": "30_Knowledge_Base/Macroeconomics/Daily_Snapshots/_undated/Sector_Rotation_2026-09-30.md",
                "date": "2026-09-30",
                "content_sha256": "abc123",
                "full_body": raw_evidence_body,
            }
        ],
        metadata={"counts": {}, "warnings": []},
    )

    p0 = format_research_guide(snap)
    assert "Strict Country Isolation & Freshness Rule" in p0

    p1 = format_current_macro_report(snap)
    assert "CREDIT_SPREAD_WARNING" not in p1
    assert "Genuine data freshness notice" in p1
    assert "+287.5 bps" in p1
    assert "ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้" not in p1
    assert "ไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบาย (Fed-BoT)" not in p1
    assert "| Country / Region | Observable ID |" in p1
    assert "Regions Without Verified Quantitative Regime Scores Yet:** `China`" in p1

    p3 = format_us_market_observables(snap)
    assert "obs_country_macro_snapshot_pcepilfe_20261201" in p3
    assert "obs_th_gdp_nesdc" not in p3
    assert "obs_country_macro_snapshot_cp0000ez19m086nest_20261201" not in p3

    p4 = format_thailand_market_observables(snap)
    assert "obs_th_gdp_nesdc" in p4
    assert "[STALE / OFFLINE VAULT FALLBACK]" in p4
    assert "Settrade Live API Notice" in p4
    assert "| stale |" in p4

    p5 = format_global_and_catalog_notes(snap)
    assert "+287.5 bps" in p5
    assert "+287.50%" not in p5
    assert "obs_country_macro_snapshot_cp0000ez19m086nest_20261201" in p5
    assert "Archive Schema:** `sector-rotation-evidence-v1`" in p5
    assert "normalized_prices" not in p5

    p8 = format_structured_appendix(snap)
    assert "CREDIT_SPREAD_WARNING" not in p8
    assert "ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้" not in p8

    # 3. Verify quadrant_transitions deduplication in _compact_sector_rotation
    ev1 = {"event_id": "e1", "timeframe": "weekly", "changed_at": "2026-11-01", "from_quadrant": "Improving", "to_quadrant": "Leading", "event_type": "confirmed_transition"}
    ev_old = {"event_id": "e0", "timeframe": "weekly", "changed_at": "2026-10-01", "from_quadrant": "Lagging", "to_quadrant": "Improving", "event_type": "confirmed_transition"}
    comp = _compact_sector_rotation({
        "latest_snapshot": {"snapshot_id": "s2", "rows": [{"ticker": "XLK", "quadrant_transitions": [ev1]}]},
        "historical_snapshots": [{"snapshot_id": "s1", "snapshot": {"snapshot_id": "s1", "rows": [{"ticker": "XLK", "quadrant_transitions": [ev_old, ev1]}]}}],
    })
    h_row = comp["historical_snapshots"][0]["snapshot"]["rows"][0]
    assert h_row["quadrant_transitions_deduped_against_latest"] is True
    assert "quadrant_transitions" not in h_row
    assert [e["event_id"] for e in h_row["quadrant_transitions_delta"]] == ["e0"]


def test_macro_notebooklm_cleans_legacy_notes_fiscal_health_country_labels_html_thai_and_etf_dedupe():
    """Verify all 7 forensic audit fixes across Parts 01, 04, 05, 07, and 08."""
    snap = MacroCorpusSnapshot(
        snapshot_at="2026-12-03T12:00:00Z",
        strategy_report_id="rep_audit_7",
        latest_report={
            "strategy_report_id": "rep_audit_7",
            "evaluated_at": "2026-12-01T14:00:00Z",
            "overall_regime": "Reflation",
            "validation_warnings": [],
            "observable_registry": {
                "obs_country_macro_snapshot_bamlh0a0hym2_20261201": {
                    "observable_id": "obs_country_macro_snapshot_bamlh0a0hym2_20261201",
                    "indicator": "High Yield Bond Spread (BAMLH0A0HYM2)",
                    "value": "3.15 %",
                    "unit": "%",
                    "region": "United States",
                    "is_valid": True,
                },
                "obs_regional_macro_snapshot_epp_20261201": {
                    "observable_id": "obs_regional_macro_snapshot_epp_20261201",
                    "indicator": "Asia Pacific ex-Japan (iShares MSCI) (EPP)",
                    "value": "56.10",
                    "region": "Japan",  # legacy erroneous region tag
                },
                "obs_global_macro_snapshot_ndx_20261201": {
                    "observable_id": "obs_global_macro_snapshot_ndx_20261201",
                    "indicator": "Nasdaq 100 (^NDX)",
                    "value": "27,200.58",
                    "region": "Global",
                },
                "obs_diff_us_th_policy_rate_bis": {
                    "observable_id": "obs_diff_us_th_policy_rate_bis",
                    "indicator": "US-Thailand Policy Rate Differential (BIS)",
                    "value": "287.5",
                    "unit": "bps",
                    "region": "Global",
                },
            },
            "regional_assessments": {
                "Thailand": {
                    "economic_state": "Stagflation",
                    "growth_score": 0.0,
                    "inflation_score": -1.0,
                    "monetary_score": 1.0,
                    "confidence": 0.9,
                    "coverage": 1.0,
                    "fiscal_health": {
                        "debt_to_gdp_pct": None,
                        "statutory_limit_pct": 70.0,
                        "status": "unknown",
                        "public_debt_million_thb": None,
                    },
                }
            },
            "dashboard_indicators": [
                {"indicator_id": "obs_ey_gspc", "label": "S&P 500 Forward Earnings Yield", "region": "US", "value": 4.87, "unit": "%"},
                {"indicator_id": "obs_global_macro_snapshot_tnx_20261201", "label": "10-Year Treasury Yield (^TNX)", "region": "Global", "value": "4.9960%", "unit": "%"},
                {"indicator_id": "obs_diff_us_th_policy_rate_bis", "label": "US-Thailand Policy Rate Differential (BIS)", "region": "Global", "value": 287.5, "unit": "bps"},
            ],
        },
        historical_reports=[
            {
                "strategy_report_id": "legacy_jul_no_registry",
                "evaluated_at": "2026-07-09T00:00:00Z",
                "validation_warnings": ["[SOURCE_REF_PENALTY]", "[CREDIT_SPREAD_WARNING]"],
                "observable_registry": {},
                "asset_allocation": [
                    {
                        "asset_class": "USD vs THB",
                        "stance": "Overweight",
                        "rationale": "ส่วนต่างอัตราดอกเบี้ยนโยบายที่กว้างถึง สนับสนุนการแข็งค่า (ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้ จึงยังประเมินส่วนต่างไม่ได้)",
                    }
                ],
            },
            {
                "strategy_report_id": "genuine_stress_report",
                "evaluated_at": "2026-06-01T00:00:00Z",
                "validation_warnings": ["[CREDIT_SPREAD_WARNING]"],
                "observable_registry": {
                    "obs_hy_spread": {
                        "observable_id": "obs_hy_spread",
                        "indicator": "High Yield Bond Spread (BAMLH0A0HYM2)",
                        "value": "6.40 %",
                        "unit": "%",
                        "is_valid": True,
                    }
                },
            },
        ],
        market_observables={
            "thai_investor_flow": {
                "status": "cached",
                "data": {
                    "as_of": "03/12/2026",
                    "investors": [
                        {"name_en": "Foreign", "buy_value": 43303377005, "sell_value": 42186343696, "net_value": 1117033309}
                    ],
                },
            },
            "thai_retail_gold": {
                "status": "cached",
                "data": {"announced_at": "03/12/2569 เวลา 17:24 น. (ครั้งที่ 57)", "bar": {"sell": 59550.0}},
            },
            "mof_th_public_debt": {
                "status": "cached",
                "data": {
                    "reporting_month": "2026-08-31",
                    "total_debt_thb": 13191837860000.0,
                    "debt_to_gdp_pct": 67.94,
                    "is_stale": True,
                },
            },
            "crypto_macro_liquidity": {
                "status": "cached",
                "data": {
                    "macro:crypto_liquidity": {
                        "as_of_date": "2026-12-03",
                        "liquidity_regime": "CONTRACTING",
                        "btc_price_usd": 52778.34,
                        "btc_change_24h_pct": -10.34,
                        "btc_change_7d_pct": -12.76,
                        "btc_gold_ratio": 14.07,
                        "stablecoin_total_usd": 281187723368,
                        "stablecoin_change_7d_pct": -0.36,
                        "stablecoin_change_30d_pct": -4.43,
                        "etf_daily_net_inflow_usd": 190200000,
                        "etf_cumulative_total_usd": 50720000000,
                    },
                    "farside:etf:BTC": {
                        "report_date": "2026-12-02",
                        "source": "Farside",
                        "daily_total_usd": 190200000,
                        "cumulative_total_usd": 50720000000,
                    },
                },
            },
            "btc_spot_etf_flows": {
                "status": "cached",
                "data": {
                    "farside:etf:BTC": {
                        "report_date": "2026-12-02",
                        "source": "Farside",
                        "daily_total_usd": 190200000,
                        "cumulative_total_usd": 50720000000,
                    },
                    "sosovalue:etf:BTC": {
                        "report_date": "2026-12-02",
                        "source": "Farside",
                        "daily_total_usd": 190200000,
                        "cumulative_total_usd": 50720000000,
                    },
                },
            },
            "eth_spot_etf_flows": {
                "status": "cached",
                "data": {
                    "farside:etf:ETH": {
                        "report_date": "2026-12-03",
                        "source": "Farside",
                        "daily_total_usd": 0.0,
                        "cumulative_total_usd": 10820000000,
                        "issuers": [{"ticker": "ETHA", "daily_net_inflow_usd": None}],
                    }
                },
            },
            "polymarket_markets": {
                "status": "cached",
                "data": {
                    "polymarket:markets:30": [
                        {
                            "question": "Fed rate cut in December?",
                            "outcomes": [{"label": "Yes", "price": 0.62}, {"label": "No", "price": 0.38}],
                            "volume_24h_usd": None,
                            "end_date": "2026-12-18",
                        },
                        {
                            "question": "Will the lowest temperature in London be 6°C on December 4?",
                            "outcomes": [{"label": "Yes", "price": 0.12}, {"label": "No", "price": 0.88}],
                            "volume_24h_usd": 100,
                            "end_date": "2026-12-04",
                        },
                        {
                            "question": "Counter-Strike: FURIA vs Natus Vincere (BO3) - PGL Major",
                            "outcomes": [{"label": "FURIA", "price": 0.55}, {"label": "NAVI", "price": 0.45}],
                            "volume_24h_usd": 2900000,
                            "end_date": "2026-12-04",
                        },
                    ]
                },
            },
        },
        catalog_notes=[
            {
                "note_id": "n_old_md",
                "title": "Macro Strategy Direction 2026-10-03",
                "entity_type": "macro_strategy",
                "relative_path": "30_Knowledge_Base/Macroeconomics/Strategies/2026-10-03.md",
                "full_body": "> - **เหตุผลรองรับ (Rationale):** ส่วนต่างอัตราดอกเบี้ยนโยบาย () ยังคงสนับสนุนดอลลาร์ (ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้ จึงยังประเมินส่วนต่างไม่ได้)\n- [CREDIT_SPREAD_WARNING]\n",
            }
        ],
        strategy_markdown_reports=[
            {
                "file_name": "Macro Strategy Report 2026-10-03.md",
                "relative_path": "30_Knowledge_Base/Macroeconomics/Strategies/2026-10-03-json.md",
                "content": json.dumps({
                    "validation_warnings": ["[CREDIT_SPREAD_WARNING]"],
                    "asset_allocation": [
                        {
                            "asset_class": "USD vs THB",
                            "rationale": "ส่วนต่างอัตราดอกเบี้ยนโยบายที่กว้างถึง สนับสนุนการแข็งค่า (ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้ จึงยังประเมินส่วนต่างไม่ได้)",
                        }
                    ],
                }, ensure_ascii=False),
            }
        ],
        news_funnel={
            "raw_candidates": [
                {
                    "title": "S&amp;P 500 &#8216;Steady&#8217; &mdash; Update",
                    "source": "Bloomberg",
                    "summary": '<a href="https://example.com/a">Inflation Here to Stay</a>&nbsp;&nbsp;<font color="#6f6f6f">Bloomberg</font>',
                    "published_at": "2026-12-03",
                    "url": "https://example.com/a",
                }
            ]
        },
        metadata={"counts": {}, "warnings": []},
    )

    # Part 01 assertions
    p1 = format_current_macro_report(snap)
    assert "## 10. Integrity Warnings & Guardrail Flags" in p1
    assert "| **Asia Pacific ex-Japan** | `obs_regional_macro_snapshot_epp_20261201`" in p1
    assert "| **Japan** | `obs_regional_macro_snapshot_epp_20261201`" not in p1
    assert "| **United States** | `obs_global_macro_snapshot_ndx_20261201`" in p1
    assert "| **US vs Thailand** | `obs_diff_us_th_policy_rate_bis`" in p1
    assert "Thailand Fiscal Health:** Debt/GDP `67.94%`" in p1
    assert "Status `within_ceiling`" in p1
    assert "13,191,837.86 MB" in p1
    assert "[STALE / OFFLINE VAULT FALLBACK, Month `2026-08-31`]" in p1
    assert "| S&P 500 Forward Earnings Yield | `obs_ey_gspc` | **United States** |" in p1
    assert "| 10-Year Treasury Yield (^TNX) | `obs_global_macro_snapshot_tnx_20261201` | **United States** |" in p1

    # Part 04 assertions (readable Thai Unicode + explicit Net Value (THB))
    p4 = format_thailand_market_observables(snap)
    assert "03/12/2569 เวลา 17:24 น." in p4
    assert "\\u0e40\\u0e27\\u0e25\\u0e32" not in p4
    assert "| Investor Group | Buy (THB) | Sell (THB) | Net Value (THB) |" in p4

    # Part 05 assertions (legacy note sanitization, ETF dedupe, crypto liquidity formatting, Polymarket macro filter)
    p5 = format_global_and_catalog_notes(snap)
    assert "CREDIT_SPREAD_WARNING" not in p5
    assert "ยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้" not in p5
    assert "ที่กว้างถึง สนับสนุน" not in p5
    assert "ส่วนต่างอัตราดอกเบี้ยนโยบาย ()" not in p5
    assert "Liquidity Regime:** `CONTRACTING`" in p5
    assert '{"as_of_date":' not in p5
    assert p5.count("Daily Net `+190,200,000 USD`") == 1
    assert "Pending US market close — issuer flows not yet published" in p5
    assert "Polymarket Prediction Market Implied Probabilities (Macro & Geopolitics Only)" in p5
    assert "Fed rate cut in December?" in p5
    assert "lowest temperature in London" not in p5
    assert "Counter-Strike" not in p5
    assert "$N/A" not in p5

    # Part 07 assertions (clean HTML stripped from Markdown news)
    p7 = format_news_and_references(snap)
    assert "<a href=" not in p7
    assert "<font " not in p7
    assert "&nbsp;" not in p7
    assert "&amp;" not in p7
    assert "S&P 500 ‘Steady’" in p7
    assert "Inflation Here to Stay Bloomberg" in p7

    # Part 08 assertions (legacy pre-registry bare CREDIT_SPREAD_WARNING suppressed, genuine >5% preserved!)
    p8 = format_structured_appendix(snap)
    hist_block = p8.split("```json:historical_reports\n")[1].split("\n```")[0]
    hist_parsed = json.loads(hist_block)
    legacy_rep = next(r for r in hist_parsed if r["strategy_report_id"] == "legacy_jul_no_registry")
    stress_rep = next(r for r in hist_parsed if r["strategy_report_id"] == "genuine_stress_report")
    assert legacy_rep["validation_warnings"] == ["[SOURCE_REF_PENALTY]"]
    assert "ยังไม่มีข้อมูลส่วนต่าง" not in legacy_rep["asset_allocation"][0]["rationale"]
    assert stress_rep["validation_warnings"] == ["[CREDIT_SPREAD_WARNING]"]


def test_render_spot_etf_flows_discloses_partial_session_when_major_issuers_missing():
    from tools.macro.notebooklm.global_notes import _render_spot_etf_flows

    lines: list[str] = []
    _render_spot_etf_flows(
        lines,
        "BTC Spot ETFs",
        {
            "report_date": "2026-12-04",
            "source": "Farside",
            "daily_total_usd": -7_300_000.0,
            "cumulative_total_usd": 49_997_000_000.0,
            "is_partial": False,  # Even legacy cached entries missing is_partial flag are caught
            "issuers": [
                {"ticker": "IBIT", "daily_net_inflow_usd": None},
                {"ticker": "FBTC", "daily_net_inflow_usd": None},
                {"ticker": "BITB", "daily_net_inflow_usd": -10_500_000.0},
                {"ticker": "ARKB", "daily_net_inflow_usd": 6_700_000.0},
            ],
        },
    )
    rendered = "\n".join(lines)
    assert "Partial session — pending issuers not yet reported: IBIT, FBTC; do NOT treat as final daily total" in rendered
    assert "IBIT: N/A | FBTC: N/A | BITB: -10,500,000 | ARKB: +6,700,000" in rendered


