import pytest
from tools.macro.valuation import build_valuation_observables, build_credit_spread_observable, _find_dgs10_in_observables
from validators.valuation_guardrails import check_valuation_contradiction, check_credit_spread_warning
from schemas.macro_schemas import MarketObservable, MacroStrategyDirection, AssetAllocationView


def test_valuation_dgs10_static_fallback_marked_invalid(monkeypatch):
    """เมื่อ DGS10 resolve ไม่ได้ทั้งจาก snapshot และ FRED (Static Fallback 4.25%),
    observable ที่ append ต้อง is_valid=False เพื่อไม่ให้ downstream (เช่น dcf_valuation.py)
    เข้าใจผิดว่าเป็นข้อมูลจริงและไม่ยอม flag hardcoded_us_risk_free:dcf"""
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    def mock_getter(sym):
        return {}

    obs = build_valuation_observables(existing_observables=[], ticker_info_getter=mock_getter)
    dgs10_obs = next(o for o in obs if "dgs10" in o.observable_id)

    assert dgs10_obs.value == "4.25"
    assert dgs10_obs.provider == "Static Fallback"
    assert dgs10_obs.is_valid is False
    assert dgs10_obs.stale_reason != ""

    # downstream resolver ต้องมองข้าม observable ที่ invalid นี้ ไม่ใช่คืนค่ากลับมาเหมือนเป็นของจริง
    resolved_val, resolved_id = _find_dgs10_in_observables(obs)
    assert resolved_val is None
    assert resolved_id is None


def test_valuation_normal_erp():
    # Mock forward PE = 20 (EY = 5.00%), DGS10 = 4.25%. ERP = 0.75% (< 1.5% rich threshold)
    def mock_getter(sym):
        if sym == "^GSPC":
            return {"forwardPE": 20.0, "trailingPE": 22.0}
        return {}

    obs = build_valuation_observables(ticker_info_getter=mock_getter, dgs10_value=4.25)
    assert len(obs) == 3
    ey_obs = next(o for o in obs if o.observable_id == "obs_ey_gspc")
    erp_obs = next(o for o in obs if o.observable_id == "obs_erp_gspc")
    dgs10_obs = next(o for o in obs if "dgs10" in o.observable_id)

    assert ey_obs.is_valid is True
    assert ey_obs.value == "5.00"
    assert erp_obs.is_valid is True
    assert erp_obs.value == "0.75"
    assert erp_obs.metadata["is_rich"] is True
    assert erp_obs.metadata["symbol_used"] == "^GSPC"
    assert dgs10_obs.value == "4.25"


def test_valuation_missing_forward_pe_fallback():
    # All symbols missing forwardPE, trailingPE available on SPY
    def mock_getter(sym):
        if sym == "SPY":
            return {"trailingPE": 25.5}
        return {}

    obs = build_valuation_observables(ticker_info_getter=mock_getter, dgs10_value=4.25)
    assert len(obs) == 3
    erp_obs = next(o for o in obs if o.observable_id == "obs_erp_gspc")
    tpe_obs = next(o for o in obs if o.observable_id == "obs_trailing_pe_gspc")
    dgs10_obs = next(o for o in obs if "dgs10" in o.observable_id)

    assert erp_obs.is_valid is False
    assert "Missing forwardPE" in erp_obs.stale_reason
    assert erp_obs.value == "N/A"

    assert tpe_obs.is_valid is True
    assert tpe_obs.value == "25.50"
    assert tpe_obs.unit == "ratio"
    assert tpe_obs.metadata["symbol_used"] == "SPY"
    assert dgs10_obs.value == "4.25"


def test_valuation_guardrail_rich_erp_downgrade():
    erp_obs = MarketObservable(
        observable_id="obs_erp_gspc",
        asset_bucket="equities",
        region="US",
        indicator="S&P 500 Equity Risk Premium",
        value="0.75",
        unit="%",
        observed_at="2026-07-05",
        source_file="test.py",
        is_valid=True,
        metadata={"erp_decimal": 0.0075}
    )
    direction = MacroStrategyDirection(
        evaluated_at="2026-07-05T00:00:00",
        overall_regime="Reflation",
        asset_allocation=[
            AssetAllocationView(
                asset_class="US Equities",
                asset_bucket="equities",
                stance="Overweight",
                confidence="high",
                rationale="Growth is strong",
                supporting_data=["GDP +3%"],
                allocation_delta="+2% vs benchmark",
                source_refs=["test1.py", "test2.py"],
                observable_refs=["obs_erp_gspc"]
            )
        ],
        focus_themes=["Growth"],
        conviction_level="high",
        conviction_rationale="Strong economy",
        quant_narrative_alignment="aligned",
        observable_registry={"obs_erp_gspc": erp_obs}
    )

    # Guardrail runs automatically during Pydantic initialization via validate_all_contradictions
    assert direction.asset_allocation[0].confidence == "medium"
    assert any("VALUATION_RICH_WARNING" in str(w) for w in direction.asset_allocation[0].validation_warnings)


def test_valuation_guardrail_with_hedge_keywords():
    erp_obs = MarketObservable(
        observable_id="obs_erp_gspc",
        asset_bucket="equities",
        region="US",
        indicator="S&P 500 Equity Risk Premium",
        value="0.75",
        unit="%",
        observed_at="2026-07-05",
        source_file="test.py",
        is_valid=True,
        metadata={"erp_decimal": 0.0075}
    )
    direction = MacroStrategyDirection(
        evaluated_at="2026-07-05T00:00:00",
        overall_regime="Reflation",
        asset_allocation=[
            AssetAllocationView(
                asset_class="US Equities",
                asset_bucket="equities",
                stance="Overweight",
                confidence="high",
                rationale="Growth is strong with put option hedge to protect downside",
                supporting_data=["GDP +3%"],
                allocation_delta="+2% vs benchmark",
                source_refs=["test1.py", "test2.py"],
                observable_refs=["obs_erp_gspc"]
            )
        ],
        focus_themes=["Growth"],
        conviction_level="high",
        conviction_rationale="Strong economy",
        quant_narrative_alignment="aligned",
        observable_registry={"obs_erp_gspc": erp_obs}
    )

    findings = check_valuation_contradiction(direction)
    assert len(findings) == 0


def test_credit_spread_warning():
    hy_obs = MarketObservable(
        observable_id="obs_hy_spread",
        asset_bucket="fixed_income",
        region="US",
        indicator="High Yield Bond Spread",
        value="5.50",
        unit="% pts",
        observed_at="2026-07-05",
        source_file="test.py",
        is_valid=True,
        metadata={"hy_spread_pct": 5.50}
    )
    direction = MacroStrategyDirection(
        evaluated_at="2026-07-05T00:00:00",
        overall_regime="Reflation",
        asset_allocation=[],
        focus_themes=["Defensive"],
        conviction_level="medium",
        conviction_rationale="Cautious",
        quant_narrative_alignment="aligned",
        observable_registry={"obs_hy_spread": hy_obs}
    )

    findings = check_credit_spread_warning(direction)
    assert len(findings) == 1
    assert "CREDIT_SPREAD_WARNING" in str(findings[0].warning)
    assert findings[0].downgrade_conviction is False


def test_credit_spread_observable_and_guardrail_ignore_hyg_etf_price():
    """High Yield Bond ETF (HYG = $76.21 USD) must NEVER be mistaken for HY Credit Spread (BAMLH0A0HYM2 = 3.68%)."""
    hyg_etf = MarketObservable(
        observable_id="obs_global_macro_snapshot_hyg_20261201",
        asset_bucket="fixed_income",
        region="Global",
        indicator="High Yield Bond ETF (HYG) (`HYG`)",
        value="76.21",
        unit="USD",
        observed_at="2026-12-01",
        source_file="Global_Macro_Snapshot_2026-12-01.md",
        is_valid=True,
        metadata={"val": 76.21},
    )
    baml_spread = MarketObservable(
        observable_id="obs_country_macro_snapshot_bamlh0a0hym2_20261201",
        asset_bucket="fixed_income",
        region="United States",
        indicator="High Yield Bond Spread (`BAMLH0A0HYM2`)",
        value="3.68 % pts",
        unit="%",
        observed_at="2026-11-27",
        source_file="Country_Macro_Snapshot_2026-12-01.md",
        is_valid=True,
        metadata={"val": 3.68},
    )

    # Even when HYG appears FIRST, build_credit_spread_observable must pick BAMLH0A0HYM2
    picked = build_credit_spread_observable(existing_observables=[hyg_etf, baml_spread])
    assert picked is not None
    assert picked.observable_id == baml_spread.observable_id
    assert picked.metadata["hy_spread_pct"] == 3.68
    assert "hy_spread_pct" not in hyg_etf.metadata

    # Guardrail must NOT fire CREDIT_SPREAD_WARNING when HY OAS = 3.68% (<= 5.0%)
    direction = MacroStrategyDirection(
        evaluated_at="2026-12-01T00:00:00",
        overall_regime="Reflation",
        asset_allocation=[],
        focus_themes=["Growth"],
        conviction_level="medium",
        conviction_rationale="Benign credit spreads",
        quant_narrative_alignment="aligned",
        observable_registry={
            hyg_etf.observable_id: hyg_etf,
            baml_spread.observable_id: baml_spread,
        },
    )
    assert check_credit_spread_warning(direction) == []
    assert not any("CREDIT_SPREAD_WARNING" in str(w) for w in direction.validation_warnings)


def test_macro_dashboard_dto_suppresses_legacy_false_credit_spread_warning():
    from api.schemas.macro import macro_dashboard_dto_from_raw
    from schemas.warning_registry import CREDIT_SPREAD_WARNING, WarningMessage

    serialized_warning = str(WarningMessage(CREDIT_SPREAD_WARNING))

    raw_benign = {
        "evaluated_at": "2026-12-01T21:34:35",
        "overall_regime": "Reflation",
        "validation_warnings": [serialized_warning, "CREDIT_SPREAD_WARNING"],
        "observable_registry": {
            "obs_global_macro_snapshot_hyg_20261201": {
                "observable_id": "obs_global_macro_snapshot_hyg_20261201",
                "indicator": "High Yield Bond ETF (HYG) (`HYG`)",
                "value": "76.21",
                "unit": "USD",
                "is_valid": True,
                "metadata": {"hy_spread_pct": 76.21},
            },
            "obs_country_macro_snapshot_bamlh0a0hym2_20261201": {
                "observable_id": "obs_country_macro_snapshot_bamlh0a0hym2_20261201",
                "indicator": "High Yield Bond Spread (`BAMLH0A0HYM2`)",
                "value": "3.68 % pts",
                "unit": "%",
                "is_valid": True,
                "metadata": {"val": 3.68},
            },
        },
    }
    dto_benign = macro_dashboard_dto_from_raw(raw_benign)
    assert dto_benign.warnings == []

    # Genuine high credit spread (> 5.0%) must still surface CREDIT_SPREAD_WARNING
    raw_danger = {
        "evaluated_at": "2026-12-01T21:34:35",
        "overall_regime": "Recession",
        "validation_warnings": [serialized_warning],
        "observable_registry": {
            "obs_country_macro_snapshot_bamlh0a0hym2_20261201": {
                "observable_id": "obs_country_macro_snapshot_bamlh0a0hym2_20261201",
                "indicator": "High Yield Bond Spread (`BAMLH0A0HYM2`)",
                "value": "5.45 % pts",
                "unit": "%",
                "is_valid": True,
                "metadata": {"val": 5.45},
            },
        },
    }
    dto_danger = macro_dashboard_dto_from_raw(raw_danger)
    assert len(dto_danger.warnings) == 1
    assert dto_danger.warnings[0].code == "CREDIT_SPREAD_WARNING"


def test_macro_dashboard_dto_sanitizes_legacy_missing_policy_spread_copy():
    from api.schemas.macro import macro_dashboard_dto_from_raw

    raw_report = {
        "evaluated_at": "2026-12-01T21:34:35",
        "overall_regime": "Reflation",
        "asset_allocation": [
            {
                "asset_class": "USD vs THB",
                "region": "Thailand",
                "stance": "Overweight",
                "confidence": "medium",
                "rationale": (
                    "ส่วนต่างอัตราดอกเบี้ยนโยบายสหรัฐฯ-ไทยที่กว้างถึง ยังคงเป็นปัจจัยหลักที่สนับสนุนการแข็งค่าของดอลลาร์ "
                    "(ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้ จึงยังประเมินส่วนต่างไม่ได้)"
                ),
                "why_not_high": "ความมั่นใจถูกจำกัดไว้เพราะไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบาย (Fed-BoT) ที่ตรวจสอบได้ในระบบ",
            }
        ],
        "observable_registry": {
            "obs_diff_us_th_policy_rate_bis": {
                "observable_id": "obs_diff_us_th_policy_rate_bis",
                "value": "287.5",
                "unit": "bps",
                "is_valid": True,
            }
        },
        "thailand_market_stance": {
            "policy_spread_bps": 287.5,
            "rationale": (
                "กลยุทธ์จัดสรรสินทรัพย์: USD vs THB: Overweight "
                "(ส่วนต่างอัตราดอกเบี้ยนโยบายสหรัฐฯ-ไทยที่กว้างถึง ยังคงเป็นปัจจัยหลัก "
                "(ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้ จึงยังประเมินส่วนต่างไม่ได้))"
            ),
        },
    }
    dto = macro_dashboard_dto_from_raw(raw_report)
    assert len(dto.asset_allocation) == 1
    usd_thb = dto.asset_allocation[0]
    assert "+287.5 bps" in usd_thb.rationale
    assert "ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้" not in usd_thb.rationale
    assert usd_thb.why_not_high == ""
    assert dto.thailand_market_stance is not None
    assert "+287.5 bps" in dto.thailand_market_stance["rationale"]
    assert "ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้" not in dto.thailand_market_stance["rationale"]

    from core.macro.sanitizers import sanitize_macro_report_copy
    sanitized = sanitize_macro_report_copy(raw_report)
    assert "+287.5 bps" in sanitized["thailand_market_stance"]["rationale"]
    assert "ปัจจุบันยังไม่มีข้อมูลส่วนต่างอัตราดอกเบี้ยนโยบายที่ยืนยันได้" not in sanitized["thailand_market_stance"]["rationale"]

