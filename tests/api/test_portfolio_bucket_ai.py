"""Tests for AI Bucket Auto-Assignment and Batch Reassignment Endpoints."""
from unittest.mock import patch, MagicMock
import pytest

from tools.portfolio.services.bucket_ai_service import (
    HoldingBucketRecommendationLLMResult,
    HoldingRecommendationLLMItem,
)


@pytest.fixture
def isolated_ai_portfolio(tmp_path, monkeypatch):
    """Set up isolated vault path and reattach modules for portfolio AI tests."""
    from tests.conftest import _reset_portfolio_modules
    mods = _reset_portfolio_modules(tmp_path, monkeypatch)
    core = mods.core

    post, state = core._load_or_init()
    h_cash = core.Holding(
        symbol="CASH_THB",
        asset_type="Cash",
        units=100_000.0,
        current_price_thb=1.0,
        avg_cost_thb=1.0,
        bucket_id="growth",  # Intentionally mismatched: Cash inside growth
    )
    h_stock = core.Holding(
        symbol="NVDA",
        asset_type="Stock",
        units=10.0,
        current_price_thb=4000.0,
        avg_cost_thb=3500.0,
        bucket_id=None,  # Unassigned
    )
    state.holdings = [h_cash, h_stock]
    state.allocation_targets = [
        core.AllocationTarget(bucket_id="growth", name="Core Growth", target_percent=70.0, color="#3B82F6"),
        core.AllocationTarget(bucket_id="reserve", name="Emergency Reserve", target_percent=30.0, color="#10B981"),
    ]
    core._save(post, state)

    return tmp_path


def test_batch_reassign_holding_buckets_success(authed_client, isolated_ai_portfolio):
    payload = {
        "assignments": [
            {"symbol": "NVDA", "bucket_id": "growth"},
            {"symbol": "CASH_THB", "bucket_id": "reserve"},
        ]
    }
    r = authed_client.put("/api/portfolio/actual/holdings/batch-bucket-map", json=payload)
    assert r.status_code == 200
    data = r.json()

    nvda = next((h for h in data["holdings"] if h["symbol"] == "NVDA"), None)
    cash = next((h for h in data["holdings"] if h["symbol"] == "CASH_THB"), None)

    assert nvda is not None
    assert nvda["bucket_id"] == "growth"
    assert cash is not None
    assert cash["bucket_id"] == "reserve"


def test_batch_reassign_holding_buckets_invalid_bucket(authed_client, isolated_ai_portfolio):
    payload = {
        "assignments": [
            {"symbol": "NVDA", "bucket_id": "non_existent_bucket"},
        ]
    }
    r = authed_client.put("/api/portfolio/actual/holdings/batch-bucket-map", json=payload)
    assert r.status_code == 422
    assert "ไม่พบ bucket_id" in r.json()["detail"]


def test_recommend_holding_buckets_success(authed_client, isolated_ai_portfolio):
    mock_llm_result = HoldingBucketRecommendationLLMResult(
        recommendations=[
            HoldingRecommendationLLMItem(
                symbol="NVDA",
                recommended_bucket_id="growth",
                reason="หุ้นเทคโนโลยีเติบโตสูง เหมาะกับกลุ่ม Core Growth",
            ),
            HoldingRecommendationLLMItem(
                symbol="CASH_THB",
                recommended_bucket_id="reserve",
                reason="เงินสดสภาพคล่องสูง ควรอยู่ในกลุ่มเงินสำรองฉุกเฉิน",
            ),
        ],
    )

    with patch("core.llm_factory.invoke_structured_llm", return_value=mock_llm_result):
        r = authed_client.post("/api/portfolio/actual/holdings/ai-recommend-buckets?portfolio_id=default")
        assert r.status_code == 200
        data = r.json()

        assert len(data["recommendations"]) == 2
        assert data["summary"] == "AI ประเมินแล้ว 2 จาก 2 รายการ แนะนำให้เปลี่ยนกลุ่ม 2 รายการ: CASH_THB, NVDA"
        assert data["total_unassigned"] == 1  # NVDA was None
        assert data["total_mismatched"] == 1  # CASH_THB moved from growth to reserve

        nvda_rec = next(rec for rec in data["recommendations"] if rec["symbol"] == "NVDA")
        assert nvda_rec["recommended_bucket_id"] == "growth"
        assert nvda_rec["is_changed"] is True
        assert "Core Growth" in nvda_rec["reason"]

        cash_rec = next(rec for rec in data["recommendations"] if rec["symbol"] == "CASH_THB")
        assert cash_rec["recommended_bucket_id"] == "reserve"
        assert cash_rec["is_changed"] is True


def test_recommend_holding_buckets_llm_failure(authed_client, isolated_ai_portfolio):
    with patch(
        "core.llm_factory.invoke_structured_llm",
        side_effect=Exception("API Rate limit exceeded"),
    ):
        r = authed_client.post("/api/portfolio/actual/holdings/ai-recommend-buckets?portfolio_id=default")
        assert r.status_code == 503
        assert "ระบบ AI แนะนำกลุ่มกลยุทธ์ไม่พร้อมใช้งาน" in r.json()["detail"]


def _state(holdings):
    from tools.portfolio.domain.models import AllocationTarget, Holding, PortfolioState

    return PortfolioState(
        last_updated="2026-12-23",
        holdings=[Holding(units=1, **h) for h in holdings],
        allocation_targets=[
            AllocationTarget(bucket_id="reserve", name="Reserve", target_percent=30.0, color="#10B981"),
            AllocationTarget(bucket_id="growth", name="Growth", target_percent=70.0, color="#3B82F6"),
        ],
    )


def _sent_json(llm):
    import json
    import re

    prompt = "\n".join(llm.call_args.kwargs["prompt_lines"])
    buckets, holdings = (json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", prompt, re.S))
    return {b["bucket_id"]: b for b in buckets}, {h["symbol"]: h for h in holdings}


def test_ai_is_told_real_weights_and_what_a_fund_pays():
    from core.portfolio.fund_performance_models import FundFacts
    from tools.portfolio.ports.thai_fund_port import FundConstituentsData
    from tools.portfolio.services.bucket_ai_service import recommend_holding_buckets

    funds = MagicMock()
    funds.fetch_constituents.side_effect = lambda s: FundConstituentsData(
        fund_id="F1", symbol=s, as_of_date="2026-10-30", master_fund_name="World High Dividend (Acc)"
    ) if s == "HIDIV" else None
    funds.fetch_fund_facts.return_value = FundFacts(dividend_policy="NON_PAYING", category="หุ้นทั่วโลก", risk_level=6)
    state = _state([
        {"symbol": "HIDIV", "asset_type": "Fund", "market_value_thb": 100.0, "bucket_id": "growth"},
        {"symbol": "MYSTERY", "asset_type": "Fund", "market_value_thb": 100.0, "bucket_id": "growth"},
        {"symbol": "V", "asset_type": "Stock", "market_value_thb": 200.0, "bucket_id": "reserve", "dividend_yield": 0.74},
    ])
    with patch("core.llm_factory.invoke_structured_llm", return_value=HoldingBucketRecommendationLLMResult()) as llm:
        recommend_holding_buckets(state, fund_provider=funds)

    buckets, holdings = _sent_json(llm)
    assert buckets["growth"]["current_percent"] == 50.0
    assert holdings["HIDIV"]["fund"]["pays_dividend"] is False
    assert holdings["HIDIV"]["fund"]["master_fund"] == "World High Dividend (Acc)"
    assert holdings["HIDIV"]["bucket_weight_if_placed_percent"] == {"reserve": 75.0, "growth": 50.0}
    assert holdings["MYSTERY"]["fund"] is None
    assert holdings["V"]["dividend_yield_percent"] == 0.74
    funds.fetch_fund_facts.assert_called_once_with("F1")


def test_fund_lookup_failure_does_not_stop_the_analysis():
    from tools.portfolio.services.bucket_ai_service import recommend_holding_buckets

    funds = MagicMock()
    funds.fetch_constituents.side_effect = RuntimeError("provider down")
    state = _state([{"symbol": "HIDIV", "asset_type": "Fund", "market_value_thb": 100.0, "bucket_id": "growth"}])
    with patch("core.llm_factory.invoke_structured_llm", return_value=HoldingBucketRecommendationLLMResult()) as llm:
        recommend_holding_buckets(state, fund_provider=funds)
    assert _sent_json(llm)[1]["HIDIV"]["fund"] is None


def test_holdings_the_ai_skips_stay_put_and_are_flagged():
    from tools.portfolio.services.bucket_ai_service import recommend_holding_buckets

    state = _state([
        {"symbol": "A", "asset_type": "Stock", "market_value_thb": 100.0, "bucket_id": "growth"},
        {"symbol": "B", "asset_type": "Stock", "market_value_thb": 300.0, "bucket_id": None},
        {"symbol": "C", "asset_type": "Stock", "market_value_thb": 0.0, "bucket_id": "growth"},
    ])
    answer = HoldingBucketRecommendationLLMResult(recommendations=[
        HoldingRecommendationLLMItem(symbol="C", recommended_bucket_id="made_up", reason="x"),
    ])
    with patch("core.llm_factory.invoke_structured_llm", return_value=answer):
        result = recommend_holding_buckets(state)
    assert [(r.symbol, r.recommended_bucket_id, r.is_changed, r.is_evaluated) for r in result.recommendations] == [
        ("A", "growth", False, False), ("B", None, False, False), ("C", "growth", False, False),
    ]
    assert [r.weight_percent for r in result.recommendations] == [25.0, 75.0, 0.0]
    assert result.total_mismatched == 0
    assert result.summary == "AI ประเมินแล้ว 0 จาก 3 รายการ ไม่มีรายการที่แนะนำให้ย้าย"
