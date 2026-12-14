"""Unit tests for LlmInvestorEssenceAdapter handling Gemini list content blocks & JSON extraction."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from application.investor_essence.errors import ValidationFailedError
from core.financial_parsers import extract_json_block
from tools.investor_essence.adapters.llm_adapter import LlmInvestorEssenceAdapter


class _StubChatModel:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, messages):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return SimpleNamespace(content=self._responses[idx])


def test_generate_axis_handles_gemini_list_content_and_percent_suffix():
    payload = {
        "basic_policy": "ลงทุนระยะยาว 22 ปี เป้าหมาย 10,000,000 บาท",
        "risk_limits": {
            "mdd_max_annual": {
                "field_id": "mdd_max_annual",
                "value": "18.00%",
                "unit": "percent",
                "calculation_basis": "annual_nav_drawdown",
                "origin": "ai_proposal",
            },
            "max_loss_per_trade": {
                "field_id": "max_loss_per_trade",
                "value": 2,
                "unit": "percent",
                "calculation_basis": "portfolio_nav_at_entry",
                "origin": "ai_proposal",
            },
        },
        "invest_targets": ["กองทุนดัชนีหุ้นโลก"],
        "exclude_targets": ["อนุพันธ์ TFEX"],
        "primary_methods": ["DCA รายเดือน"],
        "secondary_methods": ["Rebalance ทุก 6 เดือน"],
        "investment_horizon": "22 ปี",
        "rebalance_frequency": "ทุก 6 เดือน",
        "allocation_basis": "asset_class",
        "allocation_rows": [
            {
                "allocation_id": "cat_1",
                "category_name": "หุ้นโลก",
                "target_percent": "90%",
                "role_description": "เติบโตระยะยาว",
            },
            {
                "allocation_id": "cat_gold",
                "category_name": "ทองคำ (Gold)",
                "target_percent": 10,
                "role_description": "ป้องกันเงินเฟ้อ",
            },
        ],
        "role_models": ["John Bogle"],
        "non_actions": ["ข้อ 1", "ข้อ 2", "ข้อ 3"],
    }
    gemini_blocks = [
        {"type": "thinking", "thinking": '{"decoy": "ignore thinking braces"}'},
        {"type": "text", "text": f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"},
    ]
    stub_llm = _StubChatModel([gemini_blocks])
    adapter = LlmInvestorEssenceAdapter(llm=stub_llm)

    with patch("tools.investor_essence.adapters.llm_adapter._read_prompt", return_value="prompt"):
        proposal = adapter.generate_axis(
            accepted_claims=[{"claim_id": "c1", "text": "ลงทุนระยะยาว"}],
            financial_context={"horizon_years": "22"},
            prompt_version="1.0",
            goals=[],
        )

    assert stub_llm.calls == 1
    assert proposal.risk_limits["mdd_max_annual"].value == "18.00"
    assert proposal.risk_limits["max_loss_per_trade"].value == "2"
    assert len(proposal.allocation_rows) == 2
    assert proposal.allocation_rows[0].target_percent == "90"
    assert proposal.allocation_rows[1].target_percent == "10"


def test_invoke_and_parse_retries_malformed_list_content_and_raises_validation_error():
    bad_blocks = [
        {"type": "thinking", "thinking": "considering options"},
        {"type": "text", "text": "not valid json at all"},
    ]
    stub_llm = _StubChatModel([bad_blocks, bad_blocks, bad_blocks])
    adapter = LlmInvestorEssenceAdapter(llm=stub_llm)

    with patch("tools.investor_essence.adapters.llm_adapter._read_prompt", return_value="prompt"):
        with pytest.raises(ValidationFailedError, match="could not be parsed as JSON"):
            adapter.generate_summary(
                evidence=SimpleNamespace(session_id="s1", qa_pairs=[], context_hash="h1"),
                prompt_version="1.0",
            )

    assert stub_llm.calls == 3


def test_extract_json_block_accepts_list_content_and_ignores_thinking_blocks():
    blocks = [
        {"type": "thinking", "thinking": '{"wrong": 1}'},
        {"type": "text", "text": 'คำตอบคือ ```json\n{"ok": true, "weight": 10}\n```'},
    ]
    parsed = extract_json_block(blocks)
    assert parsed == {"ok": True, "weight": 10}
