"""Unit tests for Equity Narrative Verifier in validators/equity_verifier.py."""
import json

import pytest

from agents.equity_synthesizer import invoke_equity_synthesizer
from core.equity_analytics.narrative_check import NarrativeMismatchError
from schemas.micro_quant_schemas import EquityNarrativeOutput
from validators.equity_verifier import EquityVerificationResult, invoke_equity_with_verifier
from unittest.mock import MagicMock

from application.equity.refresh_workflow import sanitize_quant_payload_for_llm


def _sent(**figures):
    """The object the AI really gets: the flags and the scorecard sit at the top, not under a heading."""
    return sanitize_quant_payload_for_llm({"ticker": "ZZTEST", "market": "US", **figures})


def _model(*answers):
    model = MagicMock()
    model.with_structured_output.return_value.invoke.side_effect = list(answers)
    return model


THE_REST = " ส่วนที่เหลือของบทวิเคราะห์" * 50


def _text(sentence, rest=THE_REST):
    return EquityNarrativeOutput(
        narrative_analysis=f"บริษัทสมมติมีรายได้เติบโตดี {sentence}{rest}", base_case_summary="ถือรอดูงบไตรมาสถัดไป"
    )


INDEBTED = {"reverse_dcf_result": {"net_cash_debt": -69_420_000_000.0}}
WRONG = "บริษัทมีสถานะ Net Cash ที่แข็งแกร่ง"
RIGHT = "บริษัทมี Net Debt 69.42 พันล้านดอลลาร์"


def test_equity_verifier_detects_empty_content():
    narrative = EquityNarrativeOutput(
        narrative_analysis="Short",
        base_case_summary="",
    )
    result = EquityVerificationResult.from_narrative(narrative, {})
    assert result.should_retry is True
    assert any("สั้นเกินไป" in issue for issue in result.issues)


def test_equity_verifier_detects_dcf_contradiction_when_dcf_is_unavailable():
    narrative = EquityNarrativeOutput(
        narrative_analysis="บริษัทมีคุณภาพดีมาก เป้าหมายราคาตาม DCF อยู่ที่ 150 บาทต่อหุ้น",
        base_case_summary="ประเมินมูลค่าด้วย DCF ได้ 150 บาท",
    )
    quant_data = _sent(data_quality_flags=["negative_fcf_dcf_unavailable:dcf"])
    result = EquityVerificationResult.from_narrative(narrative, quant_data)
    assert result.should_retry is True
    assert any("คำนวณ DCF ไม่ได้" in issue for issue in result.blocking_issues)


def test_equity_verifier_detects_action_stance_contradiction():
    narrative = EquityNarrativeOutput(
        narrative_analysis="แนะนำซื้ออย่างยิ่งและเข้าสะสมเต็มที่สำหรับหุ้นตัวนี้",
        base_case_summary="Strong Buy ซื้อเต็มพอร์ต",
    )
    quant_data = _sent(deterministic_scorecard={"action_stance": "HOLD_WAIT"})
    result = EquityVerificationResult.from_narrative(narrative, quant_data)
    assert result.should_retry is True
    assert any("ชวนซื้อเต็มที่" in issue for issue in result.blocking_issues)


def test_equity_verifier_passes_valid_narrative():
    narrative = EquityNarrativeOutput(
        narrative_analysis="Apple Inc. มีกระแสเงินสดที่แข็งแกร่งอย่างต่อเนื่องจากกลุ่ม Services แม้ Valuation อยู่ในระดับพรีเมียม" + THE_REST,
        base_case_summary="ราคาเหมาะสมอยู่ที่ $220 ประเมินด้วย Multiple P/E",
    )
    quant_data = _sent(
        data_quality_flags=["hardcoded_us_risk_free:dcf"],
        deterministic_scorecard={"action_stance": "ACCUMULATE_ON_DIP"},
    )
    result = EquityVerificationResult.from_narrative(narrative, quant_data)
    assert result.should_retry is False
    assert len(result.issues) == 0


def test_invoke_equity_with_verifier_records_clean_telemetry():
    narrative = EquityNarrativeOutput(
        narrative_analysis="Microsoft Corporation มีการเติบโตอย่างแข็งแกร่งของ Azure Cloud และ AI Copilot" + THE_REST,
        base_case_summary="ราคาเหมาะสมอยู่ที่ $450 ประเมินด้วย Multiple EV/EBITDA",
    )
    mock_model = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = narrative
    mock_model.with_structured_output.return_value = mock_structured

    out, quality = invoke_equity_with_verifier(
        model=mock_model,
        messages=[{"role": "user", "content": "Analyze MSFT"}],
        quant_data={"ticker": "MSFT"},
        max_retries=1,
    )
    assert quality.should_retry is False
    assert len(quality.issues) == 0



def test_saying_a_dcf_is_impossible_is_not_a_contradiction():
    said = _text("จึงไม่สามารถประเมินมูลค่าด้วย DCF ได้")
    assert EquityVerificationResult.from_narrative(
        said, _sent(data_quality_flags=["negative_fcf_dcf_unavailable:dcf"])
    ).issues == []


def test_a_contradiction_is_written_again_with_the_reason_and_the_first_text():
    model = _model(_text(WRONG), _text(RIGHT))
    out, quality = invoke_equity_with_verifier(model, [{"role": "user", "content": "ZZTEST"}], _sent(**INDEBTED))
    assert RIGHT in out.narrative_analysis and not quality.blocking_issues
    second = model.with_structured_output.return_value.invoke.call_args_list[1].args[0][-1]["content"]
    assert "หนี้สุทธิ 69.42 พันล้าน" in second and WRONG in second


def test_a_text_that_agrees_costs_one_call():
    model = _model(_text(RIGHT))
    invoke_equity_with_verifier(model, [{"role": "user", "content": "ZZTEST"}], _sent(**INDEBTED))
    assert model.with_structured_output.return_value.invoke.call_count == 1


def test_a_second_text_that_is_still_wrong_is_not_handed_out():
    model = _model(_text(WRONG), _text(WRONG))
    with pytest.raises(NarrativeMismatchError) as caught:
        invoke_equity_synthesizer(model, json.dumps(_sent(**INDEBTED)), "{}")
    assert model.with_structured_output.return_value.invoke.call_count == 2
    assert "หนี้สุทธิ 69.42 พันล้าน" in caught.value.reasons[0]


def test_a_text_that_stops_after_the_first_part_is_written_again_but_never_hidden():
    short, whole = _text(RIGHT, rest=""), _text(RIGHT)
    assert invoke_equity_synthesizer(_model(short, whole), json.dumps(_sent(**INDEBTED)), "{}") == whole
    model = _model(short, short)
    assert invoke_equity_synthesizer(model, json.dumps(_sent(**INDEBTED)), "{}") == short
    assert "ครบทั้ง 5 ส่วน" in model.with_structured_output.return_value.invoke.call_args_list[1].args[0][-1]["content"]


def test_an_amount_from_the_news_is_known_to_the_checker():
    news = json.dumps({"news_context": "ZZTEST won an order worth 3.75 billion"})
    said = _text("ได้คำสั่งซื้อใหม่ 3.75 พันล้านดอลลาร์")
    model = _model(said)
    assert invoke_equity_synthesizer(model, json.dumps(_sent(**INDEBTED)), news) == said


def test_an_english_text_is_written_again_but_never_hidden():
    english = EquityNarrativeOutput(
        narrative_analysis="This made-up company keeps growing at a healthy pace.", base_case_summary="Hold and wait for the next report.",
    )
    model = _model(english, english)
    narrative, quality = invoke_equity_with_verifier(model, [{"role": "user", "content": "x"}], _sent())
    assert narrative is english and quality.issues and not quality.blocking_issues
    assert model.with_structured_output.return_value.invoke.call_count == 2


def test_a_figure_the_writer_was_told_is_not_called_unknown():
    figures = {"raw_analysis_price": 120.0, "reverse_dcf_result": {"mos_entry_price_today": 76.97}}
    for said, known in (("55.9%", True), ("61.3%", False)):
        text = EquityNarrativeOutput(narrative_analysis=f"ราคาตอนนี้สูงกว่าจุดซื้อที่ปลอดภัยถึง {said}", base_case_summary="ถือหรือรอดูจังหวะ")
        found = EquityVerificationResult.from_narrative(text, figures, "ข้อมูลที่ส่งให้ AI").blocking_issues
        assert (found == []) is known, found
