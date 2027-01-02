"""All checks of the text at once, on sentences that were once right or once wrong. The company is made up.

A new check has to leave every right sentence alone: one that did not made the AI write two right texts again.
Put a sentence here whenever a check was wrong about it, or missed it.
"""
import pytest

from application.equity.refresh_workflow import sanitize_quant_payload_for_llm
from core.equity_analytics.narrative_check import find_remarks
from schemas.micro_quant_schemas import EquityNarrativeOutput
from scripts.check_ai_writing import problems_of
from validators.equity_verifier import EquityVerificationResult

COMPANY = {
    "ticker": "EXMP", "market": "US", "evaluated_at": "2026-12-18T00:00:00+00:00", "pe_ratio": 18.4, "roic_pct": 22.01,
    "net_debt_ebitda": 1.84, "raw_analysis_price": 120.0, "dividend_yield_pct": 3.4, "piotroski_breakdown": {"f_score": 6},
    "sector_kpis": {"kpis": [{"name": "Return on Equity (ROE %)", "value": 13.5, "unit": "%"}]},
    "reverse_dcf_result": {
        "net_cash_debt": -8_872_000_000.0, "valuation_verdict": "overvalued", "current_stock_price": 120.0,
        "intrinsic_value_today": 90.55, "mos_entry_price_today": 76.97, "target_price_12m": 97.32, "upside_12m_pct": -18.9, "effective_wacc_pct": 8.31,
        "interest_coverage_ratio": 12.5, "company_archetype": "general",
        "sensitivity_summary": {
            "min_target_price": 80.0, "max_target_price": 118.0, "min_upside_pct": -33.3, "max_upside_pct": -1.7,
            "growth_delta_per_1pct": 2.71, "margin_delta_per_1pct": 3.45, "macro_yield_shock_100bps_delta": -9.35,
        },
    },
    "tactical_setup": {
        "current_price": 120.0, "pullback_entry_status": "between_zone_and_target", "buy_zone_min": 104.0, "buy_zone_max": 111.5,
        "key_support_level": 108.25, "invalidation_stop_loss": 101.4, "key_resistance_level": 131.75, "sma_50": 117.3, "sma_200": 125.6,
    },
    "insider_conviction": {
        "data_status": "available", "open_market_p_count_90d": 0, "open_market_s_count_90d": 19, "rule_10b5_1_s_count_90d": 19,
        "unflagged_s_count_90d": 0, "unflagged_s_value_usd": 0.0,
    },
    "deterministic_scorecard": {"action_stance": "HOLD_WAIT"},
}
SENT = sanitize_quant_payload_for_llm(COMPANY)
THE_REST = " ส่วนที่เหลือของบทวิเคราะห์อธิบายธุรกิจและความเสี่ยง" * 40

RIGHT = [
    "มูลค่าวันนี้อยู่ที่ 90.55 ดอลลาร์ และ Upside 12 เดือนที่ -18.9% เทียบกับราคาเป้าหมาย 97.32 ดอลลาร์",
    "มูลค่าที่เหมาะสมวันนี้คือ 90.55 ดอลลาร์ ขณะที่ราคาเป้าหมาย 12 เดือนคือ 97.32 ดอลลาร์ คิดเป็น Upside -18.9%",
    "อัตรากำไรที่เปลี่ยนไป 1% ทำให้มูลค่าเปลี่ยน 3.45 ดอลลาร์ต่อหุ้น",
    "แม้กำไรต่อหุ้นยังโต แต่มูลค่าจะเปลี่ยน 3.45 ดอลลาร์ต่อหุ้นเมื่ออัตรากำไรเปลี่ยน 1%",
    "หาก Yield ขยับขึ้น 1% มูลค่าจะลดลง 9.35 ดอลลาร์ต่อหุ้น",
    "มีหนี้สุทธิ 8.87 พันล้านดอลลาร์ หรือ 1.84 เท่าของ EBITDA",
    "คนในบริษัทขายหุ้น 19 รายการ ทั้งหมดเป็นการขายตามแผนที่ตั้งไว้ล่วงหน้า",
    "กำไรต่อดอกเบี้ยจ่ายอยู่ที่ 12.5 เท่า และ ROE อยู่ที่ 13.5%",
    "ธุรกิจขึ้นลงตามวัฏจักรเศรษฐกิจ จึงควรถือหรือรอราคาที่ดีกว่านี้",
    "แม้จะยังไม่ถึงเกณฑ์ 15% แต่ราคาตลาดปัจจุบันยังสูงกว่าจุดซื้อที่เผื่อความปลอดภัยไว้ 15% ที่ 76.97 ดอลลาร์",
    "มูลค่าที่แท้จริงอยู่ที่ 90.55 ดอลลาร์ ซึ่งต่ำกว่าราคาตลาดปัจจุบันที่ 120.00 ดอลลาร์",
    "สมมติฐานการลงทุนจะล้มเหลวหากราคาหุ้นปิดรายสัปดาห์ต่ำกว่า 101.40 ดอลลาร์",
    "ราคาปัจจุบันสูงกว่าเส้นค่าเฉลี่ย 50 วัน แต่ยังต่ำกว่าเส้นค่าเฉลี่ย 200 วัน",
    "ราคาปัจจุบันต่ำกว่าแนวต้านที่ 131.75 ดอลลาร์ และยังไม่เข้าสู่ Tactical Buy Zone",
    "ควรรอให้ราคาลงมาอยู่ในโซนเข้าซื้อก่อน",
]
WRONG = [
    ("มูลค่าวันนี้ 90.55 ดอลลาร์ คิดเป็น Upside -18.9% ใน 12 เดือน", "97.32"),
    ("อัตรากำไรที่เปลี่ยนไป 1% ทำให้มูลค่าเปลี่ยน 3.45%", "จำนวนเงินต่อหุ้น"),
    ("บริษัทมีสถานะเงินสดสุทธิที่แข็งแกร่ง", "หนี้สุทธิ"),
    ("ในช่วง 90 วันที่ผ่านมาไม่มีการซื้อขายของคนในบริษัท", "19"),
    ("บริษัทนี้เป็นหุ้นวัฏจักร กำไรตอนนี้สูงกว่าค่าเฉลี่ย", "ระบบไม่มีข้อมูลนั้น"),
    ("หุ้นนี้ราคาต่ำกว่ามูลค่าที่แท้จริงจึงเป็น Undervalued", "overvalued"),
    ("ROE ของบริษัทเทียบกับค่าเฉลี่ยของกลุ่มธนาคารที่ 13.5%", "13.5"),
    ("กำไรต่อหุ้นจะเปลี่ยนแปลง 3.45 ดอลลาร์ต่อทุกๆ 1% ของอัตรากำไรที่เปลี่ยนไป", "ไม่ใช่กำไรต่อหุ้น"),
    ("EPS จะลดลง 9.35 ดอลลาร์เมื่อ Yield ขึ้น 1%", "ไม่ใช่กำไรต่อหุ้น"),
    ("แม้จะยังไม่ถึงเกณฑ์ 15% แต่ราคาตลาดปัจจุบันยังคงต่ำกว่าจุดซื้อที่เผื่อความปลอดภัยไว้ 15% ที่ 76.97 ดอลลาร์", "เขียนกลับข้าง"),
    ("แม้ราคาตลาดปัจจุบันจะต่ำกว่าจุดซื้อที่เผื่อความปลอดภัยไว้ แต่ควรรอ", "เขียนกลับข้าง"),
    ("มูลค่าที่แท้จริงอยู่ที่ 90.55 ดอลลาร์ ซึ่งสูงกว่าราคาตลาดปัจจุบันที่ 120.00 ดอลลาร์", "เขียนกลับข้าง"),
    ("ราคาปัจจุบันที่ 120.00 ดอลลาร์ สูงกว่าแนวต้านที่ 131.75 ดอลลาร์", "เขียนกลับข้าง"),
    ("ราคาปัจจุบันต่ำกว่าเส้นค่าเฉลี่ย 50 วันและ 200 วัน", "117.30"),
    ("ราคาปัจจุบันอยู่ในโซนเข้าซื้อ (Buy Zone) ตามเกณฑ์", "ไม่ได้อยู่ใน"),
    ("Upside 12 เดือนอยู่ที่ประมาณ -32.73% เมื่อเทียบกับราคาเป้าหมายที่ 97.32 ดอลลาร์", "ไม่ใช่ 32.73%"),
]


def _issues(sentence):
    text = EquityNarrativeOutput(narrative_analysis=sentence + THE_REST, base_case_summary="ถือหรือรอราคาที่ดีกว่านี้ก่อน")
    return EquityVerificationResult.from_narrative(text, SENT).issues + find_remarks(f"{sentence}\n{text.base_case_summary}", SENT)


@pytest.mark.parametrize("sentence", RIGHT)
def test_a_right_sentence_passes_every_check(sentence):
    assert _issues(sentence) == []


@pytest.mark.parametrize("sentence, said", WRONG)
def test_a_wrong_sentence_is_caught(sentence, said):
    assert any(said.lower() in issue.lower() for issue in _issues(sentence)), _issues(sentence)


def test_saved_analyses_are_checked_without_an_ai():
    saved = {"quant_signals": COMPANY, "narrative_status": "available", "base_case_summary": "ถือหรือรอราคาที่ดีกว่านี้ก่อน"}
    assert list(problems_of({**saved, "narrative_analysis": RIGHT[0] + THE_REST})) == []
    assert "หนี้สุทธิ" in next(problems_of({**saved, "narrative_analysis": WRONG[2][0] + THE_REST}))
    broken = {**COMPANY, "dcf_result": None, "interest_coverage": 3e9}
    assert list(problems_of({"quant_signals": broken, "narrative_status": "unavailable"})) == ["ข้อมูล: interest_coverage เป็นไปไม่ได้"]
