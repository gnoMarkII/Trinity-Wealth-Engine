"""The text about a stock against the figures it was written from. Every company here is made up."""
import pytest

from application.equity.refresh_workflow import sanitize_quant_payload_for_llm
from core.equity_analytics.narrative_check import MISMATCH_CODE, find_mismatches, find_weak_points, hidden_narrative, without_system_words

FIGURES = {
    "roic_pct": 22.01,
    "net_debt_ebitda": 1.84,
    "piotroski_breakdown": {"f_score": 6},
    "raw_analysis_price": 120.0,
    "reverse_dcf_result": {
        "net_debt": 8_872_000_000.0,
        "valuation_verdict": "overvalued",
        "current_stock_price": 120.0,
        "intrinsic_value_today": 90.55,
        "target_price_12m": 97.32,
        "upside_12m_pct": -18.9,
        "effective_wacc_pct": 8.31,
        "market_implied_growth_pct": 27.2,
    },
    "deterministic_scorecard": {"action_stance": "HOLD_WAIT"},
}


def _with(**reverse):
    return {**FIGURES, "reverse_dcf_result": {**FIGURES["reverse_dcf_result"], **reverse}}


CASH_RICH = _with(net_debt=None, net_cash=4_238_500_000.0)


@pytest.mark.parametrize(
    "text",
    [
        "ROIC สูงถึง 22.01% ซึ่งสูงกว่า WACC (8.31%) อย่างมีนัยสำคัญ และ F-Score ที่ 6/9",
        "F-Score อยู่ที่ 6 ซึ่งแข็งแรง และ ROIC ราว 22%",
        "มีหนี้สุทธิ (Net Debt) 8.87 พันล้านดอลลาร์ หรือ Net Debt/EBITDA เพียง 1.84 เท่า",
        "ราคาหุ้นปัจจุบันที่ 120.00 ดอลลาร์ สูงกว่ามูลค่าที่เหมาะสม (Intrinsic Value) ที่ 90.55 ดอลลาร์",
        "หุ้นอยู่ในระดับ Overvalued โดยมี Upside 12 เดือนติดลบ (-18.9%)",
        "ราคาเป้าหมาย 12 เดือนที่ 97.32 ดอลลาร์ และ Implied Growth 27.2%",
        "โมเดล Generic DCF กลับมองว่า Undervalued ซึ่งสวนทางกับผลหลัก",
        "ราคายังไม่ต่ำกว่ามูลค่าที่แท้จริง และรอให้ราคาต่ำกว่ามูลค่าพื้นฐาน",
        "นักวิเคราะห์ส่วนใหญ่ให้ Strong Buy",
        "กระแสเงินสดสุทธิจากการดำเนินงานเป็นบวก และ Net cash flow ดีขึ้น",
        "บริษัทไม่มี Net Cash เหลือแล้ว",
        "บทบาทของสถานะสุทธิ (Net Cash หรือ Net Debt) ต่อมูลค่าหุ้น",
        "ROIC ต่ำกว่า 15% จะทำให้สมมติฐานล้มเหลว",
        "ใช้ชิปรุ่น 7.5 และแผน 3.2 ของบริษัท",
    ],
)
def test_texts_that_agree_are_left_alone(text):
    assert find_mismatches(text, FIGURES) == []


@pytest.mark.parametrize(
    ("text", "figures", "expected"),
    [
        ("บริษัทมีสถานะ Net Cash ที่แข็งแกร่ง", FIGURES, "หนี้สุทธิ 8.87 พันล้าน"),
        ("มีเงินสดสุทธิเป็นเกราะป้องกัน", FIGURES, "หนี้สุทธิ 8.87 พันล้าน"),
        ("บริษัทมีหนี้สุทธิสูง", CASH_RICH, "เงินสดสุทธิ 4.24 พันล้าน"),
        ("มี Net Debt 9.87 พันล้านดอลลาร์", FIGURES, "ตัวเลขของระบบคือ 8.87 พันล้าน"),
        ("ราคาหุ้นอยู่ในระดับ Undervalued", FIGURES, "Overvalued"),
        ("ราคาต่ำกว่ามูลค่าที่แท้จริง", _with(valuation_verdict="fairly_valued"), "ราคา 120.00 สูงกว่ามูลค่าที่คำนวณได้ 90.55"),
        ("ROIC สูงถึง 32.01%", FIGURES, "ตัวเลขของระบบคือ 22.01%"),
        ("F-Score ที่ 8/9", FIGURES, "ตัวเลขของระบบคือ 6/9"),
        ("มูลค่าที่แท้จริง (Intrinsic Value) ที่ 97.32 ดอลลาร์", FIGURES, "ตัวเลขของระบบคือ 90.55"),
        ("มี Upside 18.9% จากราคานี้", FIGURES, "-18.9%"),
        ("ตั้งเป้ารายได้ 5.55 พันล้านดอลลาร์", FIGURES, "ไม่มีอยู่ในข้อมูลที่ส่งให้ AI"),
        ("แนะนำซื้ออย่างยิ่งที่ราคานี้", FIGURES, "HOLD_WAIT"),
    ],
)
def test_a_contradiction_is_named_with_the_right_figure(text, figures, expected):
    found = find_mismatches(text, figures)
    assert found and any(expected in reason for reason in found)


def test_a_minus_sign_turns_net_debt_into_cash():
    assert find_mismatches("Net Debt ติดลบ คือมีเงินสดมากกว่าหนี้", CASH_RICH) == []


def test_a_hint_for_the_portfolio_also_forbids_a_hard_buy():
    figures = {
        "deterministic_scorecard": {"action_stance": "ACCUMULATE_ON_DIP"},
        "portfolio_context": {"position_action_hint": "TRIM_OVERWEIGHT"},
    }
    assert "TRIM_OVERWEIGHT" in find_mismatches("Strong Buy", figures)[0]


def test_an_amount_found_in_the_sources_is_known_whatever_its_unit():
    text = "ได้สัญญามูลค่า 1.25 แสนล้านบาท"
    assert find_mismatches(text, FIGURES)
    assert find_mismatches(text, FIGURES, "a contract worth 125 billion baht") == []


def test_without_figures_nothing_can_be_compared():
    assert find_mismatches("มี Net Cash 5.55 พันล้านดอลลาร์", {}) == []


def test_the_hidden_text_says_why_and_that_the_figures_still_hold():
    analysis, summary = hidden_narrative(MISMATCH_CODE, ["ข้อความเขียน ROIC ผิด"])
    assert "ROIC ผิด" in analysis and "ใช้ได้ตามปกติ" in summary
    assert "LLM_TIMEOUT" in hidden_narrative("LLM_TIMEOUT")[0]


SELLERS = {**FIGURES, "insider_conviction": {
    "open_market_p_count_90d": 0, "open_market_s_count_90d": 7, "rule_10b5_1_s_count_90d": 7, "unflagged_s_count_90d": 0,
}}


@pytest.mark.parametrize("text", [
    "สถานะ Insider เป็นกลาง โดยไม่มีการซื้อขายจาก C-Suite ในช่วง 90 วันที่ผ่านมา",
    "ผู้บริหารไม่มีการขายหุ้นในช่วงนี้",
    "ไม่พบรายการซื้อหรือขายจากผู้บริหาร",
    "There were no insider transactions in the last 90 days",
])
def test_sales_under_a_plan_are_sales(text):
    assert find_mismatches(text, SELLERS) == [
        "ข้อความเขียนว่าคนในบริษัทไม่มีการขายหุ้น แต่ใน 90 วันมีการขาย 7 รายการ โดย 7 รายการเป็นการขายตามแผนที่ตั้งไว้ล่วงหน้า"
    ]
    assert find_mismatches(text, {**SELLERS, "insider_conviction": {"open_market_s_count_90d": 0}}) == []
    assert find_mismatches(text, FIGURES) == []


@pytest.mark.parametrize("text", [
    "ผู้บริหารไม่มีการซื้อหุ้นในตลาด แต่มีการขายตามแผน 7 รายการ",
    "คนในบริษัทไม่มีการขายนอกแผนที่ตั้งไว้",
    "ผู้บริหารขายหุ้น 7 รายการ ทั้งหมดเป็นไปตามแผน 10b5-1",
    "สภาพคล่องดี ไม่มีวันใดที่ไม่มีการซื้อขาย",
])
def test_what_is_true_of_planned_sales_may_be_written(text):
    assert find_mismatches(text, SELLERS) == []


SOLD = {"insider_conviction": {
    "open_market_s_count_90d": 40, "rule_10b5_1_s_count_90d": 12, "unflagged_s_count_90d": 28, "unflagged_s_value_usd": 55_000_000.0,
}}


@pytest.mark.parametrize("text, said", [
    ("The company keeps growing, while insiders sold shares outside their plans.", "ภาษาไทย"),
    ("บริษัทเติบโตดีและมีกระแสเงินสดแข็งแรง", "28 รายการ รวม 55.00 ล้านดอลลาร์"),
    ("ผู้บริหารขายหุ้นรวม 40 ราย ใน 90 วัน", "40 รายการ"),
])
def test_weak_points_are_named(text, said):
    found = find_weak_points(text, SOLD)
    assert len(found) == 1 and said in found[0]


@pytest.mark.parametrize("figures, said, enough", [
    ({"operating_margin_without_one_off_gain": {"value_pct": 17.5}}, "17.5%", "งบมีกำไรครั้งเดียวรวมอยู่"),
    ({"reverse_dcf_result": {"company_archetype": "cyclical", "intrinsic_value_at_peak_margin": 212.34}}, "วัฏจักร", "เป็นหุ้นวัฏจักรที่อัตรากำไรสูงกว่าค่ากลาง"),
])
def test_what_the_system_changed_in_the_value_has_to_be_told(figures, said, enough):
    found = find_weak_points("บริษัทเติบโตดี", figures)
    assert len(found) == 1 and said in found[0]
    assert find_weak_points(f"บริษัทเติบโตดี แต่{enough}", figures) == []


def test_a_stop_that_is_broken_is_told_as_broken():
    figures = {"tactical_setup": {"pullback_entry_status": "below_stop", "invalidation_stop_loss": 100.0, "current_price": 98.0}}
    assert "ไปแล้ว" in find_weak_points("สมมติฐานจะล้มเหลวหากราคาหลุดแนวรับสำคัญที่ 100.00 ดอลลาร์", figures)[0]
    assert find_weak_points("ราคาหลุดแนวรับสำคัญที่ 100.00 ดอลลาร์ไปแล้ว", figures) == []
    figures["tactical_setup"]["pullback_entry_status"] = "in_buy_zone"
    assert find_weak_points("สมมติฐานจะล้มเหลวหากราคาหลุดแนวรับ", figures) == []


@pytest.mark.parametrize("text, said", [
    ("ระวังกับดักกำไรสูงสุด (Peak Earnings Trap)", "สูงกว่าปกติแทน"),
    ("กำไรของบริษัทอยู่ที่จุดสูงสุดแล้ว", "สูงกว่าปกติแทน"),
    ("กำไรตอนนี้อยู่ในระดับ Above Usual", "คำไทย"),
    ("ระบบพบ Values Disagree ของมูลค่า", "คำไทย"),
    ("ข้อมูลคุณภาพของหุ้นตัวนี้มีคำเตือนสำคัญคือ'missing_debt_data:debt' และstale_price ซึ่งทำให้ความเชื่อมั่นลดลง", "missing_debt_data:debt, stale_price เป็นรหัสภายใน"),
    ("ราคาเทียบกับ EV/EBITDA และ CapEx/D&A ตามแผน 10b5-1", None),
    ("ใช้ค่าความเสี่ยงประเทศแบบ Hardcoded", "คำไทย"),
    ("มีอัตราส่วนเงินกองทุนต่อสินทรัพย์เสี่ยงที่สะท้อนความมั่นคง", "ไม่มีอยู่ในข้อมูล"),
    ("อัตราส่วนเงินกองทุนต่อสินทรัพย์เสี่ยงอยู่ที่ 15.2% และไม่มีข้อมูลเงินกองทุนชั้นอื่น", None),
    ("กำไรปัจจุบันที่ 79.7% สูงกว่าค่ากลาง", "อัตรากำไรจากการดำเนินงาน"),
    ("ราคาอยู่ใน Stage 4 และหลุดแนวรับสำคัญไปแล้ว", "ยังสูงกว่าแนวรับ 95.00"),
    ("อัตรากำไรปัจจุบันที่ 79.7% สูงกว่าค่ากลาง ราคายังไม่หลุดแนวรับ และจะแย่ลงหากหลุดแนวรับแล้ว", None),
    ("หากหลุดระดับ 90.00 ดอลลาร์ จะถือว่าหลุดแนวรับสำคัญไปแล้ว", None),
    ("กำไรตอนนี้สูงกว่าปกติ กำไรเพิ่มขึ้น 12% ราคาลงจากจุดสูงสุด และยังไม่รู้ว่ากำไรถึงจุดสูงสุดหรือยัง", None),
])
def test_words_that_say_more_than_the_figures(text, said):
    figures = {
        "reverse_dcf_result": {"reported_ebit_margin_pct": 79.69},
        "tactical_setup": {"pullback_entry_status": "in_buy_zone", "current_price": 98.0, "key_support_level": 95.0, "invalidation_stop_loss": 90.0},
    }
    found = find_weak_points(text, figures)
    assert len(found) == (said is not None) and (said is None or said in found[0]), found


@pytest.mark.parametrize("text, left", [
    ("มูลค่าต่างกัน (Values Disagree) จึงยังสรุปไม่ได้", "มูลค่าต่างกัน จึงยังสรุปไม่ได้"),
    ("คำแนะนำคือ 'ถือหรือรอ' (HOLD_WAIT) ต่อไป", "คำแนะนำคือ 'ถือหรือรอ' ต่อไป"),
    ("ความเสี่ยงประเทศแบบคงที่ (Hardcoded Country Risk Premium)", "ความเสี่ยงประเทศแบบคงที่"),
    ("ส่วนเผื่อความปลอดภัย (Margin of Safety) 17% (ROE 10.9%) (Hold/Wait)", "ส่วนเผื่อความปลอดภัย (Margin of Safety) 17% (ROE 10.9%) (Hold/Wait)"),
])
def test_names_of_the_system_in_brackets_are_taken_out(text, left):
    assert without_system_words(text) == left


def test_a_figure_of_the_company_is_no_average_of_its_sector():
    figures = {"sector_kpis": {"kpis": [{"name": "ROE", "value": 13.3}, {"name": "NIM", "value": None}]}}
    assert "ของบริษัทนี้เอง" in find_weak_points("ROE ใกล้เคียงกับค่าเฉลี่ยของกลุ่มอุตสาหกรรมที่ 13.3%", figures)[0]
    assert find_weak_points("ROE 13.3% สูงกว่าค่าเฉลี่ยของกลุ่มที่ 10%", figures) == []


@pytest.mark.parametrize("text, is_wrong", [
    ("Upside 12 เดือนที่ -20.0% เมื่อเทียบกับมูลค่าพื้นฐานที่ 75.00 ดอลลาร์", True),
    ("มูลค่าพื้นฐานที่ 75.00 ดอลลาร์ คิดเป็น Upside 12 เดือนที่ -20%", True),
    ("Upside 12 เดือนที่ -20.0% เมื่อเทียบกับราคาเป้าหมายที่ 80.00 ดอลลาร์", False),
    ("มูลค่า 75.00 ดอลลาร์ และราคาเป้าหมาย 12 เดือนที่ 80.00 ดอลลาร์ ซึ่งให้ Upside -20.0%", False),
    ("Upside 12 เดือนที่ -20.0% จากราคาปัจจุบัน 100.00 ดอลลาร์ โดยมูลค่าวันนี้คือ 75.00 ดอลลาร์", False),
    ("ราคาสูงกว่ามูลค่า 25% เมื่อเทียบกับมูลค่าที่ 75.00 ดอลลาร์", False),
    ("ราคาสูงกว่ามูลค่าที่ 75.00 ดอลลาร์ อย่างมีนัยสำคัญ โดยมี Upside 12 เดือนที่ -20.0%", False),
    ("มูลค่า 75.00 ดอลลาร์ คิดเป็น Upside -20.0% เมื่อเทียบกับราคาเป้าหมาย 80.00 ดอลลาร์", False),
])
@pytest.mark.parametrize("prefix", ["", "alternative_"])
def test_the_upside_belongs_to_the_target_in_12_months(text, is_wrong, prefix):
    value = "alternative_intrinsic_value" if prefix else "intrinsic_value_today"
    valuation = {f"{prefix}upside_12m_pct": -20.0, value: 75.0, f"{prefix}target_price_12m": 80.0}
    found = find_weak_points(text, {"reverse_dcf_result": valuation})
    assert [w for w in found if "ให้แก้ให้ตรงคู่" in w] == found and bool(found) is is_wrong


@pytest.mark.parametrize("text, is_wrong", [
    ("หากอัตราผลตอบแทนพันธบัตร 10 ปีขยับขึ้น 100 bps มูลค่าหุ้นจะลดลง 7.25%", True),
    ("ทุก 1% ของอัตรากำไรส่งผลต่อมูลค่าหุ้นถึง 3.4%", True),
    ("Margin Delta 3.4 ต่อ 1% ของอัตรากำไร", False),
    ("หากพันธบัตร 10 ปีขยับขึ้น 100 bps มูลค่าหุ้นจะลดลง 7.25 ดอลลาร์", False),
    ("อัตราเงินปันผลอยู่ที่ 3.4% ต่อปี", False),
])
def test_a_change_of_the_value_is_money_and_no_percent(text, is_wrong):
    change = {"margin_delta_per_1pct": 3.4, "macro_yield_shock_100bps_delta": -7.25}
    figures = {"reverse_dcf_result": {"sensitivity_summary": change}, "dividend_yield_pct": 3.4}
    found = find_mismatches(text, figures)
    assert [w for w in found if "จำนวนเงินต่อหุ้น" in w] == found and bool(found) is is_wrong


def test_the_ai_is_told_the_unit_of_the_changes():
    sent = sanitize_quant_payload_for_llm({
        "currency": "THB", "reverse_dcf_result": {"sensitivity_summary": {"margin_delta_per_1pct": 3.4}, "beta": 1.0},
    })
    assert sent["reverse_dcf_result"]["sensitivity_summary"]["unit_of_every_delta"] == "THB per share, not %"
    assert "unit_of_every_delta" not in sent["reverse_dcf_result"]


def test_only_the_system_may_call_a_stock_cyclical():
    text = "ธนาคารนี้เป็นหุ้นวัฏจักร กำไรตอนนี้สูงกว่าค่าเฉลี่ย"
    assert "ระบบไม่มีข้อมูลนั้น" in find_weak_points(text, {"reverse_dcf_result": {"company_archetype": "general"}})[0]
    assert find_weak_points(text, {"cyclical_business": {"profit_now": "above_usual"}}) == []
    assert find_weak_points(text, {"reverse_dcf_result": {"company_archetype": "cyclical"}}) == []
    assert find_weak_points("กำไรขึ้นลงตามวัฏจักรเศรษฐกิจ", {"reverse_dcf_result": {}}) == []


def test_an_average_over_the_years_is_worked_out_again():
    years = [{"fiscal_year": f"{2024 + n}A", "capex_to_depreciation_ratio": ratio} for n, ratio in enumerate((2.1, 2.3, 2.42))]
    figures = {"reverse_dcf_result": {"historical_financials_3y": years}}
    assert find_mismatches("CapEx/D&A เฉลี่ย 3 ปีที่ 2.27x", figures) == []
    assert find_mismatches("CapEx/D&A เฉลี่ย 3 ปีที่ 2.57x", figures)
    assert find_mismatches("CapEx/D&A ปีล่าสุดที่ 2.27x", figures)


@pytest.mark.parametrize("text, figures", [
    ("ผู้บริหารขายหุ้นนอกแผน 28 รายการ มูลค่า 55 ล้านดอลลาร์ ขณะที่ ROIC ยังสูงกว่า WACC", SOLD),
    ("บริษัทเติบโตดี มีลูกค้า 40 รายในไทย", {}),
    ("บริษัทเติบโตดี", {"insider_conviction": {"unflagged_s_count_90d": 3, "unflagged_s_value_usd": 900_000.0}}),
])
def test_texts_without_weak_points(text, figures):
    assert find_weak_points(text, figures) == []


@pytest.mark.parametrize("text, wrong", [
    ("แนะนำให้เข้าซื้อโดยมีวินัยการตัดขาดทุน", True),
    ("นักลงทุนควรเข้าสะสมที่ระดับนี้", True),
    ("ยังไม่แนะนำให้เข้าซื้อในขณะนี้", False),
    ("แนะนำให้เข้าซื้อเมื่อราคาย่อลงมาถึงแนวรับ", False),
    ("ราคายังสูงกว่าจุดที่ควรเข้าซื้อ", False),
    ("แนะนำให้สะสมในกรอบราคาใกล้แนวรับ", False),
    ("แนะนำให้ถือหรือรอ แม้ราคาอยู่ในโซนเข้าซื้อ", False),
    ("นักวิเคราะห์ส่วนใหญ่แนะนำซื้อ", False),
])
def test_advice_to_buy_against_a_stance_that_waits(text, wrong):
    assert bool(find_mismatches(text, FIGURES)) is wrong
    assert find_mismatches(text, {"deterministic_scorecard": {"action_stance": "ACCUMULATE_NOW"}}) == []


@pytest.mark.parametrize("text, wrong", [
    ("ปัจจุบันบริษัทมีส่วนเผื่อความปลอดภัย (Margin of Safety) ที่ 15%", True),
    ("จุดซื้อที่มีส่วนเผื่อความปลอดภัย 15%", False),
    ("หุ้นยังไม่มีส่วนเผื่อความปลอดภัย 15%", False),
])
def test_a_margin_of_safety_needs_a_value(text, wrong):
    assert bool(find_mismatches(text, {"reverse_dcf_result": {"alternative_withheld_reason": "กำไรสูงมาก"}})) is wrong
    assert find_mismatches(text, {"reverse_dcf_result": {"alternative_intrinsic_value": 20.0}}) == []
    assert find_mismatches(text, {"reverse_dcf_result": {"current_margin_of_safety_pct": 15.0}}) == []


def test_a_bank_with_two_values_has_to_name_both():
    basis = {"values_disagree": True, "value_on_average_roe": 17.5}
    figures = {"reverse_dcf_result": {"alternative_intrinsic_value": 24.0, "bank_value_basis": basis}}
    assert "17.50" in find_weak_points("มูลค่า 24.00 ดอลลาร์ สูงกว่าราคา", figures)[0]
    assert find_weak_points("มูลค่า 24.00 ดอลลาร์ แต่กำไรเฉลี่ยให้ 17.50 ดอลลาร์", figures) == []
    basis["values_disagree"] = False
    assert find_weak_points("มูลค่า 24.00 ดอลลาร์ สูงกว่าราคา", figures) == []


@pytest.mark.parametrize("text", ["ไม่มีภาระหนี้ที่น่ากังวล", "ภาระหนี้อยู่ในระดับที่จัดการได้ดี"])
def test_debt_that_is_not_known_is_not_called_fine(text):
    assert "ไม่มีข้อมูลคุณภาพหนี้" in find_weak_points(text, {"data_quality_flags": ["missing_debt_quality_data:debt_quality"]})[0]
    assert find_weak_points(text, {"data_quality_flags": []}) == []


@pytest.mark.parametrize("profit, text, is_asked", [
    ("above_usual", "หุ้นถูกเพราะ P/E ต่ำ", True), ("below_usual", "P/E สูง", True), ("near_usual", "P/E 9 เท่า", False),
    ("above_usual", "เป็นหุ้นวัฏจักรที่กำไรสูงกว่าปกติ P/E 6.1 เท่าอาจดูถูกเกินจริง", False),
])
def test_a_cyclical_far_from_its_usual_profit_has_to_be_called_one(profit, text, is_asked):
    found = find_weak_points(text, {"cyclical_business": {"profit_now": profit, "pe_now": 6.1}})
    assert any("วัฏจักร" in point for point in found) is is_asked
