"""มิเรอร์ tools/macro/report_formatter.py::format_macro_strategy_report สำหรับ equity_intel pipeline

Python เขียนตัวเลขทั้งหมดจาก quant_signals ตรงๆ — LLM (equity_synthesizer) ไม่มีโอกาสแตะตัวเลข
ในขั้นตอนนี้เลย มีแค่ narrative_analysis/base_case_summary ที่เป็น text จาก LLM
"""
from datetime import datetime
from typing import Any, List, Optional

from core.datetime_utils import thai_day
from core.equity_analytics.bank_value_text import bank_value_lines
from schemas.micro_quant_schemas import MicroQuantOutput, QuantSignals, has_sentiment
from .core import _fmt_large
from .equity_flag_registry import EquityFlagCategory, categorize_equity_flag

_SENTIMENT_LABELS = {"bullish": "🟢 Bullish", "bearish": "🔴 Bearish", "neutral": "⚪ Neutral"}


def _fmt(value) -> str:
    return "N/A" if value is None else str(value)


DATA_QUALITY_FLAG_TRANSLATIONS: dict[str, tuple[str, str]] = {
    # dcf_valuation.py — phase B (US)
    "implied_growth_above_upper_bound:dcf": (
        "ราคาสูงเกินกว่าที่ DCF อธิบายได้",
        "แม้สมมติให้โตปีละ 60% ก็ยังได้มูลค่าต่ำกว่าราคา อัตราโตแฝงที่แสดงคือขอบบนของช่วงคำนวณ ไม่ใช่ค่าที่แก้สมการได้จริง",
    ),
    "implied_growth_below_lower_bound:dcf": (
        "ราคาต่ำกว่าที่ DCF อธิบายได้",
        "แม้สมมติให้หดตัวปีละ 20% มูลค่าก็ยังสูงกว่าราคา ตลาดอาจเห็นความเสี่ยงที่โมเดลไม่เห็น (เช่น ปัญหาฐานะการเงิน)",
    ),
    "management_credibility_penalty:scorecard": (
        "หักคะแนนผู้บริหาร: ความน่าเชื่อถือจาก earnings call ต่ำกว่า 70",
        "ผู้บริหารพลาดหรือเงียบหายจากคำสัญญาหลายข้อ จึงดึงคะแนนเสา expectations ลง (คะแนนสูงไม่บวกเพิ่ม เพราะมักสะท้อนการตั้งเป้าต่ำ)",
    ),
    "management_credibility_low_confidence:scorecard": (
        "ยังไม่ใช้คะแนนความน่าเชื่อถือของผู้บริหาร",
        "คำสัญญาที่ตัดสินผลแล้วยังน้อยกว่า 10 ข้อ หลักฐานยังไม่พอจะใช้ในคะแนน",
    ),
    "price_above_dcf_range:scorecard": (
        "คะแนน valuation: ราคาเกินช่วงที่ DCF อธิบายได้",
        "upside ที่ใช้คือมูลค่าที่ consensus growth ซึ่งยังถูกต้อง แต่อัตราโตแฝงเป็นค่าขอบ จึงไม่ควรอ่านเป็นตัวเลขแม่นยำ",
    ),
    "valuation_capped_price_below_dcf_range:scorecard": (
        "คะแนน valuation ถูกจำกัดไว้ที่ระดับกลาง",
        "ราคาต่ำกว่าที่ DCF อธิบายได้ ความถูกที่เห็นอาจเป็นกับดักมูลค่า จึงไม่ให้คะแนน valuation หนุนการซื้อ",
    ),
    "valuation_capped_values_disagree:scorecard": (
        "คะแนน valuation ถูกจำกัดไว้ที่ระดับกลาง",
        "มูลค่าจากกำไรปีล่าสุดกับกำไรเฉลี่ย 3 ปีอยู่คนละฝั่งของราคา จึงไม่ให้คะแนน valuation หนุนการซื้อหรือการขาย",
    ),
    "valuation_capped_value_far_above_price:scorecard": (
        "คะแนน valuation ถูกจำกัดไว้ที่ระดับกลาง",
        "มูลค่าที่คำนวณได้เกิน 2 เท่าของราคา มักแปลว่ามีตัวเลขบางตัวผิดปกติมากกว่าตลาดตั้งราคาผิด จึงไม่ให้คะแนน valuation หนุนการซื้อ",
    ),
    "valuation_capped_unusual_return:scorecard": (
        "คะแนน valuation ถูกจำกัดไว้ที่ระดับกลาง",
        "กำไรต่อทุนสูงผิดปกติจนประเมินมูลค่าไม่ได้ P/E ที่ต่ำและ P/BV ที่สูงก็มาจากกำไรก้อนเดียวกัน จึงไม่ให้คะแนน valuation หนุนการซื้อหรือการขาย",
    ),
    "valuation_scored_on_careful_value:scorecard": (
        "คะแนน valuation คิดจากมูลค่าตัวที่ใกล้ราคากว่า",
        "กำไรปีล่าสุดกับกำไรเฉลี่ย 3 ปีให้มูลค่าไม่เท่ากัน จึงใช้ตัวที่ใกล้ราคากว่า เพื่อไม่ให้กำไรปีเดียวดันคะแนนสูงหรือต่ำเกินไป",
    ),
    "sector_excluded_from_dcf:dcf": (
        "ไม่ใช้ DCF กับหุ้นกลุ่มนี้",
        "กระแสเงินสดของธนาคาร ประกัน และอสังหาริมทรัพย์ไม่บอกมูลค่าแบบบริษัททั่วไป จึงใช้วิธีอื่นแทนเมื่อข้อมูลพอ",
    ),
    "dupont_display_reconciliation_gap:quality": (
        "ตัวเลข DuPont ที่แสดงคูณกันแล้วไม่ตรงกับ ROE พอดี",
        "ต่างกันเพราะปัดเศษก่อนแสดงเท่านั้น ROE คำนวณจากตัวเลขเต็มในงบ",
    ),
    "dupont_unavailable:non_positive_denominator": (
        "แยก ROE แบบ DuPont ไม่ได้",
        "รายได้ สินทรัพย์ หรือส่วนของผู้ถือหุ้นเป็นศูนย์หรือติดลบ",
    ),
    "base_year_negative:net_income_growth": (
        "คิดอัตราโตของกำไรไม่ได้",
        "ปีก่อนหน้าขาดทุนหรือไม่มีกำไร การเทียบเป็นเปอร์เซ็นต์จึงไม่มีความหมาย",
    ),
    "base_year_negative:revenue_growth": (
        "คิดอัตราโตของรายได้ไม่ได้",
        "รายได้ปีก่อนหน้าเป็นศูนย์หรือติดลบ การเทียบเป็นเปอร์เซ็นต์จึงไม่มีความหมาย",
    ),
    "form4_data_unavailable:insider": (
        "ไม่มีข้อมูลการซื้อขายของผู้บริหาร",
        "แหล่งข้อมูลไม่มีรายการ Form 4 ของหุ้นนี้ จึงไม่รู้ว่าผู้บริหารซื้อหรือขาย",
    ),
    "form4_not_applicable_th_market:insider": (
        "ไม่ใช้ Form 4 กับหุ้นไทย",
        "Form 4 เป็นแบบรายงานการซื้อขายของผู้บริหารบริษัทในสหรัฐฯ",
    ),
    "missing_earnings_revision_data:earnings_momentum": (
        "ไม่มีข้อมูลการปรับประมาณการกำไร",
        "แหล่งข้อมูลไม่มีประมาณการของนักวิเคราะห์พอจะคิดคะแนนส่วนนี้",
    ),
    "missing_valuation_metrics": (
        "คิดคะแนน Value ไม่ได้",
        "ไม่มี P/E, P/BV หรือ EV/EBITDA ที่ใช้ได้",
    ),
    "insufficient_technical_data:momentum": (
        "คิดคะแนน Momentum ไม่ได้",
        "ไม่มีทั้ง RSI และ MACD มักเป็นเพราะประวัติราคาสั้นเกินไป",
    ),
    "insufficient_bars_for_tactical:tactical": (
        "หาจุดซื้อขายจากกราฟไม่ได้",
        "มีราคาย้อนหลังไม่ถึง 20 วัน",
    ),
    "capex_underinvestment_risk:dcf": (
        "เงินลงทุนต่ำกว่าค่าเสื่อม",
        "ลงทุนไม่ถึง 85% ของค่าเสื่อมราคา กระแสเงินสดวันนี้จึงอาจดูดีกว่าที่จะรักษาไว้ได้นาน",
    ),
    "invalid_rate_scale:dcf": (
        "ไม่คำนวณ DCF เพราะอัตราที่ใช้ผิดปกติ",
        "ดอกเบี้ย ERP หรืออัตราภาษีอยู่นอกช่วงที่เป็นไปได้ มักเกิดจากหน่วยผิด",
    ),
    "rate_out_of_domain:rf": ("ดอกเบี้ยพันธบัตรผิดปกติ", "อยู่นอกช่วง 0–20%"),
    "rate_out_of_domain:erp": ("ค่า ERP ผิดปกติ", "อยู่นอกช่วง -10% ถึง 20%"),
    "rate_out_of_domain:tax_rate": ("อัตราภาษีผิดปกติ", "อยู่นอกช่วง 0–60%"),
    "dupont_calculation_failed:quality": (
        "แยก ROE แบบ DuPont ไม่สำเร็จ",
        "ตัวเลขในงบมีค่าที่คำนวณต่อไม่ได้",
    ),
    "sloan_calculation_failed:quality": (
        "ตรวจกำไรเทียบเงินสด (Sloan) ไม่สำเร็จ",
        "ตัวเลขในงบมีค่าที่คำนวณต่อไม่ได้",
    ),
    "sloan_unavailable:non_positive_assets": (
        "ตรวจกำไรเทียบเงินสด (Sloan) ไม่ได้",
        "สินทรัพย์รวมในงบเป็นศูนย์หรือติดลบ",
    ),
    "unmatched_consensus_horizon:expectation_gap_unavailable": (
        "เทียบความคาดหวังของตลาดกับนักวิเคราะห์ไม่ได้",
        "ตัวเลขของสองฝั่งเป็นคนละช่วงเวลา",
    ),
    "fetch_error:earnings_momentum": (
        "ดึงข้อมูลการปรับประมาณการกำไรไม่สำเร็จ",
        "ครั้งนี้ติดต่อแหล่งข้อมูลไม่ได้ จึงไม่คิดคะแนนส่วนนี้",
    ),
    "form4_fetch_failed:insider": (
        "ดึงข้อมูลการซื้อขายของผู้บริหารไม่สำเร็จ",
        "ครั้งนี้ติดต่อแหล่งข้อมูลไม่ได้ จึงไม่รู้ว่าผู้บริหารซื้อหรือขาย",
    ),
    "ohlcv_unavailable_fallback:market_data": (
        "ใช้ราคาเสนอล่าสุดแทนราคาปิด",
        "ไม่มีราคาปิดย้อนหลังที่ใช้ได้",
    ),
    "price_history_unavailable:tactical": (
        "ดึงราคาย้อนหลังไม่สำเร็จ",
        "ครั้งนี้จึงหาจุดซื้อขายจากกราฟไม่ได้",
    ),
    "stale_ohlcv:stale_multiple_sessions": (
        "ข้อมูลราคา OHLCV ล่าช้าหลายรอบซื้อขาย",
        "ราคาปิดล่าสุดเก่ากว่า 1 วันทำการ ระบบจึงระงับสัญญาณซื้อเชิงรุกชั่วคราว",
    ),
    "country_risk_table_old:dcf": (
        "ตารางความเสี่ยงประเทศเก่าเกิน 13 เดือน",
        "Damodaran ออกตารางใหม่ทุกเดือนมกราคม ต้นทุนเงินทุนของธนาคารนอกสหรัฐฯ อาจไม่ตรงกับปัจจุบัน",
    ),
    "erp_observable_stale:dcf": (
        "ค่า ERP รายเดือนของ Damodaran เก่าเกิน 60 วัน",
        "ระบบยังไม่ได้ค่าเดือนใหม่ (หน้าเว็บอาจเปลี่ยนรูปแบบหรือดึงไม่ได้) ต้นทุนส่วนทุนจึงอาจไม่สะท้อนตลาดปัจจุบัน",
    ),
    "erp_policy_constant:dcf": (
        "ใช้ ERP สำรองที่บันทึกไว้ในโค้ด",
        "macro snapshot ยังไม่มีค่า implied ERP รายเดือนของ Damodaran (ดึงไม่ได้หรือยังไม่ได้รัน) จึงใช้ค่าล่าสุดที่บันทึกไว้ในโค้ด (ระบุวันที่ใน observable_refs)",
    ),
    "blume_adjusted_beta:dcf": (
        "ใช้ Blume-adjusted Beta ในการคิดต้นทุนส่วนทุน",
        "ปรับ Beta ดิบเข้าหาตลาด (0.67 × Beta + 0.33) เพราะ Beta จากราคาย้อนหลังมีความคลาดเคลื่อนสูง โดยเฉพาะหุ้นที่แทบไม่เคลื่อนไหวตามดัชนี",
    ),
    "sloan_not_applicable:financials": (
        "ไม่คำนวณ Sloan Accrual สำหรับธนาคาร/การเงิน",
        "กระแสเงินสดจากการดำเนินงานของธุรกิจการเงินแกว่งตามเงินกู้และเงินฝาก ค่า accrual จึงไม่มีความหมาย",
    ),
    "partial_session_bar_excluded:volume": (
        "ไม่นับแท่งราคาวันนี้ที่ตลาดยังไม่ปิด",
        "ยืนยัน volume ของ breakout ด้วยวันทำการล่าสุดที่ปิดแล้ว เพราะ volume ระหว่างวันยังไม่ครบ",
    ),
    "th_alt_valuation_disabled:dcf": (
        "ปิด P/BV และ DDM สำหรับหุ้นไทยที่ไม่ใช่ธนาคาร",
        "ต้นทุนส่วนทุนที่ได้จาก rf ไทยราว 2% ต่ำจนมูลค่าตาม P/BV และ DDM สูงเกินจริง จึงใช้ value score แทน",
    ),
    "beta_assumed_market:dcf": (
        "สมมติ Beta = 1.0",
        "ไม่มี Beta ของหุ้นตัวนี้ การประเมินแบบ P/BV หรือ DDM จึงใช้ค่าเท่าตลาด",
    ),
    "exit_multiple_unavailable:dcf": (
        "คำนวณ Exit Multiple ไม่ได้",
        "ไม่มี EBIT หรือค่าเสื่อมราคาของงวดเดียวกัน จึงไม่รายงาน EV/EBITDA ปลายทาง (เดิมประมาณจาก FCF)",
    ),
    "th_dcf_disabled:dcf": (
        "ปิด DCF สำหรับหุ้นไทยชั่วคราว",
        "rf ไทยราว 2% ทำให้ WACC ลบ g แคบมาก มูลค่าปลายทางครอบงำผลลัพธ์ จึงใช้ value score จาก P/E, P/BV, EV/EBITDA ประเมินมูลค่าแทน",
    ),
    "roic_operating_capital_reinvestment:dcf": (
        "คิดเงินลงทุนเพื่อเติบโตจาก ROIC ของเงินทุนดำเนินงาน",
        "ตัด goodwill และสินทรัพย์ไม่มีตัวตนจากการซื้อกิจการออกจากฐานเงินทุน เพราะเป็นราคาที่จ่ายไปแล้ว ไม่ใช่ทุนที่การเติบโตใหม่ต้องใช้",
    ),
    "reinvestment_cash_anchored:dcf": (
        "ปีแรกลงทุนซ้ำตามเงินสดจริงล่าสุด",
        "อัตราลงทุนซ้ำปีที่ 1 = 1 − FCF หลังหัก SBC ÷ NOPAT (TTM) แล้วค่อยๆ ปรับสู่ g/ROIC ภายในปีที่ 5",
    ),
    "ebita_margin_basis:dcf": (
        "ประมาณการด้วย margin แบบ EBITA",
        "บวกค่าตัดจำหน่ายสินทรัพย์ไม่มีตัวตนจากการซื้อกิจการกลับ เพราะเป็นค่าใช้จ่ายที่ไม่ต้องใช้ capex ทดแทน (margin ที่แสดงยังเป็น EBIT ตามงบ)",
    ),
    "amortization_addback_rejected_no_goodwill:dcf": (
        "ไม่บวกค่าตัดจำหน่ายกลับ เพราะไม่ใช่สินทรัพย์จากการซื้อกิจการ",
        "บริษัทมี goodwill น้อยกว่าค่าตัดจำหน่ายหนึ่งปี ค่าตัดจำหน่ายนี้จึงน่าจะเป็นต้นทุนดำเนินงานที่เกิดซ้ำ (เช่น ค่าตัดจำหน่ายคอนเทนต์) จึงคงใช้ margin แบบ EBIT",
    ),
    "dcf_unified_with_reverse:dcf": (
        "มูลค่า DCF ทุกตัวมาจากเครื่องคำนวณเดียวกัน",
        "Fair Value Today และกรณีเลวร้าย/ดี ใช้ประมาณการชุดเดียวกับ Reverse DCF (NOPAT หลังลงทุนซ้ำ) ตัวเลขจึงไม่ขัดกันเอง",
    ),
    "generic_fcf_growth_fallback:dcf": (
        "ใช้ DCF แบบโต FCF ตามยอดขายเป็นทางสำรอง",
        "Reverse DCF ประเมินไม่ได้ (เช่น EBIT ติดลบ) จึงคิดจาก FCF วันนี้โตตามยอดขาย ตัวเลขนี้หยาบกว่าปกติ",
    ),
    "turnaround_roic_floored_at_wacc:dcf": (
        "หุ้นฟื้นตัว: คิดเงินลงทุนเพื่อเติบโตที่ ROIC เท่ากับ WACC",
        "ROIC ปีตกต่ำทำให้ต้องลงทุนซ้ำเกือบทั้งหมดตลอดไป จึงใช้ WACC เป็นพื้น (การเติบโตไม่สร้างและไม่ทำลายมูลค่า) ราคาที่เหลือสะท้อนความหวังการฟื้นตัวที่โมเดลไม่ได้รวม",
    ),
    "reinvestment_on_regulatory_equity:dcf": (
        "ประกันสุขภาพ: คิดเงินลงทุนเพื่อเติบโตจาก ROE",
        "เบี้ยประกันที่โตขึ้นต้องกันส่วนทุนตามกฎหมาย ทุนที่การเติบโตต้องใช้จึงเป็นส่วนของผู้ถือหุ้น ไม่ใช่สินทรัพย์ดำเนินงาน",
    ),
    "regulatory_equity_roe_unavailable:dcf": (
        "ประกันสุขภาพ: ไม่มีข้อมูล ROE จึงใช้ ROIC แทน",
        "ROIC ของเงินทุนดำเนินงานอาจสูงเกินจริงสำหรับประกัน มูลค่าที่ได้อาจสูงไป",
    ),
    "sbc_unavailable_treated_as_zero:dcf": (
        "ไม่มีข้อมูล SBC จึงถือเป็น 0",
        "FCF ที่ใช้เทียบกับกำไรจึงยังไม่ได้หักค่าตอบแทนเป็นหุ้น อาจทำให้ประเมินการลงทุนซ้ำต่ำไป",
    ),
    "minority_interest_deducted:dcf": (
        "หักส่วนของผู้ถือหุ้นส่วนน้อยออกจากมูลค่า",
        "กระแสเงินสดในงบรวมมีส่วนของผู้ถือหุ้นส่วนน้อยในบริษัทลูกอยู่ด้วย จึงหักมูลค่าตามบัญชีของส่วนนี้ออกเหมือนหนี้",
    ),
    "fcf_metrics_not_applicable:financials": (
        "ไม่ใช้ตัวชี้วัด FCF / OCF / ROIC กับธุรกิจการเงิน",
        "เงินฝากและสินเชื่อไหลผ่านกระแสเงินสดจากการดำเนินงาน และหนี้คือวัตถุดิบของธนาคาร ตัวชี้วัดเหล่านี้จึงไม่มีความหมาย ใช้ ROE และ P/BV แทน",
    ),
    "beta_benchmark_proxy:beta": (
        "ใช้ TDEX.BK แทนดัชนี SET ในการคำนวณ Beta",
        "Yahoo ไม่มีราคาย้อนหลังของ ^SET.BK จึงใช้ ETF ที่ตาม SET50 เป็นตัวแทนตลาด ดู metric_basis.beta_benchmark",
    ),
    "fundamental_pillar_unavailable:scorecard": (
        "ไม่มีข้อมูลคุณภาพพื้นฐาน",
        "ตัดเสาหลัก Fundamental Quality ออกจากคะแนน Conviction และเกลี่ยน้ำหนักให้เสาที่เหลือแทนการใส่ค่ากลาง 50",
    ),
    "expectations_pillar_unavailable:scorecard": (
        "ไม่มีข้อมูล Guidance หรือ EPS Revision",
        "ตัดเสาหลัก Guidance & Expectations ออกจากคะแนน Conviction และเกลี่ยน้ำหนักให้เสาที่เหลือแทนการใส่ค่ากลาง 50",
    ),
    "bottom_up_beta:dcf": (
        "ใช้ Bottom-up Beta ของกลุ่มอุตสาหกรรม",
        "Beta จากราคาย้อนหลังแทบไม่สัมพันธ์กับดัชนี จึงใช้ unlevered beta ของอุตสาหกรรม (Damodaran) ปรับด้วยหนี้ต่อทุนของบริษัท ดูรายละเอียดใน metric_basis",
    ),
    "beta_low_correlation:beta": (
        "ราคาหุ้นแทบไม่เคลื่อนไหวตามดัชนี",
        "ความสัมพันธ์ของผลตอบแทนรายวันกับดัชนีต่ำกว่า 0.30 ค่า Beta จาก regression จึงเชื่อถือไม่ได้",
    ),
    "industry_beta_unmapped:dcf": (
        "จับคู่อุตสาหกรรมเพื่อหา Bottom-up Beta ไม่ได้",
        "Beta จากราคาย้อนหลังเชื่อถือไม่ได้ แต่ไม่พบกลุ่มอุตสาหกรรมที่ตรงกัน จึงยังใช้ Blume-adjusted Beta",
    ),
    "industry_beta_stale:dcf": (
        "ตาราง Industry Beta เก่าเกิน 15 เดือน",
        "ควรอัปเดตตาราง Damodaran ใน core/equity_analytics/industry_betas.py",
    ),
    "kd_floored_to_marginal:dcf": (
        "ปรับ Cost of Debt ขึ้นเป็นต้นทุนกู้ใหม่",
        "ดอกเบี้ยจ่ายจริงต่อหนี้ต่ำกว่าอัตราไร้ความเสี่ยงบวกส่วนต่างเครดิต จึงใช้ต้นทุนกู้ใหม่ตามอันดับเครดิตสังเคราะห์แทน",
    ),
    "erp_policy_stale:dcf": (
        "ค่า ERP อ้างอิงเก่าเกิน 60 วัน",
        "ควรอัปเดตค่า implied ERP ของ Damodaran ใน core/equity_analytics/erp_policy.py",
    ),
    "fcff_interest_unavailable:dcf": (
        "ไม่มีข้อมูลดอกเบี้ยจ่าย จึงแปลง FCF เป็น FCFF ไม่ได้",
        "บริษัทมีหนี้แต่ไม่พบดอกเบี้ยจ่าย DCF จึงใช้ FCF หลังดอกเบี้ย ซึ่งอาจประเมินมูลค่าต่ำไปเล็กน้อย",
    ),
    "reinvestment_fixed_fallback:dcf": (
        "ใช้อัตรา Reinvestment คงที่ 10%",
        "ไม่มี ROIC ที่ใช้ได้ จึงผูกการลงทุนเพิ่มกับการเติบโตไม่ได้",
    ),
    "revenue_consensus_unavailable:growth": (
        "ไม่มี consensus รายได้ของนักวิเคราะห์",
        "ประมาณการเติบโตใช้ข้อมูลในอดีตและค่าพื้นฐานแทน",
    ),
    # fundamentals_currency.py
    "currency_converted:fundamentals": (
        "แปลงสกุลเงินงบการเงินเป็นสกุลราคาหุ้นแล้ว",
        "งบการเงินรายงานคนละสกุลกับราคาซื้อขาย ระบบแปลงด้วยอัตราแลกเปลี่ยนตลาดล่าสุดก่อนคำนวณมูลค่า",
    ),
    "currency_mismatch_fx_unavailable:fundamentals": (
        "งบการเงินคนละสกุลกับราคา และไม่มีอัตราแลกเปลี่ยน",
        "ดึงอัตราแลกเปลี่ยนจริงไม่ได้ จึงงดคำนวณ DCF, FCF Yield และ ROIC แทนการใช้ตัวเลขผสมสกุล",
    ),
    "statement_currency_unknown:fundamentals": (
        "ระบุสกุลเงินของงบการเงินไม่ได้",
        "รายได้ในงบไม่ตรงกับทั้งสกุลรายงานและสกุลราคา จึงงดคำนวณ DCF, FCF Yield และ ROIC",
    ),
    "financial_currency_unreported:fundamentals": (
        "ผู้ให้ข้อมูลไม่ระบุสกุลเงินงบการเงิน",
        "ถือว่างบการเงินเป็นสกุลเดียวกับราคาซื้อขาย ควรตรวจสอบก่อนใช้ตัวเลขมูลค่า",
    ),
    "currency_basis_unusable:dcf": (
        "งด DCF เพราะสกุลเงินงบการเงินใช้ไม่ได้",
        "ไม่สามารถแปลงกระแสเงินสดเป็นสกุลราคาหุ้นได้อย่างน่าเชื่อถือ",
    ),
    "currency_basis_unusable:reverse_dcf": (
        "งด Reverse DCF เพราะสกุลเงินงบการเงินใช้ไม่ได้",
        "ไม่สามารถแปลงรายได้และหนี้สินเป็นสกุลราคาหุ้นได้อย่างน่าเชื่อถือ",
    ),
    # core/equity_analytics/company_facts.py
    "share_count_conflict:market_data": (
        "จำนวนหุ้นจาก Yahoo ไม่น่าเชื่อถือ",
        "ไม่ตรงทั้งกับงบดุลและกับกำไรต่อหุ้น จึงไม่แสดงมูลค่าบริษัท งดประเมินมูลค่าต่อหุ้น และไม่ให้คะแนนความถูกแพงในการตัดสินใจ",
    ),
    "share_count_partly_confirmed:market_data": (
        "จำนวนหุ้นตรงกับแหล่งเทียบแค่แหล่งเดียว",
        "งบดุลหรือกำไรต่อหุ้นให้จำนวนหุ้นต่างออกไป มักเพราะเป็น ADR มีหุ้นหลายประเภท ซื้อหุ้นคืน หรือมีรายการพิเศษ",
    ),
    "share_count_unchecked:market_data": (
        "ตรวจจำนวนหุ้นไม่ได้",
        "ไม่มีจำนวนหุ้นในงบดุลหรือกำไรต่อหุ้นให้เทียบ จึงใช้จำนวนจาก Yahoo ตามที่ได้มา",
    ),
    "book_value_from_accounts:market_data": (
        "มูลค่าทางบัญชีต่อหุ้นคำนวณจากงบ",
        "ตัวเลขของ Yahoo เป็นของหุ้นคนละประเภท จึงใช้ส่วนผู้ถือหุ้นในงบปีล่าสุดหารด้วยจำนวนหุ้นทั้งบริษัท",
    ),
    "book_value_from_newest_accounts:market_data": (
        "มูลค่าทางบัญชีต่อหุ้นคำนวณจากงบ",
        "ไม่มีตัวเลขจาก Yahoo ที่ใช้กับราคาหุ้นได้ จึงใช้ส่วนของผู้ถือหุ้นสามัญในงบล่าสุดหารด้วยจำนวนหุ้นทั้งบริษัท",
    ),
    "lender_roe_from_quote:market_data": (
        "ROE เป็นตัวเลขสำเร็จรูปจาก Yahoo",
        "งบที่ได้มาไม่ครบพอจะคำนวณ ROE ของผู้ถือหุ้นสามัญเอง ตัวเลขนี้อาจรวมกำไรของผู้ถือหุ้นภายนอกหรือหุ้นบุริมสิทธิ",
    ),
    "share_count_conflict:dcf": (
        "งด DCF เพราะจำนวนหุ้นไม่น่าเชื่อถือ",
        "มูลค่าต่อหุ้นจะผิดตามจำนวนหุ้น",
    ),
    "share_count_conflict:reverse_dcf": (
        "งด Reverse DCF เพราะจำนวนหุ้นไม่น่าเชื่อถือ",
        "มูลค่าต่อหุ้นจะผิดตามจำนวนหุ้น",
    ),
    # guidance_engine.py
    "missing_earnings_call_transcript": (
        "ไม่มีบันทึก Earnings Call ในคลัง",
        "จึงไม่มีเป้าหมายที่ผู้บริหารให้ไว้มาประกอบ คะแนนคาดการณ์ใช้การปรับประมาณการกำไรของนักวิเคราะห์อย่างเดียว",
    ),
    "unverified_candidate_quote_dropped": (
        "ตัดคำพูดผู้บริหารที่หาไม่พบในบันทึก Earnings Call",
        "ใช้เฉพาะคำพูดที่ตรงกับข้อความในบันทึก",
    ),
    "prompt_injection_detected:earnings_guidance": (
        "พบข้อความคล้ายคำสั่งถึง AI ในบันทึก Earnings Call",
        "ระบบตัดข้อความส่วนนั้นออกก่อนใช้ ควรเปิดบันทึกตรวจดูว่ามาจากไหน",
    ),
    "prompt_injection_quote_dropped:earnings_guidance": (
        "ตัดคำพูดในบันทึก Earnings Call ที่คล้ายคำสั่งถึง AI",
        "คำพูดนั้นไม่ถูกนำไปใช้ในการวิเคราะห์",
    ),
    # equity_analysis/outlook.py
    "immature_financial_disclosure:signal_audit": (
        "งบเพิ่งออกไม่ถึง 2 วัน",
        "ราคาหุ้นและประมาณการของนักวิเคราะห์อาจยังไม่สะท้อนงบใหม่ ควรวิเคราะห์ซ้ำในอีกไม่กี่วัน",
    ),
    # core/company_data/models.py
    "company_data_half:profile": (
        "Yahoo ส่งข้อมูลบริษัทมาไม่ครบ",
        "หนี้ เงินสด ประมาณการ หรือสัดส่วนผู้ถือหุ้นบางค่าจึงว่างหรือใช้ค่าจากงบแทน สั่งวิเคราะห์ใหม่ภายหลังมักได้ครบ",
    ),
    "company_data_too_old:valuation": (
        "งดบอกว่าหุ้นถูกหรือแพง เพราะข้อมูลเก่าเกินไป",
        "ดึงข้อมูลใหม่จาก Yahoo ไม่ได้ และค่าที่คิดจากราคาเก่าเกิน 1 วันทำการ หรืองบที่เก็บไว้เก่าเกิน 7 วัน",
    ),
    "company_data_too_old:dcf": (
        "งด DCF เพราะข้อมูลเก่าเกินไป",
        "จะประเมินให้อีกครั้งเมื่อดึงข้อมูลใหม่จาก Yahoo ได้",
    ),
    "company_data_too_old:reverse_dcf": (
        "งด Reverse DCF เพราะข้อมูลเก่าเกินไป",
        "จะประเมินให้อีกครั้งเมื่อดึงข้อมูลใหม่จาก Yahoo ได้",
    ),
    # dcf_valuation.py
    "negative_fcf_dcf_unavailable:dcf": (
        "ไม่สามารถคำนวณ DCF ได้ (FCF ติดลบ)",
        "กระแสเงินสดเสรีเป็นลบ จึงไม่สามารถประเมินมูลค่าด้วย DCF ได้",
    ),
    "beta_unavailable_dcf_unavailable:dcf": (
        "ไม่สามารถคำนวณ DCF ได้ (ไม่พบค่า Beta)",
        "ไม่มีข้อมูลความผันผวนเทียบกับตลาด (Beta) ทำให้คำนวณ Cost of Equity ไม่ได้",
    ),
    "hardcoded_th_risk_free:dcf": (
        "ใช้อัตราดอกเบี้ย Risk-Free ไทยอ้างอิง (2.75%)",
        "ไม่พบข้อมูลพันธบัตรรัฐบาลไทย 10 ปีล่าสุด จึงใช้อัตราดอกเบี้ยสำรอง",
    ),
    "hardcoded_country_risk_premium:dcf": (
        "ใช้ Country Risk Premium จากตาราง",
        "ใช้ค่าความเสี่ยงประเทศจากตารางของ Damodaran ซึ่งปรับปีละครั้ง",
    ),
    "hardcoded_us_risk_free:dcf": (
        "ใช้อัตราดอกเบี้ย Risk-Free อ้างอิง (4.25%)",
        "ไม่พบข้อมูลอัตราดอกเบี้ยพันธบัตรรัฐบาลสหรัฐฯ 10 ปีในระบบ จึงใช้อัตราดอกเบี้ยสำรอง",
    ),
    "rich_market_valuation_low_erp:dcf": (
        "Equity Risk Premium (ERP) ของตลาดค่อนข้างต่ำ (<1.5%)",
        "ผลตอบแทนชดเชยความเสี่ยงหุ้นเทียบกับพันธบัตรแคบลง สะท้อนสภาวะตลาด Valuation ตึงตัว",
    ),
    "kd_clamped:dcf": (
        "จำกัดช่วง Cost of Debt (2%-15%)",
        "ปรับอัตราดอกเบี้ยจ่ายให้อยู่ในกรอบมาตรฐานการคำนวณ",
    ),
    "hardcoded_cost_of_debt:dcf": (
        "ใช้ Cost of Debt อ้างอิง (5.0%)",
        "ไม่พบข้อมูลดอกเบี้ยจ่ายจริง จึงใช้ค่าประมาณการสำรอง",
    ),
    "wacc_below_terminal_growth:dcf": (
        "WACC ต่ำกว่าอัตราเติบโต Terminal Growth",
        "WACC มีค่าน้อยกว่าหรือเท่ากับอัตราการเติบโตระยะยาว ไม่สามารถใช้ Gordon Growth Model โดยตรง",
    ),
    "revenue_consensus_base_growth:dcf": (
        "ใช้ consensus รายได้ปีหน้าเป็นการเติบโตปีแรกของ DCF",
        "ปีที่ 1-2 โตตาม consensus รายได้ (เพดาน 20%) แล้วค่อยๆ ลดลงจนเท่าอัตราเติบโตระยะยาวในปีที่ 5",
    ),
    "eps_proxy_base_growth:dcf": (
        "ใช้ YoY EPS Growth เป็นตัวแทน FCF Base Growth",
        "ไม่มี consensus รายได้ จึงใช้ EPS ปีหน้าเทียบ EPS ย้อนหลังเป็นการเติบโตปีแรก (เพดาน 20%) แล้วค่อยๆ ลดลงจนเท่าอัตราเติบโตระยะยาวในปีที่ 5",
    ),
    "generic_base_growth_assumption:dcf": (
        "ใช้ Base Growth อ้างอิง 5.0%",
        "ไม่พบข้อมูล EPS Growth จึงใช้สมมติฐานการเติบโตมาตรฐาน 5%",
    ),
    # ownership.py
    "10b51_unfiltered:insider_signal": (
        "ข้อมูล Insider ไม่ได้แยกแผน 10b5-1",
        "รายการซื้อขายของผู้บริหารรวมทั้งการซื้อขายตามแผนล่วงหน้าและแบบสมัครใจ",
    ),
    "insider_date_unavailable:insider_signal": (
        "ไม่มีข้อมูลวันที่ในรายการ Insider",
        "ไม่สามารถกรองรายการเฉพาะ 90 วันล่าสุดได้",
    ),
    # quant_scoring.py
    "negative_earnings:pe_undefined": (
        "ไม่สามารถคำนวณ P/E ได้ (กำไรติดลบ)",
        "บริษัทมีผลขาดทุนสุทธิ ทำให้ไม่สามารถประเมินมูลค่าผ่าน P/E Ratio ได้",
    ),
    "missing_growth_data:growth": (
        "ข้อมูลการเติบโตไม่เพียงพอ",
        "ขาดข้อมูลรายได้หรือกำไรย้อนหลังสำหรับคำนวณ Growth Score",
    ),
    "missing_dividend_data:dividend": (
        "ข้อมูลเงินปันผลไม่เพียงพอ",
        "ขาดข้อมูลการจ่ายเงินปันผลหรืออัตราตอบแทนปันผล",
    ),
    "unsustainable_payout:dividend": (
        "อัตราจ่ายปันผลสูงเกินความยั่งยืน (>100%)",
        "เงินปันผลที่จ่ายสูงกว่ากำไรสุทธิ มีความเสี่ยงที่จะลดการจ่ายปันผลในอนาคต",
    ),
    "missing_solvency_data:solvency": (
        "ข้อมูลความมั่นคงทางการเงินไม่เพียงพอ",
        "ขาดข้อมูลงบการเงินสำหรับคำนวณ Solvency Score",
    ),
    "high_leverage_risk:solvency": (
        "ความเสี่ยงภาระหนี้สินสูง",
        "สัดส่วนหนี้สินต่อทุน (D/E) หรือ Net Debt/EBITDA อยู่ในระดับสูงกว่ามาตรฐาน",
    ),
    "missing_liquidity_data:liquidity": (
        "ข้อมูลสภาพคล่องการซื้อขายไม่เพียงพอ",
        "ไม่พบข้อมูลมูลค่าการซื้อขายเฉลี่ยรายวัน (ADTV)",
    ),
    "low_liquidity:liquidity": (
        "สภาพคล่องการซื้อขายค่อนข้างต่ำ",
        "มูลค่าการซื้อขายเฉลี่ยรายวันต่ำกว่าเกณฑ์ อาจมีขีดจำกัดในการเข้าซื้อหรือขายออก",
    ),
    "insufficient_dimensions:composite": (
        "มิติการประเมินไม่ครบถ้วน",
        "มิติคำนวณ Score ไม่ครบ จึงมีการปรับ re-normalize น้ำหนักที่เหลือ",
    ),
    "missing_fcf_quality_data:fcf_quality": (
        "ข้อมูลคุณภาพกระแสเงินสดไม่เพียงพอ",
        "ขาดข้อมูลงบกระแสเงินสดสำหรับประเมิน FCF Quality",
    ),
    "missing_debt_quality_data:debt_quality": (
        "ข้อมูลคุณภาพหนี้สินไม่เพียงพอ",
        "ขาดข้อมูลดอกเบี้ยจ่ายหรือภาระหนี้สำหรับประเมิน Debt Quality",
    ),
    "high_debt_risk:debt_quality": (
        "ความเสี่ยงคุณภาพหนี้สินสูง",
        "ความสามารถในการชำระดอกเบี้ย (Interest Coverage) ต่ำกว่าเกณฑ์ความปลอดภัย",
    ),
    # peer_valuation.py
    "missing_own_pe:peer_relative": (
        "ไม่สามารถเปรียบเทียบ P/E กับกลุ่มได้ (ไม่มี P/E ตนเอง)",
        "หุ้นมี P/E ติดลบหรือไม่พบค่า P/E จึงไม่สามารถเปรียบเทียบกับกลุ่มอุตสาหกรรมได้",
    ),
    "insufficient_peers:peer_relative": (
        "จำนวนหุ้นเปรียบเทียบในกลุ่มไม่เพียงพอ",
        "มีหุ้นคู่แข่งในกลุ่มเดียวกันน้อยกว่าเกณฑ์ที่ใช้ประเมิน Peer Relative Score",
    ),
    # quant_scoring.py
    "share_dilution_risk:capital_allocation": (
        "ความเสี่ยงการเพิ่มทุน/Dilution หุ้น",
        "จำนวนหุ้นชำระแล้วเพิ่มขึ้นมากกว่า 3% YoY ส่งผลกระทบต่อสัดส่วนการถือหุ้นเดิม",
    ),
    # equity_rules_engine.py
    "macro_regime_headwind:scorecard": (
        "แรงกดดันจากสภาวะมหภาค (Macro Headwind)",
        "ทิศทางเศรษฐกิจมหภาคและนโยบายการเงินไม่เอื้ออำนวย มีการปรับจำกัดคะแนน Execution Readiness ไม่เกิน 6.0",
    ),
    # quant_engine.py
    "insufficient_periods:growth": (
        "รอบข้อมูลงบการเงินย้อนหลังไม่เพียงพอ",
        "ข้อมูลงบการเงินในอดีตมีน้อยกว่า 2 ช่วงเวลา ไม่สามารถคำนวณ YoY Growth ได้",
    ),
    "non_annual_period_gap:growth": (
        "ระยะเวลาเปรียบเทียบงบการเงินไม่ใช่งวดปีเต็ม",
        "งวดเวลาของข้อมูลเปรียบเทียบไม่อยู่ในรอบ 12 เดือนเต็ม",
    ),
    # market_data & macro flags
    "quote_ohlcv_mismatch:market_data": (
        "ราคา Quote ล่าสุดไม่ตรงกับราคาปิด OHLCV",
        "ราคาซื้อขายล่าสุดแตกต่างจากราคาปิดสิ้นวันของข้อมูลแท่งเทียน ระบบจึงตรึงการวิเคราะห์ไว้ที่ราคาปิดสิ้นวัน (EOD Close)",
    ),
    "macro_stale_publication:us_10y": (
        "ข้อมูลอัตราผลตอบแทนพันธบัตรสหรัฐฯ 10 ปีไม่อัพเดท",
        "วันที่เผยแพร่ข้อมูล US 10Y ล่าสุดไม่เป็นปัจจุบัน",
    ),
    "macro_stale_publication:erp": (
        "ข้อมูล Equity Risk Premium ไม่อัพเดท",
        "วันที่เผยแพร่ข้อมูล ERP ล่าสุดไม่เป็นปัจจุบัน",
    ),
    "macro_publication_future_leak:us_10y": (
        "ตรวจพบวันที่เผยแพร่ US 10Y ล่วงหน้า",
        "วันที่ของข้อมูลพันธบัตรเกิดขึ้นหลังวันประเมิน (Future Leakage)",
    ),
    "invalidation:macro_inputs_stale_or_misaligned": (
        "ข้อมูลปัจจัยมหภาคไม่อัพเดทหรือไม่สอดคล้อง",
        "ปัจจัยมหภาคที่ใช้คำนวณ WACC และ Cost of Capital มีความล่าช้า",
    ),
    # valuation / DCF flags
    "in_margin_of_safety_buy_zone:dcf": (
        "ราคาหุ้นอยู่ในโซน Margin of Safety (DCF)",
        "ราคาตลาดต่ำกว่ามูลค่าที่แท้จริงตามเกณฑ์ส่วนเผื่อเพื่อความปลอดภัย",
    ),
    "tax_policy:US_FEDERAL_STATUTORY_21PCT": (
        "ใช้อัตราภาษีนิติบุคคลสหรัฐฯ (21%)",
        "คำนวณอัตราภาษีมาตรฐาน US Federal Statutory Tax Rate 21%",
    ),
    "tax_policy:normalized_statutory": (
        "ปรับอัตราภาษีกลับสู่ระดับมาตรฐาน (Statutory Tax Normalization)",
        "อัตราภาษีที่เกิดขึ้นจริงในงวดล่าสุดผิดปกติชั่วคราว (<5% หรือ >35%) ระบบจึงปรับมาใช้อัตราภาษีนิติบุคคลมาตรฐาน (21% US / 20% TH) เพื่อไม่ให้บิดเบือน DCF",
    ),
    "operating_margin_proxy:dcf": (
        "ใช้อัตรากำไรจากการดำเนินงานเป็นตัวแทน",
        "ใช้อัตรากำไรจากการดำเนินงานเฉลี่ยเพื่อประมาณการกระแสเงินสด",
    ),
    "high_terminal_value_dependency:dcf": (
        "สัดส่วน Terminal Value สูง (>80%)",
        "มูลค่ากิจการส่วนใหญ่พึ่งพากระแสเงินสดในระยะยาวหลังปีที่ 5",
    ),
    "aggressive_implied_exit_multiple:dcf": (
        "Implied Exit Multiple ค่อนข้างสูง",
        "ตัวคูณมูลค่ากิจการที่สะท้อนจากราคาตลาดอยู่ในระดับสูง",
    ),
    "extreme_terminal_exit_ebitda:dcf": (
        "Terminal Exit EBITDA Multiple สูงผิดปกติ",
        "ตัวคูณ EBITDA ในปีสุดท้ายสูงเกินค่าเฉลี่ยอุตสาหกรรม",
    ),
    "depressed_terminal_exit_ebitda:dcf": (
        "Terminal Exit EBITDA Multiple ต่ำผิดปกติ",
        "ตัวคูณ EBITDA ในปีสุดท้ายต่ำกว่าค่าเฉลี่ยอุตสาหกรรม",
    ),
    "wacc_below_terminal_growth:reverse_dcf": (
        "WACC ต่ำกว่า Terminal Growth ใน Reverse DCF",
        "ต้นทุนทางการเงินต่ำกว่าสมมติฐานการเติบโตระยะยาวในการถอดรหัสราคาตลาด",
    ),
    "cyclical_peak_margin_normalized:dcf": (
        "คิดมูลค่าหุ้นวัฏจักรจากอัตรากำไรค่ากลาง ไม่ใช่ระดับสูงตอนนี้",
        "อัตรากำไรตอนนี้สูงกว่าค่ากลางของบริษัทมาก และไม่รู้ว่าจะอยู่ได้นานแค่ไหน",
    ),
    "cyclical_trough_margin_normalized:dcf": (
        "คิดมูลค่าหุ้นวัฏจักรจากอัตรากำไรค่ากลาง ไม่ใช่ระดับต่ำตอนนี้",
        "อัตรากำไรตอนนี้ต่ำกว่าค่ากลางของบริษัทมาก และไม่รู้ว่าจะฟื้นเมื่อไร",
    ),
    "execution_exception": (
        "เกิดข้อผิดพลาดระหว่างคำนวณโมดูลย่อย",
        "บางขั้นตอนการวิเคราะห์ขัดข้องและถูกจับข้อผิดพลาดไว้ ควรตรวจสอบข้อมูลผลลัพธ์ประกอบ",
    ),
    "missing_operating_margin:dcf": (
        "ไม่พบข้อมูล Operating Margin สำหรับคำนวณ DCF",
        "ข้อมูลอัตรากำไรจากการดำเนินงานไม่พร้อมใช้งาน ทำให้แบบจำลอง DCF ขาดตัวแปรตั้งต้น",
    ),
    "non_actionable_dcf:valuation": (
        "ผลประเมิน DCF ไม่เหมาะสำหรับใช้ตัดสินใจซื้อขายโดยตรง",
        "แบบจำลองติดข้อจำกัดด้านโครงสร้างข้อมูลหรือสมมติฐาน จึงแสดงไว้เพื่ออ้างอิงเท่านั้น",
    ),
    "non_actionable_macro_anomaly:reverse_dcf": (
        "ระงับ Reverse DCF จากความผิดปกติของตัวแปรมหภาค",
        "ตัวแปรมหภาค (เช่น ERP ≤ 0 หรือ Ke < Rf) ผิดปกติ ทำให้ไม่สามารถถอดรหัสราคาตลาดได้อย่างน่าเชื่อถือ",
    ),
    "stale_ohlcv:market_data": (
        "ข้อมูลราคา OHLCV ล่าช้า",
        "ราคาปิดล่าสุดไม่ใช่รอบซื้อขายล่าสุด ควรตรวจสอบความสดของข้อมูลก่อนดำเนินการ",
    ),
    "stale_ohlcv:stale_one_session": (
        "ข้อมูลราคา OHLCV ล่าช้า 1 รอบซื้อขาย",
        "ข้อมูลราคาปิดยังขาดรอบการซื้อขายล่าสุด 1 วันทำการ ระบบจึงระงับสัญญาณซื้อเชิงรุกชั่วคราว",
    ),
    "stale_ohlcv:target_eod_missing": (
        "ยังไม่พบราคาปิด EOD ของวันล่าสุด",
        "ผู้ให้บริการข้อมูลยังไม่ส่งราคาปิดของวันเป้าหมาย ทำให้ใช้ข้อมูลรอบก่อนหน้าแทน",
    ),
    "unknown_financial_period_type:dcf": (
        "ไม่ทราบประเภทงวดบัญชีของข้อมูลตั้งต้น DCF",
        "ไม่ระบุชัดว่างบการเงินที่ใช้เป็นแบบ TTM, Annual หรือ Quarterly",
    ),
    "unknown_financial_source_tier:dcf": (
        "ไม่ทราบระดับแหล่งที่มาของข้อมูลตั้งต้น DCF",
        "ไม่สามารถยืนยันลำดับความน่าเชื่อถือของแหล่งข้อมูลอัตรากำไรที่ใช้ในโมเดลได้",
    ),
    "valuation_not_actionable:scorecard": (
        "ตัดเสา Valuation ออกจากน้ำหนัก Scorecard",
        "มูลค่าประเมินไม่พร้อมใช้งานจริง ระบบจึงปรับน้ำหนักไปที่ Fundamental และ Expectations แทน",
    ),
}

_MARKET_WARNING_FLAGS = frozenset({
    "rich_market_valuation_low_erp:dcf",
    "macro_regime_headwind:scorecard",
    "high_leverage_risk:solvency",
    "unsustainable_payout:dividend",
    "price_above_dcf_range:scorecard",
    "aggressive_implied_exit_multiple:dcf",
    "extreme_terminal_exit_ebitda:dcf",
    "depressed_terminal_exit_ebitda:dcf",
})


_COMPANY_DATA_PARTS = {
    "profile": "ข้อมูลสรุปของบริษัท", "statements": "งบการเงิน", "trailing": "ยอดรวม 4 ไตรมาสล่าสุด",
    "filed": "งบที่บริษัทยื่นต่อ SEC", "years": "งบรายปีจาก SEC",
}
_GUIDANCE_WORDS = {
    "revenue_growth_guidance_pct": "การเติบโตของรายได้", "billings_growth_guidance_pct": "การเติบโตของยอดเรียกเก็บเงิน",
    "non_gaap_operating_margin_midpoint_pct": "อัตรากำไรจากการดำเนินงาน", "operating_margin_trajectory": "ทิศทางอัตรากำไร",
}


def _words_of(flag: str) -> Optional[tuple[str, str]]:
    """Label and explanation of a flag, or None for one without its own words."""
    if flag.startswith("company_data_old:"):
        _, part, day = flag.split(":")
        return (
            f"{_COMPANY_DATA_PARTS[part]}เป็นของวันที่ {thai_day(day)}",
            f"ครั้งนี้ดึงข้อมูลใหม่จาก {'SEC' if part in ('filed', 'years') else 'Yahoo'} ไม่ได้ จึงใช้ชุดล่าสุดที่เก็บไว้",
        )
    if flag.startswith("accounts_from_sec:"):
        _, end, filed_on = flag.split(":")
        return (
            f"งบ 4 ไตรมาสล่าสุดถึง {thai_day(end)} มาจากรายงานที่บริษัทยื่นต่อ SEC",
            f"ยื่นล่าสุดวันที่ {thai_day(filed_on)} ใช้แทน Yahoo ซึ่งยังไม่มีไตรมาสนี้ งวดก่อนหน้าของสองแหล่งต่างกันไม่เกิน 1% ทุกบรรทัดที่ใช้ ส่วนงบรายปียังเป็นของ Yahoo",
        )
    if flag.startswith("one_off_gain_left_out:"):
        _, end, reported, taken_out = flag.split(":")
        return (
            f"หักกำไรครั้งเดียว {int(taken_out):,} ล้านออกจากการประเมินมูลค่า",
            f"บริษัทรายงานกำไรพิเศษ {int(reported):,} ล้านในงวดที่จบ {thai_day(end)} เช่น จากการขายหรือแยกธุรกิจ ซึ่งจะไม่เกิดซ้ำทุกปี",
        )
    if flag.startswith("one_off_gain_unclear:"):
        _, end, reported = flag.split(":")
        return (
            f"มีกำไรครั้งเดียวราว {int(reported):,} ล้านที่ยังไม่ได้หัก มูลค่าอาจสูงเกินจริง",
            f"อยู่ในงวดที่จบ {thai_day(end)} แต่งบไม่มีรายละเอียดพอจะบอกว่าอยู่ในกำไรจากการดำเนินงานเท่าไหร่",
        )
    if flag.startswith("impossible_figure:"):
        return (
            "มีตัวเลขที่เป็นไปไม่ได้ จึงไม่ส่งให้ AI ใช้เขียนบทวิเคราะห์",
            f"ช่อง {flag.split(':')[1].replace('_', ' ')} อยู่นอกช่วงที่เป็นจริงได้ ตรวจตัวเลขนี้ก่อนใช้ตัดสินใจ",
        )
    if flag.startswith("lends_like_a_bank:"):
        _, interest, debt = flag.split(":")
        return (
            "ไม่ประเมินมูลค่าจากกระแสเงินสด เพราะบริษัทรับฝากหรือปล่อยกู้แบบธนาคาร",
            f"จ่ายดอกเบี้ยปีละ {int(interest):,} ล้าน ขณะที่หนี้ในข้อมูลมี {int(debt):,} ล้าน แปลว่ามีเงินฝากหรือเงินลูกค้าที่ไม่ถูกนับเป็นหนี้ ถ้าคิดแบบบริษัททั่วไปมูลค่าจะสูงเกินจริง",
        )
    if flag.startswith("transcript_lags_reported_period:"):
        return (
            f"บันทึก Earnings Call เก่ากว่างบงวดที่จบ {thai_day(flag.split(':')[1][:10])}",
            "เป้าหมายที่ผู้บริหารให้ไว้เป็นของก่อนงบงวดนี้ จึงไม่นำมาคิดคะแนน",
        )
    if flag.startswith("stale_earnings_transcript:"):
        return (
            f"บันทึก Earnings Call ล่าสุดเก่า {flag.split(':')[1].removesuffix('d')} วันแล้ว",
            "เป้าหมายที่ผู้บริหารให้ไว้อาจไม่ใช่เป้าหมายปัจจุบัน จึงไม่นำมาคิดคะแนน",
        )
    if flag.startswith("unverified_guidance_metric_dropped:"):
        name = flag.split(":")[1]
        return (
            f"ไม่ใช้เป้าหมาย{_GUIDANCE_WORDS.get(name, name)}ที่ไม่มีคำพูดผู้บริหารยืนยัน",
            "ตัวเลขเป้าหมายต้องมีคำพูดใน Earnings Call ที่พูดถึงเรื่องเดียวกันรองรับ",
        )
    code, _, metric = flag.partition(":")
    if code in _STALE_REASON_LABELS and metric in _METRIC_LABELS_TH:
        return f"ไม่สามารถคำนวณ {_METRIC_LABELS_TH[metric]} ได้", _STALE_REASON_LABELS[code]
    return DATA_QUALITY_FLAG_TRANSLATIONS.get(flag)


def build_data_quality_flag_labels(flags: list[str]) -> dict[str, dict[str, str]]:
    """Build UI-ready Thai labels, subtexts, and categories from the backend single source of truth."""
    from tools.market.equity_flag_registry import EquityFlagCategory, categorize_equity_flag

    labels: dict[str, dict[str, str]] = {}
    for raw in flags or []:
        clean = str(raw or "").strip()
        words = _words_of(clean)
        if words is None:
            continue
        label, subtext = words
        if clean in _MARKET_WARNING_FLAGS:
            ui_category = "market_warning"
        else:
            reg_cat = categorize_equity_flag(clean)
            if reg_cat in (EquityFlagCategory.ISSUE, EquityFlagCategory.DATA_GAP):
                ui_category = "critical_fallback"
            elif reg_cat == EquityFlagCategory.ASSUMPTION:
                ui_category = "model_methodology"
            else:
                ui_category = "low_impact_fallback"
        labels[clean] = {
            "label": label,
            "subtext": subtext,
            "category": ui_category,
        }
    return labels

_STALE_REASON_LABELS = {
    "insufficient_trading_history": "ประวัติราคาซื้อขายไม่เพียงพอ",
    "latest_close_unavailable": "ราคาปิดล่าสุดไม่สมบูรณ์หรือไม่พร้อมใช้งาน (NaN/Non-finite)",
    "fetch_error": "ดึงข้อมูลย้อนหลังไม่สำเร็จ",
    "zero_benchmark_variance": "ความผันผวนของดัชนีอ้างอิงเป็นศูนย์",
}

_METRIC_LABELS_TH = {
    "beta": "Beta",
    "volatility": "Volatility",
    "mdd": "Max Drawdown",
    "technical_indicators": "ตัวชี้วัดทางเทคนิค (Momentum)",
    "price_percentile": "Price Percentile",
}


def _translate_flag(raw: str) -> str:
    """แปลง raw flag code ให้เป็นคำอธิบายภาษาไทยพร้อมต่อท้ายด้วย (`raw_code`)"""
    if (words := _words_of(raw)) is not None:
        label, subtext = words
        return f"- **{label}**: {subtext} (`{raw}`)"

    if ":" in raw:
        code, domain = raw.split(":", 1)
        clean_code = code.replace("_", " ").title()
        return f"- **{clean_code}** ({domain.upper()}) (`{raw}`)"

    return f"- **{raw.replace('_', ' ')}** (`{raw}`)"


def _add_scorecard(q: QuantSignals, lines: List[str]) -> None:
    if q.deterministic_scorecard:
        sc = q.deterministic_scorecard
        usable_cov = getattr(sc, "usable_coverage_pct", sc.coverage_pct)
        verified_cov = getattr(sc, "verified_coverage_pct", sc.coverage_pct)
        lines.extend([
            f"## 🏛️ Institutional Investment Committee Scorecard\n",
            f"- **Action Stance:** `{sc.action_stance}`",
        ])
        if sc.action_stance_reason:
            lines.append(f"- **Stance Reason:** {sc.action_stance_reason}")
        lines.extend([
            f"- **Core Conviction Score:** **{sc.core_conviction_score} / 10.0** (Fundamental + Guidance + Valuation)",
            f"- **Execution Readiness Score:** **{sc.execution_readiness_score} / 10.0** (Technicals + Liquidity + Form 4)",
            f"- **Coverage:** Usable {usable_cov}% | Verified {verified_cov}% ({sc.applicable_pillars_count} Applicable Pillars)",
            "",
            "| Pillar | Score | Weight | หมายเหตุ |",
            "|---|---|---|---|",
            f"| **Pillar 1: Fundamental Quality** | {_fmt(sc.fundamental_quality_score)} / 100 | 40% | งบการเงิน, Piotroski F-Score, OCF/NI |",
            f"| **Pillar 2: Guidance & Expectation Gap** | {_fmt(sc.guidance_expectation_score)} / 100 | 30% | สรุป Guidance & EPS Revisions |",
            f"| **Pillar 3: Valuation Margin of Safety** | {sc.valuation_margin_score} / 100 | 30% | 12M DCF Upside & Implied Growth Gap |",
            "",
        ])
        macro_reg = getattr(sc, "macro_regime", None) or getattr(sc, "macro_regime_name", None)
        if macro_reg:
            status_str = getattr(sc, "macro_alignment_status", None) or getattr(sc, "macro_alignment_type", "neutral")
            lines.extend([
                f"- **Macro Strategy Linkage:** `{status_str.upper()}` (Regime: {macro_reg})",
            ])
            note_str = getattr(sc, "macro_alignment_note", None) or getattr(sc, "macro_recommendation", None)
            if note_str:
                lines.append(f"- **Macro Guidance:** {note_str}")
            lines.append("")


def _add_position_and_changes(output: MicroQuantOutput, cur: str, lines: List[str]) -> None:
    if output.portfolio_context:
        pc = output.portfolio_context
        held_icon = "🟢 ถือครองอยู่" if pc.is_held else "⚪ ยังไม่มีในพอร์ต"
        lines.extend([
            "### 💼 Portfolio Position & Sizing Context\n",
            f"- **Holding Status:** {held_icon}" + (f" ({pc.units:,.0f} หุ้น)" if pc.is_held else ""),
            f"- **Position Action Hint:** `{pc.position_action_hint}`",
        ])
        if pc.is_held:
            cost_str = f"{cur}{pc.avg_cost:,.2f}" if output.market == "US" else (f"{pc.avg_cost:,.2f} THB" if pc.avg_cost is not None else "N/A")
            pnl_str = f"{pc.unrealized_pnl_pct:+.2f}%" if pc.unrealized_pnl_pct is not None else "N/A"
            lines.extend([
                f"- **Average Cost:** {cost_str} | **Unrealized P&L:** {pnl_str}",
                f"- **Current Portfolio Weight:** {pc.current_weight_pct:.2f}%",
            ])
        lines.append("")

    # -------------------------------------------------------------
    # 🔄 Thesis Evolution vs. Previous Analysis
    # -------------------------------------------------------------
    if output.thesis_delta:
        td = output.thesis_delta
        lines.extend([
            f"### 🔄 Thesis Evolution vs. Previous Run ({td.previous_analysis_date})\n",
            f"- **Price Change Since Previous Run:** {_fmt(td.price_change_pct)}%",
            f"- **Conviction Score Delta:** {_fmt(td.conviction_score_delta)} / 10.0",
            f"- **Action Stance Change:** `{td.previous_action_stance or 'N/A'}` ➔ `{td.current_action_stance or 'N/A'}`",
            f"- **Target Price Delta:** {_fmt(td.target_price_change_pct)}%",
            f"- **Piotroski F-Score Delta:** {_fmt(td.f_score_delta)}",
        ])
        if td.breached_falsifiers:
            lines.append("- ⚠️ **Kill-Switches / Invalidation Triggers Breached:**")
            for b in td.breached_falsifiers:
                lines.append(f"  - 🔴 {b}")
        lines.append("")


def _add_piotroski(q: QuantSignals, lines: List[str]) -> None:
    if q.piotroski_breakdown:
        p = q.piotroski_breakdown
        lines.extend([
            "### 🩺 Piotroski F-Score Forensics\n",
            f"- **F-Score:** **{_fmt(p.f_score)} / 9** (Status: `{p.status.upper()}`)",
            f"- Profitability Points: {p.profitability_points} / 4 (ROA > 0, CFO > 0, $\\Delta$ROA > 0, CFO > Net Income)",
            f"- Leverage & Liquidity Points: {p.leverage_liquidity_points} / 3 ($\\Delta$Leverage, $\\Delta$Current Ratio, Dilution)",
            f"- Operating Efficiency Points: {p.operating_efficiency_points} / 2 ($\\Delta$Gross Margin, $\\Delta$Asset Turnover)",
            f"- Exclusion Reason: {_fmt(p.exclusion_reason)}",
            "",
        ])


def _add_reverse_dcf(q: QuantSignals, currency_label: str, cur: str, lines: List[str], ref_price: Any) -> None:
    if q.reverse_dcf_result:
        rd = q.reverse_dcf_result
        ebit_label = "Audited EBIT Margin" if rd.ebit_margin_source_tier == "filing_authoritative" else "Reported EBIT Margin"
        ebit_meta = f"{rd.ebit_margin_fiscal_period or 'FY'}"
        if rd.ebit_margin_period_type:
            ebit_meta += f", {rd.ebit_margin_period_type}"
        if rd.ebit_margin_source_tier:
            ebit_meta += f", Source: {rd.ebit_margin_source_tier}"
        actionable_note = f" (⚠️ Informational Only: {rd.actionability_reason})" if not rd.is_actionable else ""
        lines.extend([
            "### 🎯 5-Year Explicit DCF & Reverse DCF Expectation Gap\n",
            f"- **12-Month Target Price:** **{cur}{_fmt(rd.target_price_12m)}** (Upside: {_fmt(rd.upside_12m_pct)}%){actionable_note}",
            f"- **Reverse DCF Verdict:** `{rd.valuation_verdict.upper()}`",
            f"- **Intrinsic Value Today:** {cur}{_fmt(rd.intrinsic_value_today)}",
            *([f"- **ถ้าอัตรากำไรคงอยู่เท่าตอนนี้ตลอดไป:** {cur}{_fmt(rd.intrinsic_value_at_peak_margin)} (แสดงไว้เทียบ ไม่ได้ใช้ตัดสิน)"]
              if rd.intrinsic_value_at_peak_margin is not None else []),
            f"- **{ebit_label}:** **{_fmt(rd.reported_ebit_margin_pct)}%** ({ebit_meta})",
            *([f"- **Operating Margin ตามงบ รวมกำไรครั้งเดียว:** {_fmt(q.gaap_operating_margin.value_pct)}%"]
              if q.operating_margin_without_one_off_gain and q.gaap_operating_margin else []),
            f"- **Market Implied Revenue Growth:** **{_fmt(rd.market_implied_growth_pct)}%** (Solver Status: `{rd.solver_status}`)",
            f"- **Market Implied Operating Margin:** {_fmt(rd.market_implied_margin_pct)}%",
            f"- Enterprise Value: {_fmt_large(rd.enterprise_value, currency_label)} | Equity Value: {_fmt_large(rd.equity_value, currency_label)}",
            f"- PV of 5Y FCF: {_fmt_large(rd.sum_pv_5y_fcf, currency_label)} | PV of Terminal Value: {_fmt_large(rd.terminal_value_pv, currency_label)}",
        ])
        if getattr(rd, "target_price_exit_multiple_12m", None) is not None:
            exit_mult_str = f"{_fmt(rd.exit_multiple_used)}x" if getattr(rd, "exit_multiple_used", None) is not None else "N/A"
            exit_upside_str = ""
            if ref_price and ref_price > 0:
                exit_upside = round(((rd.target_price_exit_multiple_12m - ref_price) / ref_price) * 100.0, 1)
                exit_upside_str = f" (Upside: {exit_upside:+.1f}%)"
            lines.append(
                f"- **Exit-Multiple Target Price (12M, EV/EBITDA {exit_mult_str}):** **{cur}{rd.target_price_exit_multiple_12m:,.2f}**{exit_upside_str}"
            )
        if getattr(rd, "implied_exit_ebitda_multiple", None) is not None:
            lines.append(f"- **Implied Exit EV/EBITDA (Gordon TV):** {_fmt(rd.implied_exit_ebitda_multiple)}x")
        sa = getattr(rd, "valuation_sanity_audit", None)
        if sa and getattr(sa, "sanity_warnings", None):
            lines.append(f"- ⚠️ **Valuation Sanity Notes:** {'; '.join(sa.sanity_warnings)}")
        lines.append("")
        if rd.alternative_valuation_model:
            lines.extend([
                f"#### 🏛️ Sector Alternative Valuation (`{rd.alternative_valuation_model}`)\n",
                f"- **Alternative Intrinsic Value Today:** {cur}{_fmt(getattr(rd, 'alternative_intrinsic_value', None))}",
                f"- **Alternative Target Price (12M):** **{cur}{_fmt(rd.alternative_target_price_12m)}** (Upside: {_fmt(rd.alternative_upside_12m_pct)}%)",
            ])
            if getattr(rd, "market_implied_roe_pct", None) is not None:
                lines.append(f"- **Market Implied ROE:** {_fmt(rd.market_implied_roe_pct)}%")
        elif rd.alternative_withheld_reason:
            lines.append(f"#### 🏛️ ทำไมไม่มีมูลค่า\n\n- {rd.alternative_withheld_reason}")
        if rd.alternative_valuation_model or rd.alternative_withheld_reason:
            basis = rd.bank_value_basis.model_dump() if rd.bank_value_basis else None
            lines.extend(f"- {line}" for line in bank_value_lines(basis, cur))
            lines.append("")
    elif q.dcf_result:
        d = q.dcf_result
        lines.extend([
            "### 🎯 DCF Target Price & Fair Value Engine (Legacy Proxy)\n",
            f"- **WACC (nominal):** {d.wacc_pct}%",
            f"- **Valuation Verdict:** `{d.valuation_verdict.upper()}`",
            f"- Base Case Fair Value (today, not a 12M target): {cur}{d.scenarios['base'].target_price} (Upside: {d.scenarios['base'].upside_pct}%)",
            "",
        ])


def _add_setup_insiders_falsifiers(q: QuantSignals, cur: str, lines: List[str]) -> None:
    if q.tactical_setup:
        ts = q.tactical_setup
        bz_rr_str = f"{_fmt(ts.buy_zone_rr_min)} - {_fmt(ts.buy_zone_rr_max)} : 1" if (ts.buy_zone_rr_min is not None and ts.buy_zone_rr_max is not None) else "N/A"
        lines.extend([
            "### 📊 Tactical Setup & Execution Timing (1-3M Horizon)\n",
            f"- **Price Stage:** `{ts.price_stage}`",
            f"- **ATR (14D):** {cur}{_fmt(ts.atr_14)}",
            f"- **Key Support Level:** {cur}{_fmt(ts.key_support_level)} | **Key Resistance Level:** {cur}{_fmt(ts.key_resistance_level)}",
            f"- **Optimal Buy Zone:** **{cur}{_fmt(ts.buy_zone_min)} - {cur}{_fmt(ts.buy_zone_max)}** (In Zone: {ts.is_in_buy_zone})",
            f"- **Invalidation Stop Loss:** **{cur}{_fmt(ts.invalidation_stop_loss)}**",
            f"- **Tactical Target (1-3M):** **{cur}{_fmt(ts.tactical_target_price)}**",
            f"- **Current R:R Ratio:** **{_fmt(ts.current_rr_ratio)} : 1** | **Buy Zone R:R Range:** **{bz_rr_str}**",
        ])
        if ts.breakout_trigger_price:
            curr_rr_str = f"{_fmt(ts.breakout_current_rr)} : 1" if ts.breakout_current_rr is not None else "Pre-trigger (ยังไม่ถึงจุด Trigger)"
            lines.append(f"- **Breakout Setup:** Trigger {cur}{_fmt(ts.breakout_trigger_price)} | Target {cur}{_fmt(ts.breakout_target_price)} | Stop {cur}{_fmt(ts.breakout_stop_loss)} | Status: `{ts.breakout_entry_status}` (Planned R:R: {_fmt(ts.breakout_planned_rr)} : 1 | Current R:R: {curr_rr_str})")
        lines.append("")

    # -------------------------------------------------------------
    # 🕵️ SEC Form 4 Insider Conviction
    # -------------------------------------------------------------
    if q.insider_conviction:
        ic = q.insider_conviction
        lines.extend([
            "### 🕵️ Canonical SEC Form 4 Insider Conviction (90 Days)\n",
            f"- **Insider Status:** `{ic.status.upper()}` (Data Status: `{ic.data_status}`)",
            f"- Open-Market Purchases (Code P): {ic.open_market_p_count_90d} transactions ({_fmt_large(ic.open_market_p_value_usd, 'USD')})",
            f"- C-Suite Purchases (CEO/CFO/COO): {ic.c_suite_p_count} transactions",
            f"- Contextual Selling (Code S): {ic.open_market_s_count_90d} transactions ({_fmt_large(ic.open_market_s_value_usd, 'USD')})",
            f"- Insider Purchase Range: ${_fmt(ic.insider_buy_range_min)} - ${_fmt(ic.insider_buy_range_max)}",
            "",
        ])

    # -------------------------------------------------------------
    # 🛑 Thesis Falsifiers (Kill-Switches)
    # -------------------------------------------------------------
    if q.thesis_falsifiers:
        lines.extend([
            "### 🛑 Thesis Falsifiers & Invalidation Criteria (Kill-Switches)\n",
            "| ID | Metric / Condition | Threshold | Source Reference | คำอธิบาย |",
            "|---|---|---|---|---|",
        ])
        for tf in q.thesis_falsifiers:
            th_str = f"{tf.threshold_value}" if tf.threshold_value is not None else "N/A"
            ref_str = f"`{tf.source_ref}`" if tf.source_ref else "N/A"
            lines.append(f"| `{tf.falsifier_id}` | {tf.metric_name}: {tf.condition} | {th_str} | {ref_str} | {tf.narrative_explanation} |")
        lines.append("")


def _add_sector_kpis(q: QuantSignals, lines: List[str]) -> None:
    if q.sector_kpis:
        kpis_list = (
            q.sector_kpis.get("kpis", [])
            if isinstance(q.sector_kpis, dict)
            else (q.sector_kpis if isinstance(q.sector_kpis, list) else [])
        )
        if kpis_list:
            lines.extend([
                "### 🏭 Sector-Specific Operating KPIs\n",
                "| KPI / Metric | Value | Reference / Benchmark |",
                "|---|---|---|",
            ])
            for kpi in kpis_list:
                name = kpi.get("name") if isinstance(kpi, dict) else getattr(kpi, "name", "")
                val = kpi.get("value") if isinstance(kpi, dict) else getattr(kpi, "value", None)
                unit = (kpi.get("unit") if isinstance(kpi, dict) else getattr(kpi, "unit", "")) or ""
                bench = (
                    kpi.get("benchmark")
                    if isinstance(kpi, dict)
                    else getattr(kpi, "benchmark", getattr(kpi, "benchmark_reference", None))
                )
                ref_val = f"{bench}" if bench is not None else "N/A"
                val_str = f"{val}{unit}" if val is not None else "N/A"
                lines.append(f"| **{name}** | {val_str} | {ref_val} |")
            lines.append("")


def _add_figures_and_estimates(q: QuantSignals, currency_label: str, lines: List[str]) -> None:
    lines.extend([
        "### 📈 Growth Signals\n",
        f"- Revenue Growth YoY: {_fmt(q.revenue_growth_yoy_pct)}%",
        f"- Net Income Growth YoY: {_fmt(q.net_income_growth_yoy_pct)}%",
        "",
        "### 🎁 Dividend Quality & Shareholder Yield\n",
        f"- Dividend Yield: {_fmt(q.dividend_yield_pct)}%",
        f"- Net Buyback Yield: {_fmt(q.net_buyback_yield_pct)}%",
        f"- **Net Shareholder Yield:** **{_fmt(q.net_shareholder_yield_pct)}%** (Dividend + Buyback - Dilution)",
        f"- Payout Ratio: {_fmt(q.payout_ratio_pct)}%",
        "> ข้อควรระวัง: หุ้นที่มี Payout Ratio สูงเกิน 100% อาจเป็น Value Trap หรือมีความเสี่ยงในการลดการจ่ายปันผล\n",
        "",
        "### 💵 Cash Flow & Capital Quality\n",
        f"- FCF Yield: {_fmt(q.fcf_yield_pct)}%",
        f"- FCF Margin: {_fmt(q.fcf_margin_pct)}%",
        f"- ROIC: {_fmt(q.roic_pct)}%",
        f"- OCF / Net Income: {_fmt(q.ocf_to_net_income)}",
        f"- FCF Quality Score: {_fmt(q.fcf_quality_score)} / 100",
        f"- Debt Quality Score: {_fmt(q.debt_quality_score)} / 100",
        "",
        "### ⚠️ Solvency (Risk Gate — ไม่รวมใน Composite Score)\n",
        f"- Solvency Score: {_fmt(q.solvency_score)} / 100",
        f"- D/E Ratio: {_fmt(q.de_ratio_pct)}%",
        f"- Current Ratio: {_fmt(q.current_ratio)}x",
        "",
        "### 👥 Peer/Sector Comparison (Contextual — ไม่รวมใน Composite Score)\n",
        f"- Peer Sector: {_fmt(q.peer_sector)}",
        f"- Peer Relative Score: {_fmt(q.peer_relative_score)} / 100",
        f"- P/E vs Peer Median: {_fmt(q.pe_vs_peer_avg_pct)}%",
        f"- Peer Count: {_fmt(q.peer_count)}",
        "",
        "### ⏳ Historical Price Context (ไม่ใช่ Valuation Multiple — ไม่รวมใน Composite Score)\n",
        f"- Price Percentile (5Y): {_fmt(q.price_percentile_5y) + ('%' if q.price_percentile_5y is not None else '')}",
        f"- Price Z-Score (5Y): {_fmt(q.price_zscore_5y)}",
        "",
        "### 🚀 Earnings Momentum & Revisions (Contextual — ไม่รวมใน Composite Score)\n",
        f"- Earnings Momentum Score: {_fmt(q.earnings_momentum_score)} / 100",
        f"- EPS Revision Net (30D): {_fmt(q.eps_revision_net_30d)}",
        f"- EPS Estimate Change (30D): {_fmt(q.eps_estimate_change_30d_pct)}%",
        "",
        "### 💧 Trading Liquidity\n",
        f"- ADTV (Average Daily Trading Value): {_fmt_large(q.adtv_local_currency, currency_label)}",
        "",
    ])


def _add_data_quality(q: QuantSignals, lines: List[str]) -> None:
    if q.data_quality_flags:
        issues = []
        data_gaps = []
        assumptions = []
        info_flags = []

        for flag in q.data_quality_flags:
            cat = categorize_equity_flag(flag)
            line = _translate_flag(flag)
            if cat == EquityFlagCategory.ISSUE:
                issues.append(line)
            elif cat == EquityFlagCategory.DATA_GAP:
                data_gaps.append(line)
            elif cat == EquityFlagCategory.ASSUMPTION:
                assumptions.append(line)
            else:
                info_flags.append(line)

        lines.append("### ⚠️ Data Quality & Model Notes\n")
        if issues:
            lines.append("#### 🔴 ประเด็นที่ต้องตรวจสอบ (Issues & Inconsistencies)")
            lines.extend(issues)
            lines.append("")
        if data_gaps:
            lines.append("#### 🟡 ข้อจำกัดของข้อมูลตลาด (Market Data Gaps)")
            lines.extend(data_gaps)
            lines.append("")
        if assumptions:
            lines.append("#### ℹ️ สมมติฐานและกรอบการคำนวณ (Model Assumptions & Methodologies)")
            lines.extend(assumptions)
            lines.append("")
        if info_flags:
            lines.append("#### 🟢 ข้อมูลสถานะและการยืนยัน (Informational & Verifications)")
            lines.extend(info_flags)
            lines.append("")


def _add_sentiment(q: QuantSignals, s: Any, lines: List[str]) -> None:
    if has_sentiment(s):
        lines.append("## 📰 Sentiment & Narrative Context\n")
    if has_sentiment(s) and s.key_themes:
        lines.append("**ธีมสำคัญ:** " + ", ".join(s.key_themes))
        lines.append("")
    if s.tail_risks:
        lines.append("**ความเสี่ยงแฝง (Tail Risks):**")
        for risk in s.tail_risks:
            sanitized_risk = risk
            if q.price_percentile_5y is None:
                import re
                sanitized_risk = re.sub(r"\(Price Percentile \d+(\.\d+)?%?\)", "", sanitized_risk)
                sanitized_risk = re.sub(r"Price Percentile \d+(\.\d+)?%?", "สถิติราคาในอดีต (ไม่ผ่าน Quality Check)", sanitized_risk)
                sanitized_risk = re.sub(r"\s+", " ", sanitized_risk).strip()
            lines.append(f"- {sanitized_risk}")
        lines.append("")
    if has_sentiment(s):
        lines.append(f"> {s.sources_summary}\n")


def format_equity_analysis_report(output: MicroQuantOutput) -> str:
    """Build markdown report จาก MicroQuantOutput — ตัวเลขทั้งหมดมาจาก quant_signals โดยตรง (Python)"""
    today = output.analysis_date
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    q = output.quant_signals
    s = output.sentiment_context
    display_name = f"{q.company_name} ({output.ticker})" if q.company_name else output.ticker

    benchmark_label = (getattr(q, "metric_basis", None) or {}).get("beta_benchmark") or (
        "^SET.BK" if output.market == "TH" else "^GSPC"
    )
    currency_label = "THB" if output.market == "TH" else "USD"
    cur = "฿" if output.market == "TH" else "$"  # price-level figures are in the listing currency

    lines = [
        "---",
        "schema_version: 2",
        f"title: {output.ticker} Equity Analysis {today}",
        "entity_type: equity_analysis",
        f"ticker: {output.ticker}",
        f"market: {output.market}",
        f"date: {today}",
        f"last_updated: {now}",
        f"generated_by: {output.generated_by}",
        f"tags: [stock_analysis, {output.ticker.lower()}, market_{output.market.lower()}, equity_quant]",
        "---\n",
        f"# 📊 บทวิเคราะห์เชิงปริมาณ: {display_name} ({output.market}) — {today}\n",
    ]

    if q.atomic_market_snapshot:
        snap = q.atomic_market_snapshot
        lines.extend([
            f"> **Analysis Price:** **{cur}{_fmt(snap.analysis_price)}** (as of {snap.analysis_price_as_of}, Source: `{snap.price_source}` | Sync: `{snap.price_sync_status}`)",
            f"> **Market Cap:** {_fmt_large(snap.market_cap, currency_label)} | **Shares Outstanding:** {_fmt_large(snap.shares_outstanding, '')}",
        ])
        if snap.price_sync_status == "quote_ohlcv_mismatch":
            lines.append(f"> ⚠️ **Price Synchronization Warning:** Live quote mismatch detected. Analysis strictly bound to EOD unadjusted Close ({cur}{snap.latest_ohlcv_close:.2f} as of {snap.latest_ohlcv_date}).")
    if has_sentiment(s):
        lines.append(f"> **Market Sentiment:** {_SENTIMENT_LABELS.get(s.market_sentiment, s.market_sentiment)}")
    lines.extend([
        f"> **ประเมินเมื่อ (Evaluated At):** {q.evaluated_at}\n",
    ])

    # -------------------------------------------------------------
    # 🏆 Institutional 4-Pillar Scorecard & Action Stance
    # -------------------------------------------------------------
    _add_scorecard(q, lines)

    # -------------------------------------------------------------
    # 💼 Portfolio Position & Sizing Context
    # -------------------------------------------------------------
    _add_position_and_changes(output, cur, lines)

    if q.dcf_discrepancy_warning:
        lines.extend([
            f"> ⚠️ **คำเตือน Valuation Discrepancy:** {q.dcf_discrepancy_warning}\n",
        ])

    lines.extend([
        f"## 🏆 Composite Score: {_fmt(q.composite_score)} / 100\n",
        "> Weighted: Value 25% + Quality 25% + Growth 25% + Momentum 15% + Dividend 10%\n",
        "## 🔢 Quant Signals (Deterministic — คำนวณจาก Python ล้วน)\n",
        "| Metric | Value | หมายเหตุ |",
        "|---|---|---|",
        f"| **Value Score** | {_fmt(q.value_score)} | 0-100, ยิ่งสูงยิ่งถูก (Valuation) |",
        f"| **Quality Score** | {_fmt(q.quality_score)} | 0-100, ยิ่งสูงยิ่งมีคุณภาพกิจการดี |",
        f"| **Growth Score** | {_fmt(q.growth_score)} | 0-100, จาก Revenue/Net Income Growth YoY |",
        f"| **Momentum Score** | {_fmt(q.momentum_score)} | 0-100, วัดความแรงขาขึ้นเชิงเทคนิค |",
        f"| **Dividend Score** | {_fmt(q.dividend_score)} | 0-100 |",
        f"| **Beta** | {_fmt(q.beta)} | เทียบ {benchmark_label} |",
        f"| **Volatility (Annualized)** | {_fmt(q.volatility_pct)}% | |",
        f"| **Max Drawdown** | {_fmt(q.mdd_pct)}% | |",
        f"| **Price Percentile (5Y)** | {_fmt(q.price_percentile_5y)}{'%' if q.price_percentile_5y is not None else ''} | เทียบการกระจายราคา 5 ปี |",
        f"| **Price Z-Score (5Y)** | {_fmt(q.price_zscore_5y)} | |",
        "",
        "### 🎯 Price Target Outlook (Consensus)\n",
        f"- Consensus Target Upside (mean): {_fmt(q.upside_pct)}%",
        f"- Target Downside: {_fmt(q.downside_pct)}%",
    ])
    ref_price = q.raw_analysis_price or (q.atomic_market_snapshot.analysis_price if q.atomic_market_snapshot else None)
    if q.reverse_dcf_result and getattr(q.reverse_dcf_result, "consensus_target_price", None) is not None:
        rd_cons = q.reverse_dcf_result
        cons_mean = rd_cons.consensus_target_price
        cons_upside_str = ""
        if ref_price and ref_price > 0:
            cons_upside_pct = round(((cons_mean - ref_price) / ref_price) * 100.0, 1)
            cons_upside_str = f" (Upside: {cons_upside_pct:+.1f}%)"
        range_parts = []
        if getattr(rd_cons, "consensus_target_low", None) is not None and getattr(rd_cons, "consensus_target_high", None) is not None:
            range_parts.append(f"Range: {cur}{rd_cons.consensus_target_low:,.2f} - {cur}{rd_cons.consensus_target_high:,.2f}")
        if getattr(rd_cons, "analyst_count", None):
            range_parts.append(f"{rd_cons.analyst_count} analysts")
        meta_str = f" | {' | '.join(range_parts)}" if range_parts else ""
        lines.append(f"- **Consensus Target Mean:** **{cur}{cons_mean:,.2f}**{cons_upside_str}{meta_str}")
    lines.append("")

    # -------------------------------------------------------------
    # 🩺 Piotroski F-Score Breakdown
    # -------------------------------------------------------------
    _add_piotroski(q, lines)

    # -------------------------------------------------------------
    # 🎯 5-Year Explicit DCF & Reverse DCF
    # -------------------------------------------------------------
    _add_reverse_dcf(q, currency_label, cur, lines, ref_price)

    # -------------------------------------------------------------
    # 📊 Tactical Setup & S/R Plan
    # -------------------------------------------------------------
    _add_setup_insiders_falsifiers(q, cur, lines)

    # -------------------------------------------------------------
    # 🏭 Sector-Specific Operating KPIs
    # -------------------------------------------------------------
    _add_sector_kpis(q, lines)
    _add_figures_and_estimates(q, currency_label, lines)
    _add_data_quality(q, lines)
    _add_sentiment(q, s, lines)

    from_sec = any(f.startswith(("accounts_from_sec:", "one_off_gain")) for f in q.data_quality_flags or [])
    sources = "Yahoo Finance และงบที่บริษัทยื่นต่อ SEC" if from_sec else "Yahoo Finance"

    lines.extend([
        "## 📝 บทวิเคราะห์ (Narrative)\n",
        output.narrative_analysis,
        "",
        "## 🎯 Base Case Summary\n",
        output.base_case_summary,
        "",
        "## Related\n",
        f"- {output.ticker}",
        "",
        "## หมายเหตุ\n",
        f"> ตัวเลข Quant Signals ทั้งหมดคำนวณแบบ Deterministic จาก {sources} — LLM ไม่มีส่วนในการคำนวณตัวเลข",
        "> ใช้ประกอบการวิเคราะห์เท่านั้น ไม่ใช่คำแนะนำการลงทุน",
        "",
    ])

    return "\n".join(lines)
