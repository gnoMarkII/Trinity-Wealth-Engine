"""The facts the system writes itself, for the page and for the AI. All figures are made up."""
import pytest

from core.equity_analytics.reader_notes import things_to_know, told_to_the_writer


@pytest.mark.parametrize("figures, said", [
    ({"operating_margin_without_one_off_gain": {"value_pct": 17.5}}, "17.5%"),
    ({"reverse_dcf_result": {"normalized_mid_cycle_ebit_margin_pct": 21.4, "intrinsic_value_at_peak_margin": 212.34}}, "212.34 ดอลลาร์"),
    ({"tactical_setup": {"pullback_entry_status": "below_stop", "invalidation_stop_loss": 100.0, "current_price": 98.0}}, "หลุดแนวรับสำคัญ 100.00 ดอลลาร์ ไปแล้ว"),
    ({"insider_conviction": {"unflagged_s_count_90d": 28, "unflagged_s_value_usd": 55_000_000.0}}, "28 รายการ รวม 55.00 ล้านดอลลาร์"),
    ({"market": "TH", "reverse_dcf_result": {"bank_value_basis": {"values_disagree": True, "value_on_average_roe": 17.5}}}, "17.50 บาท"),
    ({"reverse_dcf_result": {"alternative_withheld_reason": "กำไรสูงมาก"}}, "เพราะกำไรสูงมาก"),
    ({"data_quality_flags": ["non_actionable_dcf:valuation"]}, "เพียงประกอบ"),
])
def test_what_a_reader_has_to_know(figures, said):
    found = things_to_know(figures)
    assert len(found) == 1 and said in found[0]
    assert found[0] in told_to_the_writer(figures)


@pytest.mark.parametrize("figures", [
    {},
    {"reverse_dcf_result": None, "tactical_setup": {"pullback_entry_status": "in_buy_zone", "invalidation_stop_loss": 90.0, "current_price": 98.0}},
    {"insider_conviction": {"unflagged_s_count_90d": 3, "unflagged_s_value_usd": 900_000.0}},
    {"reverse_dcf_result": {"bank_value_basis": {"values_disagree": False, "value_on_average_roe": 17.5}}},
])
def test_an_ordinary_stock_has_nothing_to_warn_about(figures):
    assert things_to_know(figures) == []


def test_the_writer_is_told_on_which_side_the_price_stands():
    figures = {
        "deterministic_scorecard": {"action_stance": "HOLD_WAIT"}, "reverse_dcf_result": {"mos_entry_price_today": 76.97},
        "tactical_setup": {"current_price": 120.0, "pullback_entry_status": "between_zone_and_target", "buy_zone_min": 104.0, "buy_zone_max": 111.5},
    }
    assert told_to_the_writer(figures) == [
        "คำแนะนำของระบบคือ “ถือหรือรอ”",
        "ราคาตอนนี้ 120.00 ดอลลาร์",
        "จุดซื้อที่ปลอดภัยคือ 76.97 ดอลลาร์ (ต่ำกว่ามูลค่าวันนี้ 15%) ราคาตอนนี้สูงกว่าจุดนี้ 55.9%",
        "ราคายังไม่ลงมาถึงโซนเข้าซื้อเชิงเทคนิค 104.00 ดอลลาร์ ถึง 111.50 ดอลลาร์",
    ]


def test_the_writer_is_told_how_a_bank_is_valued_and_that_a_stock_is_cyclical():
    bank = {"reverse_dcf_result": {
        "alternative_intrinsic_value": 24.0, "alternative_target_price_12m": 25.5, "bank_value_basis": {"value_low": 20.0, "value_high": 28.0},
    }}
    assert "24.00 ดอลลาร์ (ช่วง 20.00 ดอลลาร์ ถึง 28.00 ดอลลาร์) และราคาเป้าหมาย 12 เดือนคือ 25.50 ดอลลาร์" in told_to_the_writer(bank)[0]
    assert "หุ้นวัฏจักร" in told_to_the_writer({"cyclical_business": {"times_margin_fell_hard": 3, "profit_now": "above_usual"}})[0]


def test_the_writer_need_not_look_for_the_main_figures():
    told = told_to_the_writer({
        "raw_analysis_price": 120.0,
        "reverse_dcf_result": {"intrinsic_value_today": 90.55, "target_price_12m": 97.32, "upside_12m_pct": -18.9, "net_debt": 8_872_000_000.0},
        "insider_conviction": {"data_status": "partial", "open_market_p_count_90d": 0, "open_market_s_count_90d": 19, "rule_10b5_1_s_count_90d": 12},
    })
    assert told == [
        "ราคาตอนนี้ 120.00 ดอลลาร์ มูลค่าวันนี้ 90.55 ดอลลาร์ ราคาเป้าหมาย 12 เดือน 97.32 ดอลลาร์ (Upside -18.9%)",
        "บริษัทมีหนี้สุทธิ (หนี้มากกว่าเงินสด) 8.87 พันล้าน",
        "ใน 90 วัน คนในบริษัทซื้อ 0 รายการ ขาย 19 รายการ (เป็นการขายตามแผนที่ตั้งไว้ล่วงหน้า 12 รายการ) แต่ข้อมูลยังไม่ครบ",
    ]
    assert "ไม่มีข้อมูล" in told_to_the_writer({"insider_conviction": {"data_status": "unavailable"}})[0]
    unplanned = told_to_the_writer({"insider_conviction": {"data_status": "available", "open_market_s_count_90d": 6}})
    assert unplanned == ["ใน 90 วัน คนในบริษัทซื้อ 0 รายการ ขาย 6 รายการ (ไม่มีรายการใดระบุว่าขายตามแผนที่ตั้งไว้ล่วงหน้า)"]
