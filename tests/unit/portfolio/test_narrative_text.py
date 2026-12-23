"""The written plan says the plan's own amounts, units and risks."""
from decimal import Decimal as D
from types import SimpleNamespace as NS

import pytest

from core.portfolio.sector_taxonomy import industries_named
from core.portfolio_advisory.models import AdvisoryActionCode as Code
from core.portfolio_advisory.models import LotSizingBreakdown
from core.portfolio_advisory.narrative_text import order_size_text, strength_text, with_order_sizes, without_internal_names
from core.portfolio_advisory.narrative_validator import validate_advisory_narrative_consistency


def _item(symbol, kind="Stock", action=Code.TRIM_OVERWEIGHT, lot=None, **extra):
    fields = dict(
        symbol=symbol, asset_name=symbol, asset_type=kind, action_code=action, lot_sizing=lot,
        action_rationale="สัดส่วน (13.6%) แนะนำทยอยปรับลดสัดส่วนลง 3.3%", current_units=D("4098.4468"),
        current_price_native=D("18.7959"), current_value_thb=D("77034"), weight_drift_pct=D("8.6"),
        conditional_buy_zone_min=None, conditional_buy_zone_max=None, core_conviction_score=None, price_stage=None,
    )
    return NS(**{**fields, **extra})


def _lot(market="GLOBAL", thb="18679.08", native=None, currency="THB", **units):
    return LotSizingBreakdown(market=market, amount_thb=D(thb), amount_native=D(native or thb), native_currency=currency, **units)


FUND = _item("SCBGVALUE(E)", "Fund", lot=_lot(whole_shares=993, fractional_shares=D("993.7848")))
GOLD = _item("GOLD-99.99", "Gold", lot=_lot(thb="54905.17", whole_shares=0, fractional_shares=D("0.4476")), current_units=D("1"))


@pytest.mark.parametrize(("item", "text"), [
    (FUND, "ขายราว 18,679.08 บาท (993.7848 หน่วย)"),
    (GOLD, "ขายราว 54,905.17 บาท (0.4476 ออนซ์, 44.8% ของทองที่ถือ)"),
    (_item("GLD", "ETF", lot=_lot(fractional_shares=D("3"))), "ขายราว 18,679.08 บาท (3 หน่วย)"),
    (_item("ON", action=Code.ACCUMULATE_NOW, lot=_lot("TH", "13200", board_lot_shares=1200, odd_lot_shares=50)),
     "ซื้อราว 13,200.00 บาท (1,200 หุ้น + 50 หุ้นเศษ)"),
    (_item("CSL", action=Code.ACCUMULATE_ON_DIP, lot=_lot("US", "7147.78", "209.92", "USD", whole_shares=0, fractional_shares=D("0.5306"))),
     "ซื้อราว $209.92 (0.5306 หุ้น)"),
    (_item("NVDA"), ""),
])
def test_order_size_uses_the_unit_of_the_asset(item, text):
    assert order_size_text(item) == text


def test_missing_sizes_and_orders_are_added_once():
    lines = with_order_sizes(["TRIM_OVERWEIGHT: SCBGVALUE(E) ลดสัดส่วนลง 3.3%"], [FUND, GOLD], add_missing=True)
    assert lines[0].endswith("ยอดตามแผน: SCBGVALUE(E) ขายราว 18,679.08 บาท (993.7848 หน่วย)")
    assert len(lines) == 2 and lines[1].startswith("[TRIM_OVERWEIGHT] GOLD-99.99") and "54,905.17 บาท" in lines[1]
    assert with_order_sizes(lines, [FUND, GOLD], add_missing=True) == lines
    assert with_order_sizes(["ไม่มีหุ้นที่รอซื้อ"], [FUND], add_missing=False) == ["ไม่มีหุ้นที่รอซื้อ"]


def test_strength_tells_the_real_price_trend():
    assert strength_text(_item("PYPL", core_conviction_score=D("8.1"), price_stage="STAGE_3_DISTRIBUTION")) == "คะแนน Conviction 8.1/10 (แนวโน้มราคา: เริ่มอ่อนแรง)"
    assert "ยังไม่มีข้อมูลแนวโน้มราคา" in strength_text(_item("AAA", core_conviction_score=D("9")))
    assert "None" not in strength_text(_item("FUND-A", "Fund", Code.LET_WINNER_RUN))


def test_names_of_data_fields_are_taken_out():
    assert without_internal_names("ไม่ป้องกันค่าเงิน (FOREIGN_UNHEDGED) อยู่ที่ 16.0%") == "ไม่ป้องกันค่าเงิน อยู่ที่ 16.0%"
    assert without_internal_names("กลุ่ม FOREIGN_UNHEDGED 16%") == "กลุ่ม กองทุนที่ไม่ป้องกันค่าเงิน 16%"
    assert without_internal_names("TRIM_OVERWEIGHT: GOLD-99.99") == "TRIM_OVERWEIGHT: GOLD-99.99"


def _errors(field, text, crowded=()):
    report = NS(
        holdings_advisory=[FUND, GOLD, _item("NVDA", action=Code.HOLD_WITHIN_BAND)], quarantined_holdings=[], macro_regime_summary=None,
        cash_plan=NS(cash_thb_available=D("0"), cash_usd_available=D("210.16"), usd_thb_fx_rate=D("34.05")),
        risk_radar=NS(sector_crowding={name: D("35") for name in crowded}),
    )
    return validate_advisory_narrative_consistency({field: [text]}, report)[1]


@pytest.mark.parametrize(("text", "ok"), [
    ("TRIM_OVERWEIGHT: SCBGVALUE(E) ขาย 18,679.08 บาท (993.7848 หน่วย) ลดสัดส่วนลง 3.3%", True),
    ("TRIM_OVERWEIGHT: SCBGVALUE(E) ขายราว 18,700 บาท", True),
    ("TRIM_OVERWEIGHT: SCBGVALUE(E) ขายราว 28,679 บาท", False),
    ("TRIM_OVERWEIGHT: SCBGVALUE(E) ขาย 500 หน่วย", False),
    ("TRIM_OVERWEIGHT: SCBGVALUE(E) ขายลดสัดส่วนลง 5.5%", False),
    ("TRIM_OVERWEIGHT: GOLD-99.99 ขาย 0.4476 ออนซ์", True),
    ("TRIM_OVERWEIGHT: GOLD-99.99 ขาย 0.9 ออนซ์", False),
    ("TRIM_OVERWEIGHT: ขาย SCBGVALUE(E) และ GOLD-99.99 รวม 73,584 บาท", True),
    ("HOLD_WITHIN_BAND: NVDA รอซื้อ $500", False),
    ("ลดถัง 'กองหน้าขับเคลื่อน 10 ล้าน' ตามเป้า", True),
])
def test_order_numbers_must_come_from_the_plan(text, ok):
    errors = _errors("immediate_action_playbook", text)
    assert (not errors) is ok, errors


@pytest.mark.parametrize(("text", "crowded", "ok"), [
    ("พอร์ตอ่อนไหวต่อความผันผวนของกลุ่ม IT สูงเกินไป", (), False),
    ("พอร์ตอ่อนไหวต่อความผันผวนของกลุ่ม IT สูงเกินไป", ("Information Technology",), True),
    ("หุ้นกลุ่มเทคโนโลยีกระจุกตัวสูง", (), False),
    ("Information Technology กระจุกตัวในระดับสูง", (), False),
    ("กลุ่มเทคโนโลยี 23.0% ยังไม่สูงเกินไป", (), True),
    ("กลุ่มเทคโนโลยี 23.0% เป็นกลุ่มที่ใหญ่ที่สุด", (), True),
    ("กลุ่มเทคโนโลยีมี Valuation สูงเกินไป", (), True),
    ("สามรายการแรกกระจุกตัวสูง 48.7%", (), True),
])
def test_an_industry_below_the_warning_level_is_not_too_large(text, crowded, ok):
    errors = _errors("what_concerns_me", text, crowded)
    assert (not errors) is ok, errors


def test_everyday_words_are_not_industries():
    assert industries_named("นโยบายการเงินและ it is fine ในกลุ่มอุตสาหกรรมที่ถือ") == set()
    assert industries_named("หุ้นกลุ่มพลังงาน และ Health Care") == {"Energy", "Health Care"}
