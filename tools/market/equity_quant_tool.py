"""Single @tool ที่รวบรวม Equity Quant Signals ทั้งหมดแบบ deterministic — ผูกกับ equity_quant agent
ตัวเดียว มิเรอร์ evaluate_macro_matrix (tools/macro/evaluation.py) ที่เป็น tool เดียวของ macro_quant

ไม่มี field ตัวเลขไหนใน output มาจากการตัดสินใจของ LLM — LLM ที่ผูกกับ tool นี้มีหน้าที่แค่ตีความ
ticker/market จาก instruction แล้วส่งต่อผลลัพธ์ดิบกลับไปเท่านั้น (ดู prompts/skills/equity_quant/SKILL.md)
"""
from datetime import datetime, timezone
from typing import Literal

from langchain_core.tools import tool

from core.logger import get_logger
from schemas.micro_quant_schemas import QuantSignalsFailureResult
from tools.market.company_data.yearly_margins import cycle_margin
from tools.market.equity_analysis.assemble import assemble
from tools.market.equity_analysis.basis import work_out_basis
from tools.market.equity_analysis.earning_power import find_earning_power
from tools.market.equity_analysis.inputs import fetch_company, fetch_prices, fetch_surroundings
from tools.market.equity_analysis.outlook import look_ahead
from tools.market.equity_analysis.quality import judge_quality
from tools.market.equity_analysis.scores import score
from tools.market.equity_analysis.valuation import work_out_value

log = get_logger(__name__)


@tool
def compute_equity_quant_signals(ticker: str, market: Literal["TH", "US"] = "US") -> str:
    """คำนวณ Quant Signals ของหุ้นรายตัวแบบ deterministic ทั้งหมด — 5 Pillars: Value/Quality/Growth/
    Momentum/Dividend (รวมเป็น Composite Score เดียว) บวก Solvency (Risk Gate แยก) และ Trading Liquidity

    [Usage/When to use]
    ใช้เมื่อต้องการวิเคราะห์เชิงปริมาณของหุ้นรายตัว 1 ตัวแบบสถาบัน — ครอบคลุมการประเมินมูลค่า (Value),
    คุณภาพกิจการ (Quality), การเติบโต (Growth), โมเมนตัมราคา (Momentum), ปันผล (Dividend),
    ความแข็งแรงทางการเงิน (Solvency), สภาพคล่องการซื้อขาย (Trading Liquidity), ความผันผวน
    (Beta/Volatility/MDD) และเป้าหมายราคานักวิเคราะห์ (Upside/Downside) — ทุกค่าคำนวณจาก Python
    ล้วนๆ ไม่มีการประเมินเชิงอัตวิสัย

    [Caution]
    - ค่าที่เป็น None หมายถึงข้อมูลไม่พอ/ไม่มีจริงจาก Yahoo Finance (พบบ่อยกับหุ้นไทยที่ไม่มี
      analyst target price) หรือหุ้นเพิ่ง IPO ที่มีราคาย้อนหลังไม่ถึง 45 วันทำการ — ห้ามเดาแทนค่า None
    - momentum_score วัด 'ความแรงของโมเมนตัมขาขึ้นเชิงเทคนิค' (momentum-chasing) ไม่ใช่คำแนะนำซื้อ
    - dividend_score สูงอาจเป็น 'Value Trap' (ราคาร่วงหนักทำให้ yield ดูสูงลวงตา) ต้องดู payout_ratio ประกอบ
    - solvency_score เป็น Risk Gate แยก ไม่ถูกรวมใน composite_score — ต้องพิจารณาเป็นตัวชี้วัดความเสี่ยง
      leverage แยกต่างหากเสมอ ไม่ใช่ตัวชี้วัดผลตอบแทน
    - adtv_local_currency เป็นสกุลเงินท้องถิ่น (THB สำหรับ TH, USD สำหรับ US) ห้ามเทียบข้าม market ตรงๆ
    - Beta ของหุ้นไทยเทียบกับ ^SET.BK (SET Index; ถ้าไม่มีราคาย้อนหลังใช้ TDEX.BK แทนพร้อม flag) ส่วนหุ้นสหรัฐฯ เทียบกับ ^GSPC (S&P 500)
    - peer_relative_score เทียบ P/E กับ peer ใน sector เดียวกัน (US เท่านั้นตอนนี้) เป็น Contextual
      ไม่รวมใน composite_score — ต้องมี peer ที่ดึงข้อมูลสำเร็จ ≥2 ตัวถึงจะคำนวณได้
    - price_percentile_5y เป็น percentile ของ 'ราคา' ไม่ใช่ Valuation Multiple — Contextual เท่านั้น
    - earnings_momentum_score มาจากการปรับประมาณการกำไรของนักวิเคราะห์ 30 วันล่าสุด — Contextual เท่านั้น
    - คืนค่าเป็น JSON string ของ QuantSignals — ส่งต่อกลับไปตรงๆ ห้ามแก้ไขตัวเลขในนั้น

    Args:
        ticker (str): Ticker symbol เช่น 'AAPL', 'PTT' (ห้ามมี .BK suffix — ระบบจะเติมให้)
        market (Literal["TH","US"]): 'TH' สำหรับหุ้นไทย (SET) หรือ 'US' สำหรับหุ้นอเมริกา (default)

    Returns:
        str: JSON string ของ EquityQuantSignals ที่คำนวณแบบ deterministic หรือข้อความ Error.
    """
    try:
        company = fetch_company(ticker, market)
        prices = fetch_prices(company)
        basis = work_out_basis(company, prices)
        around = fetch_surroundings(company, prices, basis.info, basis.price, basis.judged_pe)
        scores = score(market, basis, prices, around)
        quality = judge_quality(company, basis)
        power = find_earning_power(basis, scores, quality, around)
        value = work_out_value(company, basis, prices, around, quality, power, cycle_margin)
        outlook = look_ahead(basis, around, scores, value.reverse)
        signals = assemble(company, basis, prices, around, scores, quality, power, value, outlook)
        return signals.model_dump_json()
    except Exception as e:
        log.warning("compute_equity_quant_signals failed for %s (%s): %s", ticker, market, e)
        failure_dto = QuantSignalsFailureResult(
            run_status="error",
            ticker=ticker,
            market=market,
            error_code="QUANT_EXECUTION_ERROR",
            error_message=str(e),
            data_quality_flags=["execution_exception"],
            evaluated_at=datetime.now(timezone.utc).isoformat(),
        )
        return failure_dto.model_dump_json()
