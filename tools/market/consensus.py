from datetime import datetime
from langchain_core.tools import tool
from core.company_data.models import Part
from core.logger import get_logger
from tools.market.asset_resolver import resolve_asset
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_facts_source import note_when_old
from tools.market.latest_price import get_latest_price
from .core import Market, _currency_for, _fmt_number
from core.portfolio.security_identity import bare_symbol

log = get_logger(__name__)

@tool
def ingest_stock_consensus(ticker: str, market: Market = "US") -> str:
    """ดึงมุมมองนักวิเคราะห์ (Analyst Consensus) ของหุ้นรายตัวจาก Yahoo Finance (รองรับ TH/US)

    [Usage/When to use]
    ใช้เมื่อต้องการทราบมุมมองนักวิเคราะห์, ราคาเป้าหมาย (ต่ำ/เฉลี่ย/สูง), คำแนะนำ (Buy/Sell), หรือจำนวนนักวิเคราะห์
    - คำค้นที่เกี่ยวข้อง: "นักวิเคราะห์", "ราคาเป้าหมาย", "คำแนะนำ"

    [Caution]
    - หุ้นไทย (TH) อาจไม่มีข้อมูล Analyst Consensus ครบถ้วนจาก Yahoo Finance
    - เครื่องมือนี้แค่ส่งคืนข้อความ Markdown (ไม่บันทึกไฟล์เอง)

    Args:
        ticker (str): Ticker symbol เช่น 'AAPL', 'PTT' (ห้ามมี .BK suffix — ระบบจะเติมให้)
        market (Market): 'TH' สำหรับหุ้นไทย (SET) หรือ 'US' สำหรับหุ้นอเมริกา (default)

    Returns:
        str: รายงาน Analyst Consensus ในรูปแบบ Markdown พร้อม YAML Frontmatter หรือข้อความ Error.
    """
    try:
        resolved = resolve_asset(ticker, market_hint=market)
        display_sym = bare_symbol(resolved.raw_symbol)
        yf_sym = resolved.provider_symbol
        currency = _currency_for(market)
        today = datetime.now().strftime("%Y-%m-%d")
        now_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            company = get_company_data().get(yf_sym, Part.PROFILE)
            info = company.content
        except Exception as e:
            log.warning("yfinance fetch failed | %s (%s): %s", display_sym, market, e)
            return f"ERROR: ไม่สามารถดึงข้อมูล {display_sym} ({market}) ได้: {e}"

        if not info or info.get("quoteType") is None:
            return f"ERROR: ไม่พบข้อมูลสำหรับ ticker '{display_sym}' market={market} — ตรวจสอบว่า Symbol ถูกต้อง"

        target_low = _fmt_number(info.get("targetLowPrice"), fmt=",.2f", suffix=f" {currency}")
        target_mean = _fmt_number(info.get("targetMeanPrice"), fmt=",.2f", suffix=f" {currency}")
        target_high = _fmt_number(info.get("targetHighPrice"), fmt=",.2f", suffix=f" {currency}")
        _cur_raw = get_latest_price(yf_sym)
        current_price = _fmt_number(_cur_raw, fmt=",.2f", suffix=f" {currency}")
        recommendation = (info.get("recommendationKey") or "N/A").upper()
        num_analysts = info.get("numberOfAnalystOpinions")
        num_analysts_str = str(num_analysts) if num_analysts is not None else "N/A"

        _mean_raw = info.get("targetMeanPrice")
        if _cur_raw and _mean_raw and float(_cur_raw) != 0:
            _upside_val = (float(_mean_raw) - float(_cur_raw)) / float(_cur_raw) * 100
            upside_pct = f"{_upside_val:+.1f}%"
        else:
            upside_pct = "N/A"

        short_name = info.get("shortName") or display_sym

        md_lines = [
            "---",
            "schema_version: 2",
            f"title: {display_sym} Analyst Consensus {today}",
            "entity_type: Analyst_Consensus",
            f"ticker: {display_sym}",
            f"market: {market}",
            f"date: {today}",
            f"last_updated: {now_time}",
            f"tags: [analyst_consensus, {display_sym.lower()}, market_{market.lower()}, stock_analysis]",
            "---",
            "",
            f"# มุมมองนักวิเคราะห์: {short_name} ({display_sym}, {market})",
            "",
            "## Analyst Consensus",
            "",
            "| รายการ | ค่า | ความหมาย |",
            "|--------|-----|---------|",
            f"| **ราคาปัจจุบัน** | {current_price} | ราคาตลาดล่าสุด |",
            f"| **Target Low** | {target_low} | ราคาเป้าหมายต่ำสุดของนักวิเคราะห์ |",
            f"| **Target Mean** | {target_mean} | ราคาเป้าหมายเฉลี่ยของนักวิเคราะห์ |",
            f"| **Upside to Target** | {upside_pct} | % จากราคาปัจจุบันถึง Target Mean (+ = Upside, − = Downside) |",
            f"| **Target High** | {target_high} | ราคาเป้าหมายสูงสุดของนักวิเคราะห์ |",
            f"| **Recommendation** | {recommendation} | คำแนะนำรวม (BUY/HOLD/SELL) |",
            f"| **จำนวนนักวิเคราะห์** | {num_analysts_str} คน | จำนวนนักวิเคราะห์ที่ให้ความเห็น |",
            "",
            "## Related",
            "",
            f"- {display_sym}",
            "",
            "## หมายเหตุ",
            "",
            "> ข้อมูลจาก Yahoo Finance — Consensus มาจากนักวิเคราะห์ Wall Street ใช้ประกอบการตัดสินใจเท่านั้น",
            *note_when_old(company),
            "",
        ]

        return "\n".join(md_lines)
    except Exception as exc:
        return f"Error: {exc}"


