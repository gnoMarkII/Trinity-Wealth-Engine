from typing import Optional, Tuple
from langsmith import traceable
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf
from langchain_core.tools import tool
from core.company_data.models import Part
from core.data_health import check
from core.logger import get_logger
from core.retry import with_retry as _with_retry
from schemas.micro_quant_schemas import TacticalSetup
from tools.market.asset_resolver import resolve_asset
from tools.market.company_data.bootstrap import get_company_data
from tools.market.company_facts_source import note_when_old
from tools.market.latest_price import get_latest_price
from tools.market.tactical.breakout import plan_breakout
from tools.market.tactical.levels import read_levels
from tools.market.tactical.pullback import plan_pullback
from tools.market.tactical.volume import _last_bar_is_unclosed, read_volume  # noqa: F401 - others ask this module for the first
from .core import Market, _currency_for, _fmt_number
from core.portfolio.security_identity import bare_symbol

log = get_logger(__name__)

def _summarize_insider_transactions(tk: yf.Ticker) -> str:
    """สรุปการซื้อ/ขายหุ้นของคนวงในใน 6 เดือนล่าสุดจาก insider_transactions"""
    try:
        df = _with_retry(lambda: tk.insider_transactions)
        if df is None or df.empty:
            return "ไม่พบข้อมูล"

        date_col = next((c for c in ["startDate", "Start Date", "Date", "date"] if c in df.columns), None)
        tx_col = next((c for c in ["Transaction", "transaction", "Type", "type"] if c in df.columns), None)

        if date_col:
            cutoff = datetime.now() - timedelta(days=180)
            df = df.copy()
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df[df[date_col] >= cutoff]

        if df.empty:
            return "ไม่มีรายการใน 6 เดือนล่าสุด"

        if tx_col:
            tx_lower = df[tx_col].astype(str).str.lower()
            buys = int(tx_lower.str.contains(r"buy|purchase|acqui", na=False).sum())
            sells = int(tx_lower.str.contains(r"sell|sale|dispos", na=False).sum())
            if buys > sells:
                return f"ซื้อมากกว่าขาย ({buys} ซื้อ / {sells} ขาย — 6 เดือนล่าสุด)"
            if sells > buys:
                return f"ขายมากกว่าซื้อ ({sells} ขาย / {buys} ซื้อ — 6 เดือนล่าสุด)"
            return f"ซื้อและขายเท่ากัน ({buys} รายการ — 6 เดือนล่าสุด)"

        return f"มี {len(df)} รายการใน 6 เดือนล่าสุด (ไม่สามารถแยกประเภทได้)"
    except Exception:
        return "N/A"


@tool
def ingest_stock_momentum(ticker: str, market: Market = "US") -> str:
    """ดึงข้อมูลโมเมนตัมทางเทคนิคและสถิติราคา (Technical & Trading Momentum) จาก Yahoo Finance (รองรับ TH/US)

    [Usage/When to use]
    ใช้เมื่อต้องการวิเคราะห์แนวโน้มราคา ความเคลื่อนไหวของผู้ถือหุ้นใหญ่ และการชอร์ตเซล
    - ครอบคลุม: ราคาล่าสุด, Moving Averages (50D, 200D), High/Low 52 สัปดาห์, % Insider/Institution Hold,
      สรุปซื้อ/ขายของคนวงใน 6 เดือนล่าสุด, Short Ratio, Short % of Float
    - คำค้นที่เกี่ยวข้อง: "โมเมนตัม", "เทคนิค", "กราฟ", "ราคา", "Moving Average", "Insider", "Institution", "Short"

    [Caution]
    - หุ้นไทย (TH) อาจไม่มีข้อมูล Short หรือ Institution ครบถ้วนจาก Yahoo Finance
    - เครื่องมือนี้แค่ส่งคืนข้อความ Markdown (ไม่บันทึกไฟล์เอง)

    Args:
        ticker (str): Ticker symbol เช่น 'AAPL', 'PTT' (ห้ามมี .BK suffix — ระบบจะเติมให้)
        market (Market): 'TH' สำหรับหุ้นไทย (SET) หรือ 'US' สำหรับหุ้นอเมริกา (default)

    Returns:
        str: รายงานโมเมนตัมและสถิติราคาในรูปแบบ Markdown พร้อม YAML Frontmatter หรือข้อความ Error.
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

        short_name = info.get("shortName") or display_sym
        cur = get_latest_price(yf_sym)
        m50 = info.get("fiftyDayAverage")
        m200 = info.get("twoHundredDayAverage")

        current_price = _fmt_number(cur, fmt=",.2f", suffix=f" {currency}")
        ma50 = _fmt_number(m50, fmt=",.2f", suffix=f" {currency}")
        ma200 = _fmt_number(m200, fmt=",.2f", suffix=f" {currency}")
        high52 = _fmt_number(info.get("fiftyTwoWeekHigh"), fmt=",.2f", suffix=f" {currency}")
        low52 = _fmt_number(info.get("fiftyTwoWeekLow"), fmt=",.2f", suffix=f" {currency}")

        signal_parts = []
        if cur and m50:
            signal_parts.append("เหนือ MA50 ✓" if cur > m50 else "ใต้ MA50 ✗")
        if cur and m200:
            signal_parts.append("เหนือ MA200 ✓" if cur > m200 else "ใต้ MA200 ✗")
        signal_str = " | ".join(signal_parts) if signal_parts else "N/A"

        # Insider
        insider_held_raw = info.get("heldPercentInsiders")
        insider_held = _fmt_number(
            insider_held_raw * 100 if insider_held_raw is not None else None,
            fmt=".2f", suffix="%"
        )
        insider_tx_summary = _summarize_insider_transactions(yf.Ticker(yf_sym))

        # Institution & Short Interest
        inst_held_raw = info.get("heldPercentInstitutions")
        inst_held = _fmt_number(
            inst_held_raw * 100 if inst_held_raw is not None else None,
            fmt=".2f", suffix="%"
        )
        short_ratio = _fmt_number(info.get("shortRatio"), fmt=".2f", suffix=" วัน")
        short_pct_raw = info.get("sharesPercentSharesOut")
        short_pct = _fmt_number(
            short_pct_raw * 100 if short_pct_raw is not None else None,
            fmt=".2f", suffix="%"
        )

        md_lines = [
            "---",
            "schema_version: 2",
            f"title: {display_sym} Momentum Insider {today}",
            "entity_type: Stock_Momentum",
            f"ticker: {display_sym}",
            f"market: {market}",
            f"date: {today}",
            f"last_updated: {now_time}",
            f"tags: [stock_momentum, {display_sym.lower()}, market_{market.lower()}, stock_analysis, technical]",
            "---",
            "",
            f"# โมเมนตัมราคาและคนวงใน: {short_name} ({display_sym}, {market})",
            "",
            "## สัญญาณเทคนิค (Technical Signals)",
            "",
            "| ดัชนี | ค่า | ความหมาย |",
            "|-------|-----|---------|",
            f"| **ราคาปัจจุบัน** | {current_price} | ราคาตลาดล่าสุด |",
            f"| **MA50** | {ma50} | ค่าเฉลี่ยเคลื่อนที่ 50 วัน |",
            f"| **MA200** | {ma200} | ค่าเฉลี่ยเคลื่อนที่ 200 วัน |",
            f"| **52W High** | {high52} | ราคาสูงสุดใน 52 สัปดาห์ |",
            f"| **52W Low** | {low52} | ราคาต่ำสุดใน 52 สัปดาห์ |",
            "",
            f"> **สัญญาณ:** {signal_str}",
            "",
            "## ข้อมูลคนวงใน (Insider Activity)",
            "",
            "| รายการ | ค่า |",
            "|--------|-----|",
            f"| **% Insider Hold** | {insider_held} |",
            f"| **ซื้อ/ขาย (6 เดือน)** | {insider_tx_summary} |",
            "",
            "## พฤติกรรมสถาบันและการชอร์ตเซล (Institution & Short Interest)",
            "",
            "| ดัชนี | ค่า | ความหมาย |",
            "|-------|-----|---------|",
            f"| **% Institution Hold** | {inst_held} | สัดส่วนหุ้นที่สถาบัน (กองทุน/บริษัท) ถือครอง — สูง = ความเชื่อมั่นสถาบัน |",
            f"| **Short Ratio** | {short_ratio} | จำนวนวันที่ต้องใช้ปิด Short ทั้งหมด — >5 วัน = ความเสี่ยง Short Squeeze สูง |",
            f"| **Short % of Float** | {short_pct} | % หุ้นที่ถูก Short เทียบหุ้นที่ซื้อขายได้ — >10% = มี Bearish Sentiment สูง |",
            "",
            "## Related",
            "",
            f"- {display_sym}",
            "",
            "## หมายเหตุ",
            "",
            "> ข้อมูลจาก Yahoo Finance — MA = Moving Average | Insider Hold = % หุ้นที่ผู้บริหารถือครอง",
            "> Institution Hold = กองทุน/บริษัทใหญ่ | Short Ratio = Days to Cover | Short % Float = Short Interest",
            *note_when_old(company),
            "",
        ]

        return "\n".join(md_lines)
    except Exception as exc:
        return f"Error: {exc}"


@traceable(run_type="parser")
def compute_tactical_setup(
    ticker: str,
    market: str = "US",
    price_history_df: Optional[pd.DataFrame] = None,
    current_price: Optional[float] = None,
) -> Tuple[TacticalSetup, list[str]]:
    """คำนวณแผนการเทรดเชิงระบบ (Tactical Setup): S/R, ATR, Price Stage, Buy Zone, Stop Loss, และ 1-3M Tactical R:R"""
    df = price_history_df

    if df is None or df.empty:
        try:
            resolved = resolve_asset(ticker, market_hint=market)
            with check("equity.price_history", resolved.provider_symbol) as answer:
                df = answer.got(yf.Ticker(resolved.provider_symbol).history(period="1y", auto_adjust=False))
        except Exception as e:
            log.warning("Failed to fetch price history for tactical setup %s: %s", ticker, e)
            return TacticalSetup(status="unavailable"), ["price_history_unavailable:tactical"]

    if df is None or len(df) < 20:
        return TacticalSetup(status="partial"), ["insufficient_bars_for_tactical:tactical"]

    levels = read_levels(df, current_price)
    dip, volume = plan_pullback(levels), read_volume(df, market)
    breakout = plan_breakout(levels, volume)
    return TacticalSetup(
        price_stage=levels.stage,
        current_price=round(levels.price, 2),
        sma_50=round(levels.average_50, 2) if levels.average_50 is not None else None,
        sma_200=round(levels.average_200, 2) if levels.average_200 is not None else None,
        atr_14=round(levels.daily_range, 2),
        key_support_level=round(levels.support, 2),
        key_resistance_level=round(levels.resistance, 2),
        buy_zone_min=dip.zone_min,
        buy_zone_max=dip.zone_max,
        invalidation_stop_loss=dip.stop,
        tactical_target_price=dip.target,
        tactical_risk_reward_ratio=dip.reward_to_risk,
        current_rr_ratio=dip.reward_to_risk,
        buy_zone_rr_min=dip.reward_to_risk_at_zone_max,
        buy_zone_rr_max=dip.reward_to_risk_at_zone_min,
        is_in_buy_zone=dip.is_in_zone,
        pullback_entry_status=dip.status,
        breakout_trigger_price=breakout.trigger,
        breakout_target_price=breakout.target,
        breakout_stop_loss=breakout.stop,
        breakout_planned_rr=breakout.planned_reward_to_risk,
        breakout_current_rr=breakout.reward_to_risk,
        max_breakout_chase_price=breakout.max_price,
        breakout_entry_status=breakout.status,
        breakout_entry_eligible=breakout.status == "eligible",
        breakout_volume_ratio=volume.ratio,
        breakout_volume_baseline=round(volume.usual, 2) if volume.usual is not None else None,
        breakout_volume_confirmed=breakout.is_confirmed_by_volume,
        horizon_timeframe="1-3M",
        status="available",
    ), list(volume.flags)
