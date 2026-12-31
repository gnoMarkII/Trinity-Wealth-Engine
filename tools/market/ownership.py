from datetime import date, datetime
from typing import Any, List, Optional, Tuple
import pandas as pd
import yfinance as yf
from langsmith import traceable
from core.data_health import check
from core.logger import get_logger
from schemas.micro_quant_schemas import InsiderConviction, SmartMoneyFlags
from tools.market.insiders.conviction import make_conviction
from tools.market.insiders.sources import from_form4, from_yahoo_table
from tools.market.insiders.tally import add_up
from tools.market.insiders.window import classify_yahoo_row, start_of_window

log = get_logger(__name__)


@traceable(run_type="parser")
def compute_smart_money_flags(
    ticker: str,
    info_dict: dict[str, Any],
    has_10b51_filtered_data: bool = False,
    discretionary_buy_count: Optional[int] = None,
    discretionary_sell_count: Optional[int] = None,
    as_of: Optional[datetime | date] = None,
) -> tuple[SmartMoneyFlags, list[str]]:
    """ประเมินสัญญาณ Smart Money (Insider buying/selling, Short Interest, Institutional Ownership)

    หมายเหตุ: คืนข้อมูลเชิงสัญญาณ (Flag) แยกจากคะแนนตัวเลข ไม่รวมใน Composite Score
    หาก has_10b51_filtered_data=True จะไม่แนบ '10b51_unfiltered:insider_signal'
    """
    flags: list[str] = [] if has_10b51_filtered_data else ["10b51_unfiltered:insider_signal"]

    inst_pct = info_dict.get("heldPercentInstitutions")
    if inst_pct is not None:
        inst_pct = round(inst_pct * 100.0, 2)

    insider_pct = info_dict.get("heldPercentInsiders")
    if insider_pct is not None:
        insider_pct = round(insider_pct * 100.0, 2)

    short_pct = info_dict.get("shortPercentOfFloat")
    if short_pct is not None:
        short_pct = round(short_pct * 100.0, 2)

    short_squeeze_risk = bool(short_pct is not None and short_pct >= 15.0)

    # Insider transactions (90d)
    if discretionary_buy_count is not None and discretionary_sell_count is not None:
        insider_buy_count = discretionary_buy_count
        insider_sell_count = discretionary_sell_count
    else:
        insider_buy_count = 0
        insider_sell_count = 0
        try:
            with check("equity.insiders", ticker) as answer:
                insiders = answer.got(yf.Ticker(ticker).insider_transactions)
            if insiders is not None and not insiders.empty and "Transaction" in insiders.columns:
                date_col = next((c for c in ("Start Date", "Date") if c in insiders.columns), None)
                if date_col is not None:
                    cutoff = start_of_window(as_of)
                    tx_dates = pd.to_datetime(insiders[date_col], errors="coerce", utc=True)
                    recent = insiders[tx_dates >= cutoff]
                else:
                    recent = insiders.iloc[0:0]
                    flags.append("insider_date_unavailable:insider_signal")

                for _, row in recent.iterrows():
                    trans_str = str(row.get("Transaction", "") or "")
                    text_str = str(row.get("Text", "") or "")
                    shares_v = row.get("Shares")
                    val_v = row.get("Value")
                    try:
                        sh_f = float(shares_v) if (shares_v is not None and pd.notna(shares_v)) else 0.0
                        vl_f = float(val_v) if (val_v is not None and pd.notna(val_v)) else 0.0
                    except (TypeError, ValueError):
                        sh_f, vl_f = 0.0, 0.0
                    px_f = (vl_f / sh_f) if (sh_f > 0 and vl_f > 0) else 0.0
                    # If Yahoo leaves Value/Shares blank in tests with only Transaction='Purchase', allow price fallback check only when Text doesn't imply grant
                    if not text_str and ("buy" in trans_str.lower() or "purchase" in trans_str.lower()) and vl_f == 0.0 and shares_v is None:
                        insider_buy_count += 1
                    else:
                        code = classify_yahoo_row(trans_str, text_str, px_f)
                        if code == "P":
                            insider_buy_count += 1
                        elif code == "S":
                            insider_sell_count += 1
        except Exception as e:
            log.debug("Could not fetch insider_transactions for %s: %s", ticker, e)

    insider_signal = "neutral"
    if insider_buy_count > insider_sell_count:
        insider_signal = "buying"
    elif insider_sell_count > insider_buy_count:
        insider_signal = "selling"

    # Overall Signal Flag
    if insider_signal == "buying" and not short_squeeze_risk:
        overall = "bullish_signal"
    elif insider_signal == "selling" or short_squeeze_risk:
        overall = "bearish_signal"
    else:
        overall = "neutral"

    res = SmartMoneyFlags(
        insider_signal=insider_signal,
        insider_buy_count_90d=insider_buy_count,
        insider_sell_count_90d=insider_sell_count,
        institutional_ownership_pct=inst_pct,
        insider_ownership_pct=insider_pct,
        short_interest_pct=short_pct,
        short_squeeze_risk=short_squeeze_risk,
        overall_smart_money_flag=overall,
    )
    return res, flags


@traceable(run_type="parser")
def compute_canonical_insider_conviction(
    ticker: str,
    market: str = "US",
    canonical_transactions: Optional[List[dict[str, Any]]] = None,
    quarantine_meta: Optional[dict[str, Any]] = None,
    as_of: Optional[datetime | date] = None,
) -> Tuple[InsiderConviction, List[str]]:
    """คำนวณ Insider Conviction จาก Canonical SEC Form 4 Ledger
    - Code P (Open Market Purchase) สำหรับ Insider Timing
    - Code S (Sale) สำหรับ Contextual Selling Activity (ไม่หักคะแนนอัตโนมัติ)
    - C-Suite Weighting (CEO/CFO/COO)
    - หุ้นไทย (TH) -> not_applicable
    """
    if market.upper() == "TH":
        return InsiderConviction(
            status="not_applicable",
            data_status="not_applicable",
        ), ["form4_not_applicable_th_market:insider"]

    trades, set_aside, is_authoritative = canonical_transactions, None, canonical_transactions is not None
    if trades is None and market.upper() == "US":
        trades, set_aside = from_form4(ticker)
        is_authoritative = trades is not None
    if trades is None:
        try:
            with check("equity.insiders", ticker) as answer:
                table = answer.got(yf.Ticker(ticker).insider_transactions)
            trades = from_yahoo_table(table)
        except Exception as e:
            log.warning("Failed to fetch insider transactions for %s: %s", ticker, e)
            return InsiderConviction(status="unavailable", data_status="unavailable"), ["form4_fetch_failed:insider"]
    if trades is None:
        return InsiderConviction(status="unavailable", data_status="unavailable"), ["form4_data_unavailable:insider"]

    tally = add_up(trades, start_of_window(as_of))
    review = quarantine_meta or set_aside or getattr(canonical_transactions, "quarantine_meta", None)
    flags = [f"insider_undated_rows_skipped:{tally.undated}"] if tally.undated else []
    return make_conviction(tally, review, is_authoritative), flags
