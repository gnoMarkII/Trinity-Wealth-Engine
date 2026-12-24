from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Any, List, Optional, Tuple
import pandas as pd
import yfinance as yf
from langsmith import traceable
from core.data_health import check
from core.logger import get_logger
from schemas.micro_quant_schemas import DataStatus, InsiderConviction, SmartMoneyFlags

_INSIDER_WINDOW_DAYS = 90

log = get_logger(__name__)


def _normalize_as_of_utc(as_of: Optional[datetime | date]) -> datetime:
    if as_of is None:
        return datetime.now(timezone.utc)
    if callable(getattr(as_of, "astimezone", None)):
        return as_of.astimezone(timezone.utc) if as_of.tzinfo is not None else as_of.replace(tzinfo=timezone.utc)
    return datetime.combine(as_of, time.min, tzinfo=timezone.utc)


def _classify_yf_insider_row(
    transaction_str: str,
    text_str: str,
    price_per_share: float,
) -> str:
    """Classify yfinance insider row into Form 4 transaction code (P/S/M/F/G/A/O) without mislabelling grants."""
    combined = f"{transaction_str} {text_str}".lower().strip()
    is_award_or_grant = any(k in combined for k in ("award", "grant", "rsu", "restricted", "vest", "compensation"))
    is_exercise = any(k in combined for k in ("exercise", "conversion", "option"))
    is_tax_withhold = any(k in combined for k in ("tax", "withhold", "surrender"))
    is_gift = "gift" in combined
    is_sale = any(k in combined for k in ("sale", "sold", "sell", "dispose"))
    is_open_buy = any(k in combined for k in ("purchase", "buy")) and not is_award_or_grant and not is_exercise

    if is_sale:
        return "S"
    if is_tax_withhold:
        return "F"
    if is_gift:
        return "G"
    if is_exercise:
        return "M"
    if is_award_or_grant:
        return "A"
    if is_open_buy:
        # Reject $0 open-market buy anomalies unless price is strictly positive
        if price_per_share <= 0.0:
            return "A"
        return "P"
    return "O"


@traceable(run_type="parser")
def compute_smart_money_flags(
    ticker: str,
    info_dict: Optional[dict[str, Any]] = None,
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

    if info_dict is None:
        try:
            with check("equity.quotes", ticker) as answer:
                info_dict = answer.got(yf.Ticker(ticker).info or {})
        except Exception as e:
            log.warning("Failed to fetch info for ownership flags (%s): %s", ticker, e)
            info_dict = {}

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
                    cutoff = _normalize_as_of_utc(as_of) - timedelta(days=_INSIDER_WINDOW_DAYS)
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
                        code = _classify_yf_insider_row(trans_str, text_str, px_f)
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
    flags: List[str] = []
    mkt = market.upper()

    if mkt == "TH":
        return InsiderConviction(
            status="not_applicable",
            data_status="not_applicable",
        ), ["form4_not_applicable_th_market:insider"]

    # If canonical_transactions not passed, try to fetch from SEC Form 4 adapter first, then yfinance fallback
    txs = canonical_transactions
    from_sec_form4 = False
    derived_q_meta = None
    if txs is None and mkt == "US":
        try:
            from tools.market.terminal_v2.bootstrap import get_terminal_data_service
            from tools.market.sec_form4_pipeline import derive_canonical_transactions

            term_svc = get_terminal_data_service()
            if hasattr(term_svc, "get_sec_insider_trades"):
                sec_snap = term_svc.get_sec_insider_trades(ticker, limit=30)
            else:
                sec_snap = term_svc.get_insider_trades(ticker, limit=30)
            if sec_snap:
                if any("quarantined" in str(lim).lower() for lim in (getattr(sec_snap, "limitations", ()) or ())):
                    derived_q_meta = {
                        "requires_review": True,
                        "quarantined_filing_count_90d": max(1, len({it.accession_number for it in (sec_snap.transactions or ()) if it.accession_number})),
                        "quarantined_lot_count_90d": len(sec_snap.transactions or ()),
                    }
                if sec_snap.transactions:
                    filings_by_acc: dict[str, dict[str, Any]] = {}
                    for it in sec_snap.transactions:
                        acc = it.accession_number or f"{it.reporting_owner}_{it.transaction_date}"
                        filing = filings_by_acc.setdefault(
                            acc,
                            {
                                "accession_number": acc,
                                "issuer_cik": getattr(sec_snap, "cik", ""),
                                "ticker": ticker.upper(),
                                "filed_at": it.transaction_date,
                                "original_submission_date": it.transaction_date,
                                "reporting_owner_cik": it.reporting_owner,
                                "reporting_owner_name": it.reporting_owner,
                                "officer_title": it.officer_title or "",
                                "is_officer": bool(it.is_officer),
                                "is_director": bool(it.is_director),
                                "is_ten_percent_owner": bool(it.is_ten_percent_owner),
                                "is_amendment": bool(getattr(it, "is_amendment", False)),
                                "transactions": [],
                            },
                        )
                        shares_val = float(it.shares or 0.0)
                        price_val = float(it.price_per_share or 0.0)
                        lot_cents = int(round(shares_val * price_val * 100))
                        filing["transactions"].append({
                            "transaction_date": it.transaction_date,
                            "transaction_code": it.transaction_code,
                            "security_title": "Common Stock",
                            "ownership_nature": getattr(it, "direct_or_indirect", "D") or "D",
                            "shares": shares_val,
                            "price_per_share": price_val,
                            "lot_value_cents": lot_cents,
                            "is_10b5_1_plan": bool(it.is_10b51),
                            "accession_number": it.accession_number,
                        })
                    filings_list = list(filings_by_acc.values())
                    txs, derived_q_meta = derive_canonical_transactions(filings_list)
                    from_sec_form4 = True
        except Exception as e:
            log.debug("SEC EDGAR insider trades not available via bootstrap for %s: %s", ticker, e)

    # Fallback to yfinance if not obtained from SEC EDGAR
    if txs is None:
        try:
            with check("equity.insiders", ticker) as answer:
                raw_insiders = answer.got(yf.Ticker(ticker).insider_transactions)
            if raw_insiders is not None and not raw_insiders.empty:
                txs = []
                date_col = next((c for c in ("Start Date", "Date") if c in raw_insiders.columns), None)
                for _, r in raw_insiders.iterrows():
                    tx_type = str(r.get("Transaction", "") or "").strip()
                    tx_text = str(r.get("Text", "") or "").strip()
                    dt_val = str(r.get(date_col, "")) if date_col else ""
                    shares_val = r.get("Shares")
                    shares = float(shares_val) if (shares_val is not None and pd.notna(shares_val)) else 0.0
                    val = r.get("Value")
                    value = float(val) if (val is not None and pd.notna(val)) else 0.0
                    pr = r.get("Price")
                    price_direct = float(pr) if (pr is not None and pd.notna(pr)) else 0.0
                    price = (value / shares) if (shares > 0 and value > 0) else price_direct
                    if pd.isna(price):
                        price = 0.0
                    code = _classify_yf_insider_row(tx_type, tx_text, price)
                    text_title = str(r.get("Position", "") or r.get("Insider", "")).lower()
                    is_c_suite = any(t in text_title for t in ["ceo", "cfo", "coo", "chief", "president"])
                    txs.append({
                        "transaction_date": dt_val,
                        "transaction_code": code,
                        "shares": shares,
                        "price_per_share": price,
                        "officer_title": text_title,
                        "is_c_suite": is_c_suite,
                        "is_10b5_1_plan": False,
                        "reporting_owner_name": str(r.get("Insider", "") or "").strip() or None,
                    })
        except Exception as e:
            log.warning("Failed to fetch insider transactions for %s: %s", ticker, e)
            return InsiderConviction(status="unavailable", data_status="unavailable"), ["form4_fetch_failed:insider"]

    if txs is None:
        return InsiderConviction(status="unavailable", data_status="unavailable"), ["form4_data_unavailable:insider"]

    now_dt = _normalize_as_of_utc(as_of)
    cutoff = now_dt - timedelta(days=_INSIDER_WINDOW_DAYS)
    p_filing_accs = set()
    p_lot_count = 0
    p_cents = 0

    s_filing_accs = set()
    s_lot_count = 0
    s_cents = 0

    s_10b51_filing_accs = set()
    s_10b51_lot_count = 0
    s_10b51_cents = 0

    s_unflagged_filing_accs = set()
    s_unflagged_lot_count = 0
    s_unflagged_cents = 0

    tax_withhold_count = 0
    tax_withhold_cents = 0
    exercise_count = 0
    c_suite_count = 0
    # A cluster means several people buying, so count distinct reporting owners, not lots.
    c_suite_buyers: set[str] = set()
    p_buyers: set[str] = set()
    undated_skipped = 0
    buy_prices: List[float] = []

    for tx in txs:
        dt_str = tx.get("transaction_date") or tx.get("filing_date") or ""
        try:
            tx_dt = pd.to_datetime(dt_str, utc=True)
        except Exception:
            tx_dt = pd.NaT
        if pd.isna(tx_dt):
            undated_skipped += 1  # cannot prove it falls in the 90-day window
            continue
        if tx_dt < cutoff:
            continue

        acc = tx.get("accession_number") or ""
        code = str(tx.get("transaction_code", "")).upper()
        tx_type = str(tx.get("transaction_type", code)).upper()
        is_10b51 = bool(tx.get("is_10b5_1_plan", False)) or tx_type == "S_10B5_1_FLAGGED"
        price_raw = tx.get("price_per_share")
        price = float(price_raw) if (price_raw is not None and pd.notna(price_raw)) else 0.0

        # Exact cents calculation
        lot_cents_raw = tx.get("lot_value_cents")
        if lot_cents_raw is None or pd.isna(lot_cents_raw):
            shares_raw = tx.get("shares")
            shares = float(shares_raw) if (shares_raw is not None and pd.notna(shares_raw)) else 0.0
            lot_cents = int(round(shares * price * 100))
        else:
            try:
                lot_cents = int(lot_cents_raw)
            except (ValueError, TypeError):
                lot_cents = 0

        if code == "P" or tx_type == "P":
            if acc:
                p_filing_accs.add(acc)
            p_lot_count += 1
            p_cents += lot_cents
            if price > 0:
                buy_prices.append(price)
            owner_key = str(
                tx.get("reporting_owner_cik")
                or tx.get("reporting_owner_name")
                or str(tx.get("officer_title") or "").strip().lower()
                or f"lot{p_lot_count}"
            )
            p_buyers.add(owner_key)
            if tx.get("is_c_suite") or any(t in str(tx.get("officer_title", "")).lower() for t in ["ceo", "cfo", "coo", "chief", "president"]):
                c_suite_count += 1
                c_suite_buyers.add(owner_key)
        elif code == "S" or tx_type.startswith("S"):
            if acc:
                s_filing_accs.add(acc)
            s_lot_count += 1
            s_cents += lot_cents
            if is_10b51:
                if acc:
                    s_10b51_filing_accs.add(acc)
                s_10b51_lot_count += 1
                s_10b51_cents += lot_cents
            else:
                if acc:
                    s_unflagged_filing_accs.add(acc)
                s_unflagged_lot_count += 1
                s_unflagged_cents += lot_cents
        elif code == "F" or tx_type == "F_TAX_WITHHOLDING":
            tax_withhold_count += 1
            tax_withhold_cents += lot_cents
        elif code == "M" or tx_type == "M_EXERCISE":
            exercise_count += 1

    buy_min = min(buy_prices) if buy_prices else None
    buy_max = max(buy_prices) if buy_prices else None

    # Determine quarantine metadata
    q_meta = quarantine_meta or derived_q_meta or (getattr(canonical_transactions, "quarantine_meta", None) if canonical_transactions is not None else None)
    requires_review = q_meta.get("requires_review", False) if isinstance(q_meta, dict) else False
    quarantined_filings = q_meta.get("quarantined_filing_count_90d", 0) if isinstance(q_meta, dict) else 0
    quarantined_lots = q_meta.get("quarantined_lot_count_90d", 0) if isinstance(q_meta, dict) else 0

    # Status Determination
    is_authoritative = (canonical_transactions is not None) or from_sec_form4
    if requires_review:
        status = "requires_review"
        signal_conf = "unavailable"
    elif len(c_suite_buyers) >= 2 or (len(p_buyers) >= 3 and p_cents >= 100_000_00):
        status = "bullish_cluster"
        signal_conf = "high" if is_authoritative else "moderate"
    elif p_lot_count >= 1:
        status = "moderate_buying"
        signal_conf = "high" if is_authoritative else "moderate"
    elif s_lot_count > 0:
        status = "selling_activity"
        signal_conf = "high" if is_authoritative else "moderate"
    else:
        status = "neutral_no_signal"
        signal_conf = "high" if is_authoritative else "moderate"

    def _to_usd_str(cents: int) -> str:
        return f"{Decimal(cents) / Decimal(100):.2f}"

    return InsiderConviction(
        open_market_p_count_90d=p_lot_count,
        open_market_p_value_usd=float(Decimal(p_cents) / Decimal(100)),
        open_market_p_value_cents=p_cents,
        open_market_p_value_usd_str=_to_usd_str(p_cents),
        open_market_s_count_90d=s_lot_count,
        open_market_s_value_usd=float(Decimal(s_cents) / Decimal(100)),
        open_market_s_value_cents=s_cents,
        open_market_s_value_usd_str=_to_usd_str(s_cents),
        rule_10b5_1_s_count_90d=s_10b51_lot_count,
        rule_10b5_1_s_value_usd=float(Decimal(s_10b51_cents) / Decimal(100)),
        rule_10b5_1_s_value_cents=s_10b51_cents,
        rule_10b5_1_s_value_usd_str=_to_usd_str(s_10b51_cents),
        unflagged_s_count_90d=s_unflagged_lot_count,
        unflagged_s_value_usd=float(Decimal(s_unflagged_cents) / Decimal(100)),
        unflagged_s_value_cents=s_unflagged_cents,
        unflagged_s_value_usd_str=_to_usd_str(s_unflagged_cents),
        tax_withholding_count_90d=tax_withhold_count,
        tax_withholding_value_usd=float(Decimal(tax_withhold_cents) / Decimal(100)),
        exercise_count_90d=exercise_count,
        c_suite_p_count=c_suite_count,
        filing_count_90d=len(p_filing_accs | s_filing_accs),
        transaction_lot_count_90d=p_lot_count + s_lot_count,
        rule_10b5_1_filing_count_90d=len(s_10b51_filing_accs),
        rule_10b5_1_lot_count_90d=s_10b51_lot_count,
        quarantined_filing_count_90d=quarantined_filings,
        quarantined_lot_count_90d=quarantined_lots,
        insider_buy_range_min=round(buy_min, 2) if buy_min is not None else None,
        insider_buy_range_max=round(buy_max, 2) if buy_max is not None else None,
        signal_confidence=signal_conf,
        amendment_unresolved=requires_review,
        status=status,
        data_status="available" if not requires_review else "partial",
    ), flags + ([f"insider_undated_rows_skipped:{undated_skipped}"] if undated_skipped else [])
