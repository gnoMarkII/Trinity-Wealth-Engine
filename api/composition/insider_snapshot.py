"""What the managers of a company bought and sold, from the stored Form 4 filings."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from api.composition.entrance import wiring


def _read_insider_db_summary_snapshot(
    ticker: str,
    window_days: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Shared read-only loader for audited SQLite Form 4 / yfinance insider activity."""
    try:
        rows = _insider_rows(ticker, window_days)
        if not rows:
            return None
        trades = [_insider_trade(row) for row in rows]
        return {
            "ticker": ticker.strip().upper(),
            "window_days": int(window_days) if window_days is not None else "ALL",
            "source_provenance": _where_from(trades),
            "total_rows": len(trades),
            "reclassified_zero_dollar_buys": sum(trade["effective_code"] != trade["raw_code"] for trade in trades),
            **_insider_totals(trades),
        }
    except Exception:
        return None


def _insider_rows(ticker: str, window_days: Optional[int]) -> List[Any]:
    from contextlib import closing
    from datetime import datetime, timedelta, timezone
    from api.db.connection import get_connection

    cands = wiring()._equity_ticker_candidates(ticker)
    placeholders = ",".join("?" for _ in cands)
    params: List[Any] = list(cands)
    date_clause = ""
    if window_days is not None and int(window_days) > 0:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(window_days))).strftime("%Y-%m-%d")
        date_clause = " AND t.transaction_date >= ?"
        params.append(cutoff)
    with closing(get_connection()) as conn:
        return conn.execute(
            f"""
            SELECT
                t.transaction_id, t.accession_number, t.transaction_date,
                t.transaction_code, t.shares, t.price_per_share, t.acquired_or_disposed,
                t.shares_owned_following, t.ownership_nature, t.is_derivative, t.normalized_weight,
                f.reporting_owner_name, f.reporting_owner_cik, f.officer_title, f.filed_at,
                f.filing_url, f.is_director, f.is_officer, f.is_ten_percent_owner,
                f.is_amendment, f.amends_accession_number,
                (f.raw_xml_payload IS NOT NULL AND TRIM(f.raw_xml_payload) != '') AS has_raw_xml
            FROM sec_insider_transactions t
            JOIN sec_form4_raw_ledger f ON t.accession_number = f.accession_number
            WHERE UPPER(t.ticker) IN ({placeholders}){date_clause}
            ORDER BY t.transaction_date DESC, f.filed_at DESC
            """,
            params,
        ).fetchall()


def _insider_trade(row: Any) -> Dict[str, Any]:
    acc = str(row["accession_number"] or "")
    raw_code = str(row["transaction_code"] or "").strip().upper()
    px = float(row["price_per_share"] or 0.0)
    sh = float(row["shares"] or 0.0)
    has_xml = bool(row["has_raw_xml"])
    is_yf = acc.startswith("yf_") and not has_xml
    eff_code = raw_code
    if is_yf and raw_code == "P" and px <= 0.0:
        eff_code = "A"

    owner = str(row["reporting_owner_name"] or "Unknown").strip()
    tx_date = str(row["transaction_date"] or "")[:10]
    return {
        "transaction_id": row["transaction_id"],
        "accession_number": acc,
        "transaction_date": tx_date,
        "filed_at": str(row["filed_at"] or ""),
        "filing_url": str(row["filing_url"] or ""),
        "owner": owner,
        "reporting_owner_cik": str(row["reporting_owner_cik"] or ""),
        "officer_title": str(row["officer_title"] or "").strip(),
        "is_director": bool(row["is_director"]),
        "is_officer": bool(row["is_officer"]),
        "is_ten_percent_owner": bool(row["is_ten_percent_owner"]),
        "is_amendment": bool(row["is_amendment"]),
        "amends_accession_number": row["amends_accession_number"],
        "raw_code": raw_code,
        "effective_code": eff_code,
        "acquired_or_disposed": str(row["acquired_or_disposed"] or "").strip().upper(),
        "shares": sh,
        "price_per_share": px,
        "usd_value": round(sh * px, 2) if (sh > 0 and px > 0) else 0.0,
        "shares_owned_following": row["shares_owned_following"],
        "ownership_nature": row["ownership_nature"],
        "is_derivative": bool(row["is_derivative"]),
        "normalized_weight": row["normalized_weight"],
        "has_raw_xml": has_xml,
        "is_yf": is_yf,
    }


def _insider_totals(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    group_codes: Dict[tuple[str, str], set[str]] = {}
    for trade in trades:
        group_codes.setdefault((trade["owner"], trade["transaction_date"]), set()).add(trade["effective_code"])
    buy_cnt = 0
    buy_shares = 0.0
    buy_usd = 0.0
    open_sale_cnt = 0
    paired_sale_cnt = 0
    sale_shares = 0.0
    sale_usd = 0.0
    exercise_cnt = 0
    award_cnt = 0
    tax_cnt = 0
    notable: List[Dict[str, Any]] = []
    all_transactions: List[Dict[str, Any]] = []

    for item in trades:
        c = item["effective_code"]
        sh = item["shares"]
        usd = item["usd_value"]
        codes_same_day = group_codes.get((item["owner"], item["transaction_date"]), set())
        is_paired = bool(c == "S" and ("M" in codes_same_day or "A" in codes_same_day))
        enriched = {**item, "paired_exercise": is_paired}
        all_transactions.append(enriched)
        if c == "P" and item["price_per_share"] > 0.0:
            buy_cnt += 1
            buy_shares += sh
            buy_usd += usd
            notable.append(enriched)
        elif c == "S":
            if is_paired:
                paired_sale_cnt += 1
            else:
                open_sale_cnt += 1
            sale_shares += sh
            sale_usd += usd
            notable.append(enriched)
        elif c == "M":
            exercise_cnt += 1
        elif c == "A":
            award_cnt += 1
        elif c == "F":
            tax_cnt += 1
    return {
        "open_market_buy_count": buy_cnt,
        "open_market_buy_shares": round(buy_shares, 2),
        "open_market_buy_usd": round(buy_usd, 2),
        "open_market_sale_count": open_sale_cnt,
        "paired_exercise_sale_count": paired_sale_cnt,
        "total_sale_count": open_sale_cnt + paired_sale_cnt,
        "total_sale_shares": round(sale_shares, 2),
        "total_sale_usd": round(sale_usd, 2),
        "exercise_count": exercise_cnt,
        "award_grant_count": award_cnt,
        "tax_withhold_count": tax_cnt,
        "recent_notable": notable,
        "transactions": all_transactions,
    }


def _where_from(trades: List[Dict[str, Any]]) -> str:
    has_yf_heuristic = any(trade["is_yf"] for trade in trades)
    has_form4_xml = any(not trade["is_yf"] for trade in trades)
    if has_form4_xml and has_yf_heuristic:
        return "MIXED_FORM4_AND_YFINANCE"
    return "SEC_FORM4_XML" if has_form4_xml else "YFINANCE_HEURISTIC"
