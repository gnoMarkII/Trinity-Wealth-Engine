"""Insider trades from the SEC's Form 4, else from Yahoo."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from core.logger import get_logger
from tools.market.insiders.window import classify_yahoo_row, is_head, number

log = get_logger(__name__)
Trades = List[Dict[str, Any]]


def _as_filing(trade: Any, accession: str, cik: str, ticker: str) -> Dict[str, Any]:
    return {
        "accession_number": accession,
        "issuer_cik": cik,
        "ticker": ticker.upper(),
        "filed_at": trade.transaction_date,
        "original_submission_date": trade.transaction_date,
        "reporting_owner_cik": trade.reporting_owner,
        "reporting_owner_name": trade.reporting_owner,
        "officer_title": trade.officer_title or "",
        "is_officer": bool(trade.is_officer),
        "is_director": bool(trade.is_director),
        "is_ten_percent_owner": bool(trade.is_ten_percent_owner),
        "is_amendment": bool(getattr(trade, "is_amendment", False)),
        "transactions": [],
    }


def _as_lot(trade: Any) -> Dict[str, Any]:
    shares, price = float(trade.shares or 0.0), float(trade.price_per_share or 0.0)
    return {
        "transaction_date": trade.transaction_date,
        "transaction_code": trade.transaction_code,
        "security_title": "Common Stock",
        "ownership_nature": getattr(trade, "direct_or_indirect", "D") or "D",
        "shares": shares,
        "price_per_share": price,
        "lot_value_cents": int(round(shares * price * 100)),
        "is_10b5_1_plan": bool(trade.is_10b51),
        "accession_number": trade.accession_number,
    }


def from_form4(ticker: str) -> Tuple[Optional[Trades], Optional[Dict[str, Any]]]:
    """The trades, or None without an answer, and what was set aside for review."""
    set_aside: Optional[Dict[str, Any]] = None
    try:
        from tools.market.sec_form4_pipeline import derive_canonical_transactions
        from tools.market.terminal_v2.bootstrap import get_terminal_data_service

        service = get_terminal_data_service()
        ask = service.get_sec_insider_trades if hasattr(service, "get_sec_insider_trades") else service.get_insider_trades
        answer = ask(ticker, limit=30)
        if not answer:
            return None, None
        trades = answer.transactions or ()
        if any("quarantined" in str(limit).lower() for limit in (getattr(answer, "limitations", ()) or ())):
            set_aside = {
                "requires_review": True,
                "quarantined_filing_count_90d": max(1, len({t.accession_number for t in trades if t.accession_number})),
                "quarantined_lot_count_90d": len(trades),
            }
        if not trades:
            return None, set_aside
        filings: Dict[str, Dict[str, Any]] = {}
        for trade in trades:
            accession = trade.accession_number or f"{trade.reporting_owner}_{trade.transaction_date}"
            if accession not in filings:
                filings[accession] = _as_filing(trade, accession, getattr(answer, "cik", ""), ticker)
            filings[accession]["transactions"].append(_as_lot(trade))
        return derive_canonical_transactions(list(filings.values()))
    except Exception as e:
        log.debug("SEC EDGAR insider trades not available via bootstrap for %s: %s", ticker, e)
        return None, set_aside


def _as_trade(row: Any, date_column: Optional[str]) -> Dict[str, Any]:
    kind, text = str(row.get("Transaction", "") or "").strip(), str(row.get("Text", "") or "").strip()
    shares, value = number(row.get("Shares")), number(row.get("Value"))
    price = number(value / shares if shares > 0 and value > 0 else row.get("Price"))
    title = str(row.get("Position", "") or row.get("Insider", "")).lower()
    return {
        "transaction_date": str(row.get(date_column, "")) if date_column else "",
        "transaction_code": classify_yahoo_row(kind, text, price),
        "shares": shares,
        "price_per_share": price,
        "officer_title": title,
        "is_c_suite": is_head(title),
        "is_10b5_1_plan": False,
        "reporting_owner_name": str(row.get("Insider", "") or "").strip() or None,
    }


def from_yahoo_table(table: Any) -> Optional[Trades]:
    if table is None or table.empty:
        return None
    date_column = next((c for c in ("Start Date", "Date") if c in table.columns), None)
    return [_as_trade(row, date_column) for _, row in table.iterrows()]
