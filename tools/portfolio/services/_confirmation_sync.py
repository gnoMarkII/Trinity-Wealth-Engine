"""What the Dime and WealthX synchronisations share.

Both read confirmation notes from mail, compare every trade with the ledger and with the other notes,
and keep a history of the mails already imported.
"""
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
import logging
from typing import Any, Dict, List, Optional, Tuple

from tools.portfolio.domain.calculations import extract_active_ledger_identities
from tools.portfolio.domain.models import TradeImportItem
from tools.portfolio.ports.trade_ingestion_port import (
    SyncHistoryStorePort,
    TradeDocumentMetadata,
    TradeDocumentParserPort,
    TradeEmailSourcePort,
)

log = logging.getLogger(__name__)


def _load_existing_ledger_identities(
    portfolio_id: str,
    repo: Optional[Any] = None,
    history_store: Optional[SyncHistoryStorePort] = None,
) -> Dict[Tuple[str, str], Dict[str, str]]:
    """Load active, non-voided transactions keyed by (Confirmation_No, Order_ID)."""
    if repo is not None:
        try:
            with repo.unit_of_work(portfolio_id) as uow:
                rows = uow.read_trade_log_locked()
                return extract_active_ledger_identities(rows)
        except Exception as e:
            log.warning("Could not load identities from repository unit of work for %s: %s", portfolio_id, e)

    if history_store is not None:
        try:
            rows = history_store.read_trade_log_rows(portfolio_id)
            return extract_active_ledger_identities(rows)
        except Exception as e:
            log.warning("Could not load existing trade log identities for %s: %s", portfolio_id, e)
    return {}


def _check_conflict_with_ledger(item: TradeImportItem, ex: Dict[str, str]) -> Tuple[bool, str]:
    ex_sym = str(ex.get("Symbol") or "").strip().upper()
    ex_act = str(ex.get("Action") or "").strip().upper()
    ex_units = str(ex.get("Units") or "").strip()
    ex_price = str(ex.get("Price") or "").strip()
    ex_net = str(ex.get("Net_Amount") or "").strip()

    if ex_sym != item.symbol.strip().upper():
        return True, f"Symbol ขัดแย้งกัน ({ex_sym} vs {item.symbol})"
    if ex_act != item.action.strip().upper():
        return True, f"Action ขัดแย้งกัน ({ex_act} vs {item.action})"
    try:
        if ex_units and Decimal(ex_units) != item.units:
            return True, f"Units ขัดแย้งกัน ({ex_units} vs {item.units})"
    except Exception:
        if ex_units and ex_units != f"{item.units:g}":
            return True, f"Units ขัดแย้งกัน ({ex_units} vs {item.units})"
    try:
        if ex_price and Decimal(ex_price) != item.price:
            return True, f"Price ขัดแย้งกัน ({ex_price} vs {item.price})"
    except Exception:
        pass
    try:
        if ex_net and Decimal(ex_net) != item.net_amount:
            return True, f"Net Amount ขัดแย้งกัน ({ex_net} vs {item.net_amount})"
    except Exception:
        pass
    return False, ""


def _item_to_preview_dict(it: TradeImportItem) -> Dict[str, Any]:
    """The item as the screen shows it, for sources whose assets are funds unless they say otherwise."""
    price_str = f"{it.price:f}"
    if "." in price_str:
        price_str = price_str.rstrip("0").rstrip(".")
    return {
        "item_id": it.item_id,
        "trade_date": it.trade_date,
        "settlement_date": it.settlement_date,
        "symbol": it.symbol,
        "action": it.action,
        "units": f"{it.units:g}",
        "price": price_str,
        "gross_amount": f"{it.gross_amount:.2f}",
        "fees": {
            "commission": f"{it.fees.commission:.2f}",
            "vat": f"{it.fees.vat:.2f}",
            "other_fees": f"{it.fees.other_fees:.2f}",
            "fee_currency": it.fees.fee_currency,
        },
        "net_amount": f"{it.net_amount:.2f}",
        "currency": it.currency,
        "exchange_rate": f"{it.exchange_rate:.4f}" if it.exchange_rate else None,
        "confirmation_no": it.confirmation_no,
        "order_id": it.order_id,
        "source": it.source,
        "fingerprint": it.fingerprint,
        "line_index": it.line_index,
        "cash_adjusted": it.cash_adjusted,
        "asset_type": getattr(it, "asset_type", "Fund"),
    }


@dataclass(frozen=True)
class NoteSource:
    """Where the notes come from; only the words differ between the two."""

    name: str
    label: str
    missing_order_note: str


def emails_to_read(
    emails: List[TradeDocumentMetadata],
    synced_map: Dict[str, Any],
    existing_identity_map: Dict[Tuple[str, str], Dict[str, str]],
    force_rescan: bool,
    source: NoteSource,
) -> Tuple[List[TradeDocumentMetadata], int]:
    """Mails never imported, or whose trades are no longer in the ledger, and how many are left out."""
    emails_to_process: List[TradeDocumentMetadata] = []
    skipped_count = 0

    for m in emails:
        msg_key = m.x_gm_msgid or m.message_id
        rec = synced_map.get(msg_key)

        needs_reprocess = False
        if force_rescan or not rec:
            needs_reprocess = True
        else:
            # Reconcile: verify whether orders in this email are still active in the portfolio ledger
            order_ids = rec.get("order_ids", [])
            conf_no = rec.get("confirmation_no", "")
            if not order_ids:
                needs_reprocess = True
            else:
                for oid in order_ids:
                    if (conf_no, str(oid)) not in existing_identity_map:
                        log.info(
                            f"Detected missing/voided {source.label}trade (%s, %s) from email %s. Triggering re-sync.",
                            conf_no,
                            oid,
                            msg_key,
                        )
                        needs_reprocess = True
                        break

        if needs_reprocess:
            emails_to_process.append(m)
        else:
            skipped_count += 1
    return emails_to_process, skipped_count


def read_note(
    email_source: TradeEmailSourcePort,
    parser: TradeDocumentParserPort,
    m: TradeDocumentMetadata,
    password: Optional[str],
) -> Tuple[List[TradeImportItem], str]:
    """The trades of one mail, or the reason why there are none."""
    try:
        pdf_bytes = email_source.fetch_pdf_attachment(
            message_id=m.message_id,
            attachment_id=m.attachment_id,
        )
    except Exception as e:
        warn_msg = f"ไม่สามารถดาวน์โหลดไฟล์แนบจากอีเมล '{m.subject}': {e}"
        log.warning(warn_msg)
        return [], warn_msg

    # Parse PDF in isolated worker process
    try:
        parsed_items = parser.parse_confirmation_pdf(pdf_bytes=pdf_bytes, password=password)
    except Exception as e:
        warn_msg = f"ไม่สามารถอ่านข้อมูล PDF จากอีเมล '{m.subject}': {e}"
        log.warning(warn_msg)
        return [], warn_msg

    if not parsed_items:
        warn_msg = f"อีเมล '{m.subject}' ไม่มีรายการคำสั่งซื้อขายที่รองรับ"
        log.info(warn_msg)
        return [], warn_msg
    return parsed_items, ""


def check_note_items(
    m: TradeDocumentMetadata,
    parsed_items: List[TradeImportItem],
    existing_identity_map: Dict[Tuple[str, str], Dict[str, str]],
    batch_identity_map: Dict[Tuple[str, str], TradeImportItem],
    source: NoteSource,
) -> Tuple[List[TradeImportItem], int, str]:
    """New trades of one mail, how many the portfolio has already, and the conflict that stops the mail."""
    email_items_to_stage: List[TradeImportItem] = []
    already_in_portfolio = 0

    for item in parsed_items:
        c_no = item.confirmation_no.strip()
        o_id = (item.order_id or "").strip()

        if not o_id and item.source.upper() == source.name:
            warn_msg = f"รายการ {item.symbol} ในอีเมล '{m.subject}' ขาด Order ID ({source.missing_order_note})"
            return email_items_to_stage, already_in_portfolio, warn_msg

        identity_key = (c_no, o_id)

        # Check conflict or match with active ledger rows
        if identity_key in existing_identity_map:
            is_conflict, conflict_detail = _check_conflict_with_ledger(item, existing_identity_map[identity_key])
            if is_conflict:
                warn_msg = f"Conflict กับ Ledger เดิมในอีเมล '{m.subject}': {item.symbol} (Conf: {c_no}, Order: {o_id}) {conflict_detail}"
                log.warning(warn_msg)
                return email_items_to_stage, already_in_portfolio, warn_msg
            # Exact match already active in portfolio ledger -> Skip it safely!
            log.info(f"Skipping {source.label}trade %s already active in portfolio (Conf: %s, Order: %s)", item.symbol, c_no, o_id)
            already_in_portfolio += 1
            continue

        # Check conflict with earlier emails in this batch
        if identity_key in batch_identity_map:
            prev_item = batch_identity_map[identity_key]
            # Check if figures differ
            if (
                prev_item.symbol.strip().upper() != item.symbol.strip().upper()
                or prev_item.action.strip().upper() != item.action.strip().upper()
                or prev_item.units != item.units
                or prev_item.price != item.price
                or prev_item.net_amount != item.net_amount
                or prev_item.fees.commission != item.fees.commission
            ):
                warn_msg = f"Conflict ระหว่างเอกสาร: คำสั่งซื้อขาย ({c_no}, Order: {o_id}) ซ้ำกันแต่มียอดเงินขัดแย้งกัน"
                log.warning(warn_msg)
                return email_items_to_stage, already_in_portfolio, warn_msg
            # Exact duplicate across emails -> consolidate safely
            log.info(f"Consolidating duplicate {source.label}trade across confirmation notes %s (Conf: %s, Order: %s)", item.symbol, c_no, o_id)
            continue

        email_items_to_stage.append(item)
    return email_items_to_stage, already_in_portfolio, ""


def note_status(
    m: TradeDocumentMetadata, parsed_items: List[TradeImportItem], email_items_to_stage: List[TradeImportItem]
) -> Dict[str, Any]:
    """What is remembered about a mail without conflict until its trades are saved."""
    return {
        "status": "staged" if email_items_to_stage else "already_synced",
        "has_error": False,
        "uid": m.uid,
        "x_gm_msgid": m.x_gm_msgid,
        "subject": m.subject,
        "items": email_items_to_stage,
        "confirmation_no": parsed_items[0].confirmation_no if parsed_items else "",
        "order_ids": [it.order_id for it in parsed_items if it.order_id],
    }


def remember_active_emails(history: Dict[str, Any], email_status_map: Dict[str, Dict[str, Any]]) -> int:
    """Put the mails whose trades are all in the portfolio into the history; returns how many."""
    already_active_emails = {
        k: v for k, v in email_status_map.items()
        if v.get("status") == "already_synced" and not v.get("has_error")
    }
    if already_active_emails:
        now_iso = datetime.now().isoformat()
        synced_emails = history.setdefault("synced_emails", {})
        for msg_key, em_info in already_active_emails.items():
            synced_emails[msg_key] = {
                "uid": em_info.get("uid", ""),
                "x_gm_msgid": em_info.get("x_gm_msgid", ""),
                "synced_at": now_iso,
                "item_count": len(em_info.get("order_ids", [])),
                "confirmation_no": em_info.get("confirmation_no", ""),
                "order_ids": em_info.get("order_ids", []),
            }
    return len(already_active_emails)
