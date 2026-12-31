"""WealthX Trade Confirmation Synchronization Service (Hexagonal Architecture).

Coordinates end-to-end synchronization of WealthX trade confirmation notes from Gmail IMAP,
PDF parsing via isolated worker, conflict checking, staging, and atomic ledger commit.
"""
from contextlib import contextmanager
from datetime import datetime
import io
import json
import logging
import os
from typing import Any, Dict, Generator, List, Optional, Set, Tuple

import pypdf

from tools.portfolio.domain.models import PortfolioState, TradeImportItem
from tools.portfolio.ports.trade_ingestion_port import (
    InMemorySyncHistoryStore,
    SyncHistoryStorePort,
    TradeDocumentMetadata,
    TradeDocumentParserPort,
    TradeEmailSourcePort,
    TradeStagingPort,
)
from ._confirmation_sync import (
    NoteSource,
    _load_existing_ledger_identities,
    check_note_items,
    emails_to_read,
    note_status,
    read_note,
    remember_active_emails,
)
from .batch_trade_import_service import BatchTradeImportService

log = logging.getLogger(__name__)


_SOURCE = NoteSource(name="WEALTHX", label="WealthX ", missing_order_note="Reference No.")


def _item_to_preview_dict(it: TradeImportItem) -> Dict[str, Any]:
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


def _create_warning_info(
    m: TradeDocumentMetadata,
    reason: str,
) -> Dict[str, Any]:
    return {
        "message_id": m.message_id,
        "attachment_id": m.attachment_id,
        "subject": m.subject,
        "filename": m.filename or "wealthx_confirmation_note.pdf",
        "received_at": m.received_at,
        "reason": reason,
        "can_preview": bool(m.attachment_id or m.message_id),
    }


class WealthXSyncService:
    """Application service for end-to-end WealthX synchronization."""

    def __init__(
        self,
        email_source: TradeEmailSourcePort,
        parser: TradeDocumentParserPort,
        staging: TradeStagingPort,
        batch_import_service: BatchTradeImportService,
        history_store: Optional[SyncHistoryStorePort] = None,
    ):
        self.email_source = email_source
        self.parser = parser
        self.staging = staging
        self.batch_import_service = batch_import_service
        self.history_store = history_store or InMemorySyncHistoryStore()
        self._scan_provenance: Dict[str, Dict[str, Any]] = {}

    def scan_emails(self, query: str = "", limit: int = 500) -> List[TradeDocumentMetadata]:
        return self.email_source.search_wealthx_emails(query=query, limit=limit)

    def get_email_pdf(
        self,
        message_id: str,
        attachment_id: str,
        password: Optional[str] = None,
        decrypt: bool = True,
    ) -> Tuple[bytes, str]:
        """Fetch PDF bytes for an email attachment, optionally decrypting it."""
        pdf_bytes = self.email_source.fetch_pdf_attachment(message_id=message_id, attachment_id=attachment_id)
        filename = f"wealthx_{message_id}.pdf"

        if not decrypt:
            return pdf_bytes, filename

        effective_password = (password.strip() if password and password.strip() else None) or os.getenv("WEALTHX_PDF_PASSWORD", "")
        try:
            reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
            if reader.is_encrypted:
                if effective_password:
                    decrypt_res = reader.decrypt(effective_password)
                    if decrypt_res == 0:
                        log.warning("WealthX PDF decryption failed: invalid password")
                        return pdf_bytes, filename
                else:
                    return pdf_bytes, filename

            writer = pypdf.PdfWriter()
            for page in reader.pages:
                writer.add_page(page)
            buf = io.BytesIO()
            writer.write(buf)
            return buf.getvalue(), filename
        except Exception as e:
            log.warning("Error decrypting WealthX PDF: %s", e)
            return pdf_bytes, filename

    def get_email_pdf_text(
        self,
        message_id: str,
        attachment_id: str,
        password: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch PDF, decrypt, and extract raw text from each page."""
        pdf_bytes, filename = self.get_email_pdf(
            message_id=message_id,
            attachment_id=attachment_id,
            password=password,
            decrypt=True,
        )
        try:
            reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
            if reader.is_encrypted:
                effective_password = (password.strip() if password and password.strip() else None) or os.getenv("WEALTHX_PDF_PASSWORD", "")
                if effective_password:
                    reader.decrypt(effective_password)

            pages = []
            for idx, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                pages.append({
                    "page_number": idx + 1,
                    "text": txt,
                })
            return {
                "message_id": message_id,
                "attachment_id": attachment_id,
                "filename": filename,
                "page_count": len(pages),
                "pages": pages,
            }
        except Exception as e:
            log.error("Error extracting text from WealthX PDF: %s", e)
            raise ValueError(f"ไม่สามารถอ่านข้อความจากไฟล์ PDF: {e}") from e

    def parse_and_stage_email(
        self,
        message_id: str,
        attachment_id: str,
        password: Optional[str] = None,
        session_id: Optional[str] = None,
        portfolio_id: str = "default",
    ) -> Tuple[str, List[TradeImportItem]]:
        pdf_bytes = self.email_source.fetch_pdf_attachment(message_id=message_id, attachment_id=attachment_id)
        items = self.parser.parse_confirmation_pdf(pdf_bytes=pdf_bytes, password=password)
        scan_id = self.staging.stage_items(items=items, session_id=session_id)

        # Stage provenance so commit_staged can persist to .sync_history across HTTP requests
        account_email = os.getenv("GMAIL_IMAP_USER", "")
        email_info = {
            "status": "staged",
            "has_error": False,
            "uid": "",
            "x_gm_msgid": message_id,
            "subject": "",
            "items": items,
            "confirmation_no": items[0].confirmation_no if items else "",
            "order_ids": [it.order_id for it in items if it.order_id],
        }
        prov = {
            "account_email": account_email,
            "portfolio_id": portfolio_id,
            "emails": {message_id: email_info},
        }
        self.staging.stage_provenance(scan_id=scan_id, provenance=prov, session_id=session_id)
        self._scan_provenance[scan_id] = prov
        return scan_id, items

    def parse_and_stage_upload(
        self,
        pdf_bytes: bytes,
        password: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Tuple[str, List[TradeImportItem]]:
        items = self.parser.parse_confirmation_pdf(pdf_bytes=pdf_bytes, password=password)
        scan_id = self.staging.stage_items(items=items, session_id=session_id)
        return scan_id, items

    def get_staged(self, scan_id: str, session_id: Optional[str] = None) -> List[TradeImportItem]:
        return self.staging.get_staged_items(scan_id=scan_id, session_id=session_id)

    def stream_batch_sync(
        self,
        password: Optional[str] = None,
        force_rescan: bool = False,
        portfolio_id: str = "default",
        session_id: Optional[str] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Stream real-time discovery, parsing, validation, and staging of all WealthX confirmation notes."""
        yield {
            "event": "start",
            "data": {
                "message": "กำลังค้นหาเอกสาร Confirmation Note ทั้งหมดจาก WealthX (noreply@wealthx.co)...",
                "force_rescan": force_rescan,
            },
        }

        # 1. Search all WealthX confirmation emails
        emails = self.email_source.search_wealthx_emails(query="", limit=500)
        total_found = len(emails)
        account_email = os.getenv("GMAIL_IMAP_USER", "")
        if emails and emails[0].account_email:
            account_email = emails[0].account_email

        # 2. Check sync history with smart active ledger reconciliation
        history = self.history_store.load_history("wealthx", portfolio_id, account_email)
        synced_map = history.get("synced_emails", {})
        repo = getattr(self.batch_import_service, "repo", None)
        existing_identity_map = _load_existing_ledger_identities(
            portfolio_id=portfolio_id, repo=repo, history_store=self.history_store
        )

        emails_to_process, skipped_count = emails_to_read(
            emails, synced_map, existing_identity_map, force_rescan, _SOURCE
        )

        yield {
            "event": "discovered",
            "data": {
                "total_found": total_found,
                "to_process": len(emails_to_process),
                "already_synced": skipped_count,
            },
        }

        if not emails_to_process:
            yield {
                "event": "complete",
                "data": {
                    "scan_id": "",
                    "item_count": 0,
                    "items": [],
                    "warnings": [],
                    "skipped_synced_count": skipped_count,
                    "already_in_portfolio_count": skipped_count,
                    "message": "เอกสารทั้งหมดได้รับการประมวลผลแล้ว (ไม่มีรายการใหม่)",
                },
            }
            return

        # 3. Prepare conflict checking structures
        batch_identity_map: Dict[Tuple[str, str], TradeImportItem] = {}
        all_valid_items: List[TradeImportItem] = []
        email_status_map: Dict[str, Dict[str, Any]] = {}
        warnings: List[Dict[str, str]] = []
        total_already_in_portfolio = 0

        total_to_process = len(emails_to_process)

        for idx, m in enumerate(emails_to_process):
            msg_key = m.x_gm_msgid or m.message_id
            pct = round(((idx) / total_to_process) * 100, 1)

            yield {
                "event": "progress",
                "data": {
                    "current": idx + 1,
                    "total": total_to_process,
                    "percent": pct,
                    "items_found": len(all_valid_items),
                    "subject": m.subject,
                    "message_id": m.message_id,
                },
            }

            parsed_items, problem = read_note(self.email_source, self.parser, m, password)
            if problem:
                warn_info = _create_warning_info(m, problem)
                warnings.append(warn_info)
                email_status_map[msg_key] = {"status": "quarantined", "has_error": True, "reason": problem}
                yield {"event": "warning", "data": warn_info}
                continue

            email_items_to_stage, already_in_portfolio, conflict = check_note_items(
                m, parsed_items, existing_identity_map, batch_identity_map, _SOURCE
            )
            total_already_in_portfolio += already_in_portfolio
            if conflict:
                warn_info = _create_warning_info(m, conflict)
                warnings.append(warn_info)
                yield {"event": "warning", "data": warn_info}
                email_status_map[msg_key] = {
                    "status": "quarantined",
                    "has_error": True,
                    "uid": m.uid,
                    "x_gm_msgid": m.x_gm_msgid,
                    "subject": m.subject,
                }
                continue

            for item in email_items_to_stage:
                batch_identity_map[(item.confirmation_no.strip(), (item.order_id or "").strip())] = item
                all_valid_items.append(item)
            email_status_map[msg_key] = note_status(m, parsed_items, email_items_to_stage)

        # 4. Stage valid items and persist provenance
        scan_id = ""
        if all_valid_items:
            scan_id = self.staging.stage_items(items=all_valid_items, session_id=session_id)
            prov = {
                "account_email": account_email,
                "portfolio_id": portfolio_id,
                "emails": email_status_map,
            }
            self.staging.stage_provenance(scan_id=scan_id, provenance=prov, session_id=session_id)
            self._scan_provenance[scan_id] = prov

        # 5. For emails verified to already have all items active in portfolio, record sync history right away
        active_count = remember_active_emails(history, email_status_map)
        if active_count:
            self.history_store.save_history("wealthx", portfolio_id, account_email, history)

        dto_items = [_item_to_preview_dict(it) for it in all_valid_items]

        yield {
            "event": "complete",
            "data": {
                "scan_id": scan_id,
                "item_count": len(dto_items),
                "items": dto_items,
                "warnings": warnings,
                "skipped_synced_count": skipped_count,
                "already_in_portfolio_count": total_already_in_portfolio,
                "message": (
                    f"พบ {len(dto_items)} รายการใหม่/กู้คืนที่พร้อมนำเข้า"
                    if dto_items
                    else f"เอกสารทั้งหมดได้รับการประมวลผลแล้ว (มีในพอร์ตแล้ว {active_count + skipped_count} ฉบับ)"
                ),
            },
        }

    def commit_staged(
        self,
        scan_id: str,
        session_id: Optional[str] = None,
        portfolio_id: str = "default",
        selected_item_ids: Optional[List[str]] = None,
    ) -> PortfolioState:
        """Atomic commit under unit of work lock, updating sync history only upon success."""
        items = self.staging.get_staged_items(scan_id=scan_id, session_id=session_id)
        if selected_item_ids is not None:
            selected_set = set(selected_item_ids)
            items = [item for item in items if item.item_id in selected_set]

        if not items:
            raise ValueError("ไม่มีรายการใดถูกเลือกเพื่อนำเข้าสู่ระบบ")

        state = self.batch_import_service.execute_batch_import(items=items, portfolio_id=portfolio_id)
        self.staging.delete_staged(scan_id=scan_id, session_id=session_id)

        # Update sync history for emails whose trades were successfully committed
        provenance = self.staging.pop_provenance(scan_id=scan_id, session_id=session_id)
        if not provenance:
            provenance = self._scan_provenance.pop(scan_id, None)

        if provenance:
            account_email = provenance.get("account_email", "")
            history = self.history_store.load_history("wealthx", portfolio_id, account_email)
            synced_emails = history.setdefault("synced_emails", {})
            now_iso = datetime.now().isoformat()

            committed_order_ids = {it.order_id for it in items if it.order_id}
            committed_confirmations = {it.confirmation_no for it in items if it.confirmation_no}

            for msg_key, email_info in provenance.get("emails", {}).items():
                if email_info.get("status") in ("staged", "already_synced") and not email_info.get("has_error"):
                    if selected_item_ids is not None:
                        email_conf = email_info.get("confirmation_no", "")
                        email_orders = set(email_info.get("order_ids", []))
                        is_committed = (email_conf in committed_confirmations) or bool(email_orders.intersection(committed_order_ids))
                        if not is_committed and email_info.get("status") != "already_synced":
                            continue

                    synced_emails[msg_key] = {
                        "uid": email_info.get("uid", ""),
                        "x_gm_msgid": email_info.get("x_gm_msgid", ""),
                        "synced_at": now_iso,
                        "item_count": len(email_info.get("items", [])) or len(email_info.get("order_ids", [])),
                        "confirmation_no": email_info.get("confirmation_no", ""),
                        "order_ids": email_info.get("order_ids", []),
                    }

            self.history_store.save_history("wealthx", portfolio_id, account_email, history)

        return state
