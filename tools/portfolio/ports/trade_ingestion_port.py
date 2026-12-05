"""Trade Ingestion Ports (Hexagonal Architecture).

Defines abstract interfaces for:
1. TradeEmailSourcePort: Fetching confirmation emails & raw PDF attachments.
2. TradeDocumentParserPort: Isolated parsing of PDF bytes into canonical TradeImportItem.
3. TradeStagingPort: Temporary session-bound staging of parsed items before user review/commit.
"""
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, ConfigDict

from tools.portfolio.domain.models import TradeImportItem


class TradeDocumentMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    message_id: str
    attachment_id: str
    subject: str
    sender: str
    received_at: str
    filename: str
    size_bytes: int
    x_gm_msgid: str = ""
    uid: str = ""
    account_email: str = ""


class TradeEmailSourcePort(ABC):
    """Port for fetching trade confirmation documents from email (e.g. Gmail IMAP)."""

    @abstractmethod
    def search_dime_emails(
        self, query: str = "", limit: Optional[int] = 20, since_date: Optional[str] = None
    ) -> List[TradeDocumentMetadata]:
        """Search email inbox for Dime confirmation emails."""
        pass

    @abstractmethod
    def search_wealthx_emails(
        self, query: str = "", limit: Optional[int] = None, since_date: Optional[str] = None
    ) -> List[TradeDocumentMetadata]:
        """Search email inbox for WealthX confirmation emails (Trade Confirmations only)."""
        pass

    @abstractmethod
    def search_scbam_emails(self, query: str = "", limit: Optional[int] = None) -> List[TradeDocumentMetadata]:
        """Search email inbox for SCBAM Fund Click confirmation emails."""
        pass

    def search_arr_gold_emails(
        self, query: str = "", limit: Optional[int] = None, since_date: Optional[str] = None
    ) -> List[TradeDocumentMetadata]:
        """Search email inbox for ARR Gold Trading confirmation emails."""
        return []

    @abstractmethod
    def fetch_pdf_attachment(self, message_id: str, attachment_id: str) -> bytes:
        """Fetch raw bytes of a PDF attachment given message and attachment ID."""
        pass

    @abstractmethod
    def fetch_email_html_body(self, message_id: str) -> str:
        """Fetch raw HTML body of an email given message ID."""
        pass


class TradeDocumentParserPort(ABC):
    """Port for parsing confirmation PDF documents into domain TradeImportItem records."""

    @abstractmethod
    def parse_confirmation_pdf(self, pdf_bytes: bytes, password: Optional[str] = None) -> List[TradeImportItem]:
        """Parse raw PDF bytes into a list of canonical TradeImportItem."""
        pass


class TradeStagingPort(ABC):
    """Port for staging parsed trade import items in-memory prior to commitment."""

    @abstractmethod
    def stage_items(
        self,
        items: List[TradeImportItem],
        ttl_seconds: int = 1800,
        session_id: Optional[str] = None,
    ) -> str:
        """Stage parsed items and return a unique scan_id."""
        pass

    @abstractmethod
    def get_staged_items(
        self,
        scan_id: str,
        session_id: Optional[str] = None,
    ) -> List[TradeImportItem]:
        """Retrieve staged items for a given scan_id and session_id."""
        pass

    @abstractmethod
    def delete_staged(
        self,
        scan_id: str,
        session_id: Optional[str] = None,
    ) -> None:
        """Delete staged items for a given scan_id and session_id."""
        pass

    def stage_provenance(
        self,
        scan_id: str,
        provenance: Dict[str, Any],
        session_id: Optional[str] = None,
    ) -> None:
        """Stage scan provenance metadata associated with a scan_id."""
        pass

    def get_provenance(
        self,
        scan_id: str,
        session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve scan provenance metadata without removing it."""
        return None

    def pop_provenance(
        self,
        scan_id: str,
        session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Pop scan provenance metadata for a given scan_id."""
        return None


class SyncHistoryStorePort(ABC):
    """Port for persisting broker sync history and reading fallback ledger rows."""

    @abstractmethod
    def load_history(self, broker: str, portfolio_id: str, account_email: str) -> Dict[str, Any]:
        """Load broker sync history state."""
        pass

    @abstractmethod
    def save_history(
        self,
        broker: str,
        portfolio_id: str,
        account_email: str,
        history: Dict[str, Any],
    ) -> None:
        """Atomically persist broker sync history state."""
        pass

    def read_trade_log_rows(self, portfolio_id: str) -> List[Dict[str, str]]:
        """Optional fallback reader for active trade log rows when repository UoW is unavailable."""
        return []


class InMemorySyncHistoryStore(SyncHistoryStorePort):
    """In-memory default SyncHistoryStorePort for isolated unit testing without disk I/O."""

    def __init__(self) -> None:
        self._store: Dict[tuple[str, str, str], Dict[str, Any]] = {}

    def load_history(self, broker: str, portfolio_id: str, account_email: str) -> Dict[str, Any]:
        key = (broker, portfolio_id, (account_email or "default").strip().lower())
        existing = self._store.get(key)
        if existing is None:
            return {
                "account_email": account_email,
                "portfolio_id": portfolio_id,
                "synced_emails": {},
            }
        data = dict(existing)
        data["synced_emails"] = dict(existing.get("synced_emails") or {})
        return data

    def save_history(
        self,
        broker: str,
        portfolio_id: str,
        account_email: str,
        history: Dict[str, Any],
    ) -> None:
        key = (broker, portfolio_id, (account_email or "default").strip().lower())
        copied = dict(history)
        copied["synced_emails"] = dict(history.get("synced_emails") or {})
        self._store[key] = copied


class ScbamHtmlParserPort(ABC):
    """Port for parsing SCBAM Fund Click HTML confirmation emails."""

    @abstractmethod
    def parse_html(self, html_content: str) -> Optional[Any]:
        """Parse SCBAM HTML email body into a structured order record or None."""
        pass
