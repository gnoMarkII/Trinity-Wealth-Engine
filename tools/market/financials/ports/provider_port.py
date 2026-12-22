"""Financial Provider Port Interface."""
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional
from tools.market.financials.domain.models import FinancialStatementsDTO


class FinancialStatementProviderPort(ABC):
    """Outbound Port: Ingestion Contract for Financial Statements Data Sources"""

    @abstractmethod
    def fetch_statements(self, ticker: str, provider_symbol: str) -> FinancialStatementsDTO:
        """ดึงและประกอบร่างงบการเงินทั้งหมด (Income, BS, CF, Non-GAAP, Ratios, Warnings) ในรอบเดียว"""
        ...

    def has_new_filings(self, ticker: str, since: datetime) -> Optional[bool]:
        """บอกว่ามีงบใหม่ตั้งแต่ ``since`` หรือไม่ โดยไม่ดาวน์โหลดงบ (None = ผู้ให้บริการนี้ตรวจไม่ได้)"""
        return None
