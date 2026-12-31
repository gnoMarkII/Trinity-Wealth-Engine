"""Composite US Financial Provider Adapter.

Composes EdgarSubclient and Sec8KSubclient to fetch 10-K, 10-Q, and 8-K filings,
delegating all parsing, normalization, validation, and calculations to domain services.
"""
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from tools.market.financials.adapters.edgar_subclient import EdgarSubclient, has_statements
from tools.market.financials.adapters.sec_8k_subclient import Sec8KSubclient, filed_near
from tools.market.financials.adapters.us_filings.annual import read_years
from tools.market.financials.adapters.us_filings.answer import make_answer
from tools.market.financials.adapters.us_filings.fourth_quarter import add_fourth_quarters
from tools.market.financials.adapters.us_filings.quarterly import read_quarters
from tools.market.financials.adapters.us_filings.records import Filed, Notes, Releases
from tools.market.financials.domain.fiscal_calendar import parse_period_date
from tools.market.financials.domain.models import FinancialStatementsDTO
from tools.market.financials.domain.normalizer import collect_distinct_authoritative_filings
from tools.market.financials.domain.stock_splits import SPLITS_UNCHECKED_WARNING, StockSplit
from tools.market.financials.ports.provider_port import FinancialStatementProviderPort

log = logging.getLogger(__name__)


def _newest(filings: list[Any], originals: int) -> list[Any]:
    """The newest filings holding this many originals, with the amendments filed among them."""
    newest: list[Any] = []
    for filing in sorted(filings, key=lambda f: str(getattr(f, "filing_date", "")), reverse=True):
        newest.append(filing)
        originals -= not str(getattr(filing, "form", "")).endswith("/A")
        if originals <= 0:
            break
    return newest


class CompositeUsFinancialProvider(FinancialStatementProviderPort):
    """Implementation of FinancialStatementProviderPort for US Market (SEC EDGAR + 8-K Press Release)."""

    def __init__(
        self,
        edgar_subclient: Optional[EdgarSubclient] = None,
        sec_8k_subclient: Optional[Sec8KSubclient] = None,
        split_source: Optional[Callable[[str], Optional[list[StockSplit]]]] = None,
    ):
        self._edgar_client = edgar_subclient or EdgarSubclient()
        self._sec_8k_client = sec_8k_subclient or Sec8KSubclient()
        self._split_source = split_source

    def fetch_statements(self, ticker: str, provider_symbol: str) -> Optional[FinancialStatementsDTO]:
        """ดึงข้อมูลงบการเงินของหุ้น US ผ่าน SEC EDGAR และ 8-K Press Release"""
        filings_tuple = self._edgar_client.get_company_filings(ticker)
        if not filings_tuple:
            return None

        all_10k, all_10q, all_8k = filings_tuple
        # Selecting by period reads each document.
        self._edgar_client.prefetch(_newest(all_10k, 5) + _newest(all_10q, 12))
        authoritative_10k = collect_distinct_authoritative_filings(all_10k, 5, has_statements)
        authoritative_10q = collect_distinct_authoritative_filings(all_10q, 12, has_statements)

        if not authoritative_10k and not authoritative_10q:
            log.warning("No 10-K or 10-Q filings found for %s", ticker)
            return None

        period_ends = [
            end
            for f in authoritative_10k + authoritative_10q
            if (end := parse_period_date(getattr(f, "period_of_report", ""))) is not None
        ]
        all_8k = [f for f in all_8k if filed_near(f, period_ends)]
        # The press releases download while the statements are read.
        with ThreadPoolExecutor(max_workers=1) as executor:
            press_releases = executor.submit(self._edgar_client.prefetch, all_8k)
            statements = self._edgar_client.read_statements(authoritative_10k + authoritative_10q)
            press_releases.result()
        filed = Filed(authoritative_10k, authoritative_10q, statements)
        splits = self._split_source(ticker) if self._split_source else []
        notes = Notes(splits or [], filed.sources(), [SPLITS_UNCHECKED_WARNING] if splits is None else [])
        releases = Releases(self._sec_8k_client, all_8k)
        years = read_years(filed, notes, releases)
        quarters = read_quarters(filed, notes, releases)
        add_fourth_quarters(years, quarters, notes, releases)
        return make_answer(ticker, provider_symbol, years, quarters, notes)

    def has_new_filings(self, ticker: str, since: datetime) -> Optional[bool]:
        filings = self._edgar_client.get_company_filings(ticker)
        if not filings:
            return None
        # SEC dates filings in New York time. One dated on the day of the sync may have come after it.
        since_day = since.astimezone(ZoneInfo("America/New_York")).date()
        dates = [parse_period_date(getattr(f, "filing_date", None)) for group in filings for f in group]
        if any(day is not None and day >= since_day for day in dates):
            return True
        # A split changes the EPS of every earlier filing.
        splits = self._split_source(ticker) if self._split_source else []
        if splits is None:
            return None
        return any(split.effective >= since_day for split in splits)
