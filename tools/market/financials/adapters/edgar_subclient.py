"""Sub-client for SEC EDGAR Filings Query and Retrieval."""
import logging
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable, Optional

from core.data_health import Outcome, reason_of, report

log = logging.getLogger(__name__)

# edgartools itself holds all threads together to 9 requests per second, below SEC's limit.
_PREFETCH_WORKERS = 6
# Each process holds the library and one filing at a time, a few hundred MB for a large bank.
_READ_WORKERS = 3
# Starting the processes takes a few seconds, which only large filings repay.
_WORTH_PROCESSES_SECONDS = 10.0
# Several companies can load at once; one set of processes at a time keeps memory in bounds.
_PROCESSES_IN_USE = threading.Lock()
# Five annual reports and the quarters since the last one were all filed within this time.
_RECENT_DAYS = 6 * 366
_ANNUAL_REPORTS = 5


# Companies that now file under another number, the newest first. Each has been checked: the reports under both give the
# same amounts for the periods that they share. The library knows only the first number that a ticker had.
_NUMBERS = {"XOM": (2115436, 34088), "XPRO": (2126198, 1575828), "CLBK": (2115119, 1723596)}


def sec_numbers(symbol: str) -> tuple[int | str, ...]:
    """What to ask the SEC's library for: every number of the company, or its ticker."""
    return _NUMBERS.get(symbol.upper(), (symbol.replace(".", "-"),))


def is_earnings_release(filing: Any) -> bool:
    """Tell whether an 8-K reports results (Item 2.02). One without item data is kept."""
    items = getattr(filing, "items", None)
    return not items or "2.02" in str(items)


def statement_to_dataframe(statement: Any) -> Any:
    """Convert an XBRL statement, looking up only the display sign of each line.

    edgartools also runs a fact query per line for balance, weight and parents, which nothing here
    uses and which takes most of the conversion time. If its internals change, its own full
    conversion is used.
    """
    def add_display_sign(df: Any) -> Any:
        signs: dict[str, Any] = {}
        for item in statement.get_raw_data():
            concept = item.get("concept")
            if concept and concept not in signs:
                signs[concept] = next(iter((item.get("preferred_signs") or {}).values()), None)
        df["preferred_sign"] = df["concept"].map(signs)
        return df

    if not hasattr(statement, "_add_metadata_columns"):
        return statement.to_dataframe()
    original = statement._add_metadata_columns

    def add_columns(df: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return add_display_sign(df)
        except Exception as exc:
            log.warning("Falling back to the full statement conversion: %s", exc)
            return original(df, *args, **kwargs)

    statement._add_metadata_columns = add_columns
    return statement.to_dataframe()


def has_statements(filing: Any) -> bool:
    """Tell whether a filing carries accounts; many amendments only add exhibits."""
    try:
        statements = filing.xbrl().statements
        return bool(statements.income_statement() or statements.balance_sheet())
    except Exception as exc:
        log.info("No statements in SEC filing %s: %s", getattr(filing, "accession_no", "N/A"), exc)
        return False


def statement_currency(xbrl: Any, statement: Any, period_end: str) -> Optional[str]:
    """Currency of a statement's amounts for one period, or None when the filing does not tell.

    A filing also lists units used only in its notes, so just the lines of the statement count.
    """
    try:
        counts: Counter[str] = Counter()
        for line in statement.get_raw_data():
            for period, unit in (line.get("units") or {}).items():
                # The unit's name is free text, only its measure is standard.
                measure = (xbrl.units.get(unit) or {}).get("measure") if str(period).endswith(period_end) else None
                if found := re.fullmatch(r"iso4217:([A-Z]{3})", str(measure)):
                    counts[found[1]] += 1
        return counts.most_common(1)[0][0] if counts else None
    except Exception as exc:
        log.warning("Could not read the currency of a statement for %s: %s", period_end, exc)
        return None


@dataclass(frozen=True)
class FiledStatements:
    """The statements of one filing as tables. A statement that is missing or could not be read is None."""
    income: Any = None
    balance_sheet: Any = None
    cash_flow: Any = None
    currency: Optional[str] = None


def read_statements(filing: Any) -> FiledStatements:
    """Read a filing's statements. A failure is logged and leaves the statements read before it."""
    found: dict[str, Any] = {}
    period_end = str(getattr(filing, "period_of_report", ""))[:10]
    try:
        xbrl = filing.xbrl()
        if xbrl and xbrl.statements:
            if income := xbrl.statements.income_statement():
                found["currency"] = statement_currency(xbrl, income, period_end)
                found["income"] = statement_to_dataframe(income)
            if balance_sheet := xbrl.statements.balance_sheet():
                found["balance_sheet"] = statement_to_dataframe(balance_sheet)
            if cash_flow := xbrl.statements.cash_flow_statement():
                found["cash_flow"] = statement_to_dataframe(cash_flow)
    except Exception as exc:
        log.warning("Error reading %s %s: %s", getattr(filing, "form", "filing"), period_end, exc)
    return FiledStatements(**found)


def list_recent_filings_only(company: Any) -> Optional[Callable[[], None]]:
    """Make the company list only recent filings, or do nothing when the library's internals changed.

    SEC splits the list into pages of about 2,000 filings and the library reads all of them one by one.
    A bank that issues notes every day has over 70. Returns a function that brings the older pages back,
    or None when none was left out.
    """
    try:
        from edgar.config import SEC_DATA_URL
        from edgar.httprequests import download_json

        data = company.data
        pages = list(data._files)
        cutoff = (date.today() - timedelta(days=_RECENT_DAYS)).isoformat()
        recent = [page for page in pages if page["filingTo"] >= cutoff]
        newest_part = data.filings
        # The library reads each page again right after, from its cache.
        with ThreadPoolExecutor(max_workers=_PREFETCH_WORKERS) as executor:
            list(executor.map(lambda page: download_json(f"{SEC_DATA_URL}/submissions/{page['name']}"), recent))
    except Exception as exc:
        log.info("Listing all SEC filings one page at a time: %s", exc)
        return None
    if len(recent) == len(pages):
        return None

    def bring_back() -> None:
        data.filings, data._files, data._loaded_all_filings = newest_part, pages, False

    data._files = recent
    return bring_back


class EdgarSubclient:
    """Sub-client สำหรับการดึงเอกสาร SEC EDGAR (10-K, 10-Q, 8-K) โดยรองรับ Dependency Injection สำหรับ Test"""

    def __init__(self, company_factory: Optional[Callable[[str], Any]] = None):
        self._company_factory = company_factory

    def init_identity(self) -> bool:
        """ตั้งค่าตัวตน SEC User-Agent Identity ตามมาตรฐาน SEC Fair Access"""
        if self._company_factory is not None:
            return True
        ua = os.environ.get("SEC_EDGAR_USER_AGENT", "").strip()
        if not ua or "@" not in ua:
            log.warning("SEC_EDGAR_USER_AGENT is not configured or invalid (requires Name and Email). Skipping EDGAR.")
            return False
        try:
            from edgar import set_identity
            set_identity(ua)
            return True
        except Exception as e:
            log.warning("Failed to initialize SEC EDGAR identity: %s", e)
            return False

    def get_company_filings(self, ticker: str) -> Optional[tuple[list[Any], list[Any], list[Any]]]:
        """ดึงรายการ Filings (10-K, 10-Q, 8-K) ของบริษัท

        Returns:
            Optional[tuple[list[10-K], list[10-Q], list[8-K]]]: None หากดึงไม่สำเร็จ
        """
        if not self.init_identity():
            return None

        try:
            if self._company_factory:
                companies = [self._company_factory(ticker)]
            else:
                from edgar import Company
                companies = [Company(number) for number in sec_numbers(ticker)]

            bring_back_older = [] if self._company_factory else [b for b in map(list_recent_filings_only, companies) if b]

            def filed(form: str) -> list[Any]:
                return [filing for company in companies for filing in company.get_filings(form=[form, f"{form}/A"]) or []]

            filings_10k = filed("10-K")
            if bring_back_older and sum(f.form == "10-K" for f in filings_10k) < _ANNUAL_REPORTS:
                for bring_back in bring_back_older:
                    bring_back()
                filings_10k = filed("10-K")
            filings_10q = filed("10-Q")
            filings_8k = [f for f in filed("8-K") if is_earnings_release(f)]
            report("equity.financials_sec", Outcome.OK, ticker)

            return filings_10k, filings_10q, filings_8k
        except Exception as e:
            log.warning("Failed to fetch SEC EDGAR filings for %s: %s", ticker, e)
            unknown = type(e).__name__ == "CompanyNotFoundError"
            report("equity.financials_sec", Outcome.EMPTY if unknown else Outcome.FAILED, ticker, reason_of(e))
            return None

    def read_statements(self, filings: list[Any]) -> list[FiledStatements]:
        """Read the statements of every filing, in the order given.

        Reading is pure computation, so threads would not make it faster. When the first filing shows that
        the rest will take long, as for a large bank, several processes share them.
        """
        if not filings:
            return []
        started = time.monotonic()
        first, rest = read_statements(filings[0]), filings[1:]
        expected = (time.monotonic() - started) * len(rest)
        large = self._company_factory is None and expected > _WORTH_PROCESSES_SECONDS
        if large and _PROCESSES_IN_USE.acquire(blocking=False):
            try:
                with ProcessPoolExecutor(max_workers=_READ_WORKERS) as executor:
                    return [first, *executor.map(read_statements, rest)]
            except Exception as exc:
                log.warning("Reading SEC filings one by one, because processes failed: %s", exc)
            finally:
                _PROCESSES_IN_USE.release()
        return [first, *map(read_statements, rest)]

    def prefetch(self, filings: list[Any]) -> None:
        """Download the filings' documents at the same time. One that fails is fetched again when it is read."""
        def load(filing: Any) -> None:
            try:
                filing.sgml()
            except Exception as exc:
                log.warning("Could not prefetch SEC filing %s: %s", getattr(filing, "accession_no", "N/A"), exc)

        if filings:
            with ThreadPoolExecutor(max_workers=_PREFETCH_WORKERS) as executor:
                list(executor.map(load, filings))
