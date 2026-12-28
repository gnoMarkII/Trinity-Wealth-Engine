"""Sub-client for parsing 8-K Exhibit 99.1 Press Releases (Non-GAAP FCF and Q4 EPS)."""
import logging
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Optional
import pandas as pd
from tools.market.financials.domain.fiscal_calendar import parse_period_date
from tools.market.financials.domain.normalizer import table_to_grid, validate_sec_url

log = logging.getLogger(__name__)

# Parsed press releases of one load, keyed by the identity of the filing object.
ExhibitCache = dict[int, tuple[Optional[str], list[tuple[Any, str]]]]

_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_FULL_DATE = re.compile(_MONTH + r"\s+\d{1,2}\s*,?\s*(20\d{2})", re.IGNORECASE)

_OCF_LABELS = ("operating activities", "operating cash flow")
_CAPEX_LABELS = (
    "purchases of property", "purchase of property", "purchases related to property", "payments for property",
    "capital expenditures", "additions to property", "payments to acquire property",
)
_NOT_AN_AMOUNT = re.compile(r"%|\b(margins?|percent(age)?|per share|rates?|ratios?)\b")
# Tables in billions are rounded too far to tell periods apart or to be shown as the company's figure.
_SCALES = (Decimal(1_000_000), Decimal(1_000), Decimal(1))


def _find_period_column(rows: list[Any], table_text: str, period_end: Any) -> Optional[int]:
    """Return the position of the period among the table's value columns, or None if it is not named."""
    # The quarter's columns must come first; otherwise the first match would be the full year.
    text = table_text.lower()
    quarter_at = re.search(r"three months|quarter ended", text)
    year_at = re.search(r"twelve months|year ended", text)
    if year_at and (not quarter_at or year_at.start() < quarter_at.start()):
        return None

    target = (period_end.strftime("%b").lower(), str(period_end.year))
    for row in rows:
        cells = [c.get_text(" ").replace("\xa0", " ") for c in row.find_all(["td", "th"])]
        dates = [(m.group(1).lower(), m.group(2)) for cell in cells if (m := _FULL_DATE.search(cell))]
        if target in dates:
            return dates.index(target)

    # Day and year sit in separate header rows ("Quarter Ended December 31," above "2024 | 2025").
    month = re.search(_MONTH + r"\s+\d{1,2}\b", table_text, re.IGNORECASE)
    if not month or month.group(1).lower() != target[0]:
        return None
    for row in rows:
        cells = [c.get_text(" ").strip() for c in row.find_all(["td", "th"])]
        years = [m.group(0) for cell in cells if (m := re.match(r"20\d{2}\b", cell))]
        if years:
            return years.index(target[1]) if target[1] in years else None
    return None


def _parse_eps(cell_text: str) -> Optional[float]:
    """Parse one per-share cell. "(0.12)" is a loss; "1,234" is a share count and "2025" a heading."""
    cleaned = cell_text.replace("$", "").strip()
    if "." not in cleaned:
        return None
    negative = cleaned.startswith("(")
    try:
        value = float(cleaned.strip("() "))
    except ValueError:
        return None
    return -value if negative else value


def _read_eps_rows(rows: list[Any], column: int) -> tuple[Optional[float], Optional[float]]:
    """Return GAAP (basic, diluted) EPS from the given value column, skipping share-count rows.

    A company with discontinued operations also states EPS of continuing operations, usually first;
    that one is used only when the table has no EPS of the whole company.
    """
    whole: dict[str, float] = {}
    continuing: dict[str, float] = {}
    counting_shares = continuing_section = False
    for row in rows:
        cells = [t for c in row.find_all(["td", "th"]) if (t := c.get_text(" ").replace("\xa0", " ").strip())]
        if not cells:
            continue
        label = cells[0].lower()
        is_share_count = "weighted" in label or "shares used" in label or "outstanding" in label
        if len(cells) == 1:
            counting_shares = is_share_count
            continuing_section = "continuing operations" in label
            continue
        if counting_shares or is_share_count or "non-gaap" in label:
            continue
        values = [v for cell in cells[1:] if (v := _parse_eps(cell)) is not None]
        if len(values) <= column:
            continue
        if "discontinued" in label:
            continue
        found = continuing if continuing_section or "continuing operations" in label else whole
        kind = "diluted" if "diluted" in label or "assuming dilution" in label else "basic" if "basic" in label else None
        if kind:
            found.setdefault(kind, values[column])
    chosen = whole or continuing
    return chosen.get("basic"), chosen.get("diluted")


def _parse_amount(cell_text: str) -> Optional[tuple[Decimal, Decimal]]:
    """Return a table amount and the size of its last digit, or None. "(5" is negative: ")" can be its own cell."""
    text = cell_text.strip()
    if "%" in text:
        return None
    try:
        value = Decimal(text.strip("$()- ").replace(",", ""))
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    negative = text.lstrip("$ ").startswith(("(", "-"))
    return (-value if negative else value), Decimal(1).scaleb(int(value.as_tuple().exponent))


def _row_label(row: list[str]) -> str:
    return next((cell.strip() for cell in row[:2] if cell.strip()), "")


def _find_period_and_scale(grid: list[list[str]], target: Decimal) -> Optional[tuple[int, int, Decimal]]:
    """Locate the operating cash flow equal to ``target``: (row, column, dollars per table unit)."""
    # The last matching row starts the reconciliation when a full cash flow statement comes before it.
    for row_index in range(len(grid) - 1, -1, -1):
        row = grid[row_index]
        if not any(term in _row_label(row).lower() for term in _OCF_LABELS):
            continue
        for column in range(1, len(row)):
            parsed = _parse_amount(row[column])
            if parsed is None or not parsed[0]:
                continue
            amount, last_digit = parsed
            for scale in _SCALES:
                # A quarter derived from yearly totals can be off by one in the last printed digit.
                tolerance = abs(target) / 1000 + last_digit * scale
                if abs(amount * scale - target) <= tolerance:
                    return row_index, column, scale
    return None


def _is_free_cash_flow(label: str) -> bool:
    return "free cash flow" in label


def _add_up(
    rows: list[tuple[str, Decimal]], less_is_printed_signed: bool, unit: Decimal
) -> Optional[tuple[Decimal, list[tuple[str, Decimal]]]]:
    """Walk from operating cash flow down; return the last free cash flow line that equals the sum so far."""
    total = rows[0][1]
    steps: list[tuple[str, Decimal]] = []
    found = None
    for name, value in rows[1:]:
        label = name.lower()
        if _is_free_cash_flow(label):
            if abs(total - value) <= unit * (len(steps) + 1):
                found = value, list(steps)
            continue
        if len(steps) > 1 and abs(value - (total - rows[0][1])) <= unit * len(steps):
            continue  # a subtotal of the lines above
        if any(term in label for term in _CAPEX_LABELS):
            value = -abs(value)
        elif label.startswith(("less", "minus")) and not less_is_printed_signed:
            value = -value
        total += value
        steps.append((name, value))
    return found


def _read_reconciliation(
    grid: list[list[str]], operating: Decimal, calculated: Decimal, discontinued: Decimal = Decimal(0)
) -> tuple[bool, Optional[tuple[Decimal, str]]]:
    """Return (whether the table states a free cash flow, the period's (reported FCF, explanation) if it adds up)."""
    amounts = [_row_label(row).lower() for row in grid if any(_parse_amount(cell) for cell in row[1:])]
    if not any(_is_free_cash_flow(label) and not _NOT_AN_AMOUNT.search(label) for label in amounts):
        return False, None
    located = _find_period_and_scale(grid, operating)
    if located is None:
        return True, None
    first_row, column, scale = located
    rows = []
    for row in grid[first_row:]:
        name = _row_label(row)
        parsed = _parse_amount(row[column]) if len(row) > column else None
        if parsed is not None and not _NOT_AN_AMOUNT.search(name.lower()):
            rows.append((name, parsed[0] * scale))
            unit = parsed[1] * scale

    # "Less: x (5)" subtracts 5 in some releases and takes back a negative 5 in others; only one adds up.
    found = _add_up(rows, True, unit) or _add_up(rows, False, unit)
    if found is None:
        return True, None
    reported, steps = found
    named = [(name, value) for name, value in steps if value and not any(t in name.lower() for t in _CAPEX_LABELS)]
    if discontinued:
        named.insert(0, ("operating cash flow of discontinued operations, left out by the company", discontinued))
    rest = reported - calculated - sum((value for _, value in named), Decimal(0))
    if abs(rest) > Decimal(5_000_000):
        named.append(("other differences, such as how the company counts capital expenditure", rest))
    explanation = ", ".join(f"{name} ({value / 1_000_000:+.1f}M)" for name, value in named)
    return True, (reported, explanation or "no other items listed")


def filed_near(filing: Any, period_ends: Iterable[Any], max_days: int = 120) -> bool:
    """Tell whether a filing came 5 to ``max_days`` days after one of the period ends."""
    filed = parse_period_date(getattr(filing, "filing_date", None))
    return filed is not None and any(5 <= (filed - end).days <= max_days for end in period_ends)


class Sec8KSubclient:
    """Sub-client สำหรับการสกัดข้อมูลเฉพาะจาก 8-K Press Release (Q4 EPS และ Non-GAAP FCF Reconciliation)"""

    @staticmethod
    def _load_exhibit(filing: Any, exhibits: Optional[ExhibitCache]) -> tuple[Optional[str], list[tuple[Any, str]]]:
        """Return the press release's URL and its tables with their text, parsing each filing once per ``exhibits``."""
        if exhibits is not None and id(filing) in exhibits:
            return exhibits[id(filing)]

        from bs4 import BeautifulSoup

        loaded: tuple[Optional[str], list[tuple[Any, str]]] = (None, [])
        for att in getattr(filing, "attachments", []) or []:
            doc_name = str(getattr(att, "document", "")).lower()
            desc_name = str(getattr(att, "description", "")).lower()
            if "99" in doc_name or "ex-99" in desc_name or "press release" in desc_name or "earnings" in desc_name:
                content = att.download()
                if content:
                    url = validate_sec_url(getattr(att, "url", None) or getattr(filing, "url", None))
                    soup = BeautifulSoup(content, "html.parser")
                    loaded = (url, [(table, table.get_text(" ")) for table in soup.find_all("table")])
                break
        if exhibits is not None:
            exhibits[id(filing)] = loaded
        return loaded

    def extract_q4_eps(
        self, filings_8k: list[Any], fiscal_year: int, fy_period_end_date: str,
        exhibits: Optional[ExhibitCache] = None,
    ) -> tuple[Optional[float], Optional[float], Optional[str], Optional[date]]:
        """ค้นหา Basic EPS และ Diluted EPS ของ Q4 จาก 8-K Filing (Item 2.02 / Exhibit 99.1 Press Release)

        Returns:
            (basic, diluted, URL ของเอกสาร, วันที่ยื่น)
        """
        if not filings_8k:
            return None, None, None, None

        try:
            target_dt = pd.to_datetime(fy_period_end_date)

            for filing in filings_8k:
                f_date_raw = getattr(filing, "filing_date", None)
                if not f_date_raw:
                    continue
                f_dt = pd.to_datetime(str(f_date_raw)[:10])
                days_diff = (f_dt - target_dt).days

                # 8-K earnings release is usually published 5 to 100 days after FY end
                if not (5 <= days_diff <= 100):
                    continue

                exhibit_url, tables = self._load_exhibit(filing, exhibits)

                for t, text_t in tables:
                    words = text_t.lower()
                    if ("three months ended" not in words and "quarter ended" not in words) or (
                        "per share" not in words and "diluted" not in words
                    ):
                        continue

                    rows = t.find_all("tr")

                    target_col_idx = _find_period_column(rows, text_t, target_dt)
                    if target_col_idx is None:
                        continue

                    found_basic, found_diluted = _read_eps_rows(rows, target_col_idx)

                    if found_diluted is not None or found_basic is not None:
                        log.info(
                            "Found Q4 EPS in 8-K %s (%s): Basic=$%s, Diluted=$%s",
                            getattr(filing, "accession_number", ""),
                            exhibit_url,
                            found_basic,
                            found_diluted,
                        )
                        return found_basic, found_diluted, exhibit_url, f_dt.date()

        except Exception as e:
            log.warning("Error parsing 8-K Q4 EPS for FY %s: %s", fiscal_year, e)

        return None, None, None, None

    def extract_fcf_reconciliation(
        self,
        filings_8k: list[Any],
        period_end_date: str,
        operating_cash_flow: Optional[float],
        calculated_fcf: Optional[float],
        exhibits: Optional[ExhibitCache] = None,
        continuing_cash_flow: Optional[float] = None,
    ) -> tuple[Optional[float], Optional[float], Optional[str], Optional[str], Optional[str]]:
        """Read the company's own free cash flow for a period from its earnings releases.

        ``operating_cash_flow`` is the period's figure in the filed statements. The table column with
        the same figure is the right period, whatever its heading says. The table must also add up from
        there to the free cash flow it states. Adjustments are counted from ``calculated_fcf``.
        ``continuing_cash_flow`` is the filed operating cash flow without discontinued operations, from
        which some companies start instead.

        Returns:
            (adjustments, reported FCF, release URL, explanation of the adjustments, reason when not found)
        """
        not_found = (None, None, None, None, "FCF_RECONCILIATION_NOT_FOUND")
        period_end = parse_period_date(period_end_date)
        if period_end is None or not operating_cash_flow or calculated_fcf is None:
            return not_found
        operating, calculated = Decimal(str(operating_cash_flow)), Decimal(str(calculated_fcf))
        starts = [operating]
        if continuing_cash_flow:
            starts.append(Decimal(str(continuing_cash_flow)))
        outcome = not_found

        # The period's own release first; later ones repeat it as a comparison.
        dated = [(filed, f) for f in filings_8k if (filed := parse_period_date(getattr(f, "filing_date", None)))]
        for filed, filing in sorted(dated, key=lambda pair: pair[0]):
            if not 10 <= (filed - period_end).days <= 120:
                continue
            try:
                exhibit_url, tables = self._load_exhibit(filing, exhibits)
                for table, table_text in tables:
                    text = table_text.lower()
                    if "free cash flow" not in text or not any(term in text for term in _OCF_LABELS):
                        continue
                    grid = table_to_grid(table)
                    for start in starts:
                        states_fcf, found = _read_reconciliation(grid, start, calculated, start - operating)
                        if found is not None:
                            break
                    if found is None:
                        if states_fcf:
                            outcome = (None, None, exhibit_url, None, "FCF_RECONCILIATION_FAILED")
                        continue
                    reported, explanation = found
                    adjustments = reported - calculated
                    log.info("Extracted 8-K FCF for %s: reported=%s, adjustments=%s", period_end_date, reported, adjustments)
                    return float(adjustments), float(reported), exhibit_url, explanation, None
            except Exception as e:
                log.warning("Error parsing 8-K Non-GAAP FCF for %s: %s", period_end_date, e)
        return outcome
