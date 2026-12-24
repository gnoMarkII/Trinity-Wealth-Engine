"""Keyless adapter for Thailand Real GDP YoY from NESDC quarterly national accounts.

Source: Office of the National Economic and Social Development Council (สศช.).
The workbook URL changes every release, so it is discovered on each run:
QGDP RSS feed -> "All Tables QGDP (Download Excel Files)" page -> Excel download link.
Sheet "Table 2" holds GDP chain volume measures (original, not seasonally adjusted);
YoY versus the same quarter of the prior year, prev and the 4-quarter MA are computed
here with Decimal. Every hop is pinned to the nesdc.go.th host.
"""
from __future__ import annotations

import html
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from core.data_health import watched
from core.logger import get_logger
from tools.macro.adapters._official_series import (
    OfficialSeriesSnapshot,
    build_snapshot,
    pct_change,
    quarter_end_iso,
)
from tools.macro.adapters._xlsx_reader import read_sheet

logger = get_logger(__name__)

NESDC_HOST = "www.nesdc.go.th"
NESDC_QGDP_FEED_URL = "https://www.nesdc.go.th/info/quarterly-gross-domestic-product-qgdp/feed/"
NESDC_ALL_TABLES_PAGE_URL = "https://www.nesdc.go.th/download/all-tables-qgdp-download-excel-files/"
NESDC_ALL_TABLES_TITLE = "all tables qgdp"
NESDC_SHEET = "Table 2"
NESDC_GDP_COLUMN_LABEL = "gross domestic product (cvm)"

_YEAR_RE = re.compile(r"^(\d{4})(?:[a-z]\d*)?$", re.IGNORECASE)
_QUARTER_RE = re.compile(r"^Q([1-4])[a-z0-9]*$", re.IGNORECASE)
_ITEM_RE = re.compile(r"<item>(.*?)</item>", re.S)
_DDL_LINK_RE = re.compile(r'href="([^"]*[?&](?:amp;)?ddl=\d+[^"]*)"')
_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9,th;q=0.8",
}


def _to_decimal(raw: Optional[str]) -> Optional[Decimal]:
    try:
        return Decimal(str(raw).strip()) if raw not in (None, "") else None
    except InvalidOperation:
        return None


def parse_nesdc_qgdp_xlsx(content: bytes) -> OfficialSeriesSnapshot:
    rows = read_sheet(content, NESDC_SHEET, source="NESDC QGDP")

    title = " ".join(rows.get(min(rows), {}).values()).lower() if rows else ""
    if "chain volume" not in title or "original" not in title:
        raise ValueError("NESDC QGDP: 'Table 2' is no longer GDP chain volume measures (original)")

    gdp_col: Optional[str] = None
    header_no: Optional[int] = None
    for n in sorted(rows):
        for col, label in rows[n].items():
            if label.strip().lower().startswith(NESDC_GDP_COLUMN_LABEL):
                gdp_col, header_no = col, n
                break
        if gdp_col:
            break
    if gdp_col is None or header_no is None:
        raise ValueError("NESDC QGDP: 'Gross domestic product (CVM)' column not found")

    levels: Dict[Tuple[int, int], Decimal] = {}
    current_year: Optional[int] = None
    for n in sorted(r for r in rows if r > header_no):
        label = rows[n].get("A", "").strip()
        year_match = _YEAR_RE.match(label)
        if year_match:
            current_year = int(year_match.group(1))
            continue
        quarter_match = _QUARTER_RE.match(label)
        if quarter_match and current_year is not None:
            value = _to_decimal(rows[n].get(gdp_col))
            if value is not None:
                levels[(current_year, int(quarter_match.group(1)))] = value

    yoy_points: List[Tuple[str, str, Decimal]] = []
    for (year, quarter) in sorted(levels):
        base = levels.get((year - 1, quarter))
        if base is None:
            continue
        yoy_points.append(
            (f"{year:04d}-Q{quarter}", quarter_end_iso(year, quarter), pct_change(levels[(year, quarter)], base))
        )

    return build_snapshot(
        series_id="TH_REAL_GDP",
        indicator_name="Thailand Real GDP YoY",
        source_authority="Office of the National Economic and Social Development Council (NESDC / สภาพัฒน์)",
        frequency="Quarterly",
        yoy_points=yoy_points,
        ma_window=4,
        min_points=5,
    )


def _require_nesdc(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != NESDC_HOST:
        raise ValueError(f"NESDC QGDP: refusing non-NESDC URL {url!r}")
    return url


def find_all_tables_page(feed_xml: str) -> Optional[str]:
    """Return the 'All Tables QGDP' page link from the QGDP RSS feed, if listed."""
    for item in _ITEM_RE.findall(feed_xml or ""):
        title = re.search(r"<title>(.*?)</title>", item, re.S)
        link = re.search(r"<link>(.*?)</link>", item, re.S)
        if title and link and NESDC_ALL_TABLES_TITLE in html.unescape(title.group(1)).lower():
            return html.unescape(link.group(1).strip())
    return None


def find_excel_link(page_html: str) -> Optional[str]:
    match = _DDL_LINK_RE.search(page_html or "")
    return html.unescape(match.group(1)) if match else None


class NesdcQgdpHttpAdapter:
    """Discovers and downloads the latest NESDC QGDP workbook (keyless)."""

    def __init__(self, fixture_path: Optional[Path] = None, timeout: int = 60) -> None:
        self._fixture_path = fixture_path
        self._timeout = timeout

    def _download_workbook(self) -> bytes:
        with requests.Session() as session:
            session.headers.update(_BROWSER_HEADERS)
            page_url = NESDC_ALL_TABLES_PAGE_URL
            try:
                feed = session.get(NESDC_QGDP_FEED_URL, timeout=self._timeout)
                feed.raise_for_status()
                page_url = find_all_tables_page(feed.text) or page_url
            except requests.RequestException as exc:
                logger.warning("[NESDC QGDP] | feed unavailable | %s; using default page", exc)
            page = session.get(_require_nesdc(page_url), timeout=self._timeout)
            page.raise_for_status()
            excel_url = find_excel_link(page.text)
            if not excel_url:
                raise ValueError("NESDC QGDP: Excel download link not found on the All Tables page")
            resp = session.get(_require_nesdc(excel_url), timeout=self._timeout, allow_redirects=True)
            resp.raise_for_status()
            _require_nesdc(resp.url)
            return resp.content

    @watched("macro.thai_gdp")
    def fetch_real_gdp_yoy(self) -> OfficialSeriesSnapshot:
        if self._fixture_path and self._fixture_path.exists():
            content = self._fixture_path.read_bytes()
        else:
            content = self._download_workbook()
        return parse_nesdc_qgdp_xlsx(content)
