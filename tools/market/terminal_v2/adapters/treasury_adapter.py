"""US Treasury Keyless Adapter for Yield Curve, Auctions, and Debt to the Penny.

Parses official Treasury.gov par yield curve CSV archives (with legacy XML
fallback) and Fiscal Data API for completed auctions and daily close national
debt accounting.
Strict Rule: Missing tenors are None, not 0.0. Debt to Penny is daily, not real-time.
"""
import csv
from datetime import datetime, timedelta, timezone
import io
import logging
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
import requests

from tools.market.terminal_v2.application.cache import BROWSER_HEADERS, ThreadSafeTTLCache
from tools.market.terminal_v2.domain.calculations import calculate_rate_spread_bps
from tools.market.terminal_v2.domain.errors import DataUnavailableError, ProviderError
from tools.market.terminal_v2.domain.models import (
    TreasuryAuctionResult,
    TreasuryYieldCurveSnapshot,
    TreasuryYieldPoint,
    UsNationalDebtSnapshot,
)
from tools.market.terminal_v2.ports.driven_ports import AuctionHistoryPort, TreasuryDataPort

logger = logging.getLogger(__name__)

TREASURY_TTL_SECONDS = 10800.0         # 3 hours
TREASURY_MAX_STALE_SECONDS = 4 * 86400.0  # 4 days ceiling

YIELD_CURVE_CSV_ARCHIVE_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rate-archives/par-yield-curve-rates-{year}.csv"
)
YIELD_CURVE_CSV_CURRENT_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "current-month/par-yield-curve/csv/current-month.csv"
)
# Legacy XML endpoint (deprecated by home.treasury.gov; retained as fallback & test compatibility)
YIELD_CURVE_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml?"
    "data=daily_treasury_yield_curve&field_tdr_date_value_month={yyyymm}"
)
AUCTIONS_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query?"
    "sort=-auction_date&filter=bid_to_cover_ratio:gt:0&page[size]={size}"
)
DEBT_TO_PENNY_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/debt_to_penny?"
    "sort=-record_date&page[size]={size}"
)

# XML Namespaces
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "d": "http://schemas.microsoft.com/ado/2007/08/dataservices",
    "m": "http://schemas.microsoft.com/ado/2007/08/dataservices/metadata",
}

TENOR_MAP = [
    ("1 Mo", "BC_1MONTH"),
    ("2 Mo", "BC_2MONTH"),
    ("3 Mo", "BC_3MONTH"),
    ("4 Mo", "BC_4MONTH"),
    ("6 Mo", "BC_6MONTH"),
    ("1 Yr", "BC_1YEAR"),
    ("2 Yr", "BC_2YEAR"),
    ("3 Yr", "BC_3YEAR"),
    ("5 Yr", "BC_5YEAR"),
    ("7 Yr", "BC_7YEAR"),
    ("10 Yr", "BC_10YEAR"),
    ("20 Yr", "BC_20YEAR"),
    ("30 Yr", "BC_30YEAR"),
]


def _auction_history_filter(security_type: str, security_term: str) -> str:
    """Fiscal Data filter for one auction series.

    Notes/Bonds: match the *original* term so monthly reopenings (e.g. a 10-Year
    reopened as "9-Year 10-Month") count, and exclude TIPS, whose 10-Year auctions
    share security_type "Note" but are a different market. Bills: match the
    auctioned term, which already covers reopened 26-/52-week bills sold as 13-week.
    """
    base = f"bid_to_cover_ratio:gt:0,security_type:eq:{security_type}"
    if security_type.strip().lower() == "bill":
        return f"{base},security_term:eq:{security_term}"
    return f"{base},original_security_term:eq:{security_term},inflation_index_security:eq:No"


class TreasuryAdapter(TreasuryDataPort, AuctionHistoryPort):
    """Adapter reading public US Treasury feeds."""

    def __init__(
        self,
        cache: Optional[ThreadSafeTTLCache] = None,
        fixture_dir: Optional[Path] = None,
    ):
        self._cache = cache or ThreadSafeTTLCache(default_ttl_seconds=TREASURY_TTL_SECONDS)
        self._fixture_dir = fixture_dir

    @staticmethod
    def _parse_mmddyyyy_to_iso(raw_date: str) -> str:
        cleaned = (raw_date or "").strip()
        if not cleaned:
            return ""
        for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y"):
            try:
                return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        return cleaned[:10] if len(cleaned) >= 10 else cleaned

    def _build_yield_curve_snapshot(
        self, obs_date: str, yields_by_tenor: Dict[str, float]
    ) -> TreasuryYieldCurveSnapshot:
        yield_points: List[TreasuryYieldPoint] = [
            TreasuryYieldPoint(maturity=label, yield_percent=yields_by_tenor.get(label))
            for label, _tag in TENOR_MAP
        ]

        spread_10y_2y = None
        if "10 Yr" in yields_by_tenor and "2 Yr" in yields_by_tenor:
            spread_10y_2y = calculate_rate_spread_bps(yields_by_tenor["10 Yr"], yields_by_tenor["2 Yr"])

        spread_10y_3m = None
        if "10 Yr" in yields_by_tenor and "3 Mo" in yields_by_tenor:
            spread_10y_3m = calculate_rate_spread_bps(yields_by_tenor["10 Yr"], yields_by_tenor["3 Mo"])

        return TreasuryYieldCurveSnapshot(
            observation_date=obs_date,
            yields=tuple(yield_points),
            spread_10y_2y_bps=spread_10y_2y,
            spread_10y_3m_bps=spread_10y_3m,
            fetched_at=time.time(),
            source="US Treasury",
        )

    def _parse_yield_curve_csv(
        self, csv_text: str, month_yyyymm: Optional[str] = None
    ) -> TreasuryYieldCurveSnapshot:
        reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
        best_obs_date = ""
        best_row: Optional[Dict[str, str]] = None

        for raw_row in reader:
            if not raw_row:
                continue
            normalized = {
                (k or "").strip(): (v or "").strip()
                for k, v in raw_row.items()
                if k is not None
            }
            obs_date = self._parse_mmddyyyy_to_iso(normalized.get("Date", ""))
            if not obs_date or len(obs_date) != 10:
                continue
            if month_yyyymm and obs_date.replace("-", "")[:6] != month_yyyymm:
                continue
            if obs_date > best_obs_date:
                best_obs_date = obs_date
                best_row = normalized

        if not best_row or not best_obs_date:
            raise DataUnavailableError(
                "No matching rows found in US Treasury yield curve CSV",
                capability="yield-curve",
                source="US Treasury",
            )

        yields_by_tenor: Dict[str, float] = {}
        for label, _tag in TENOR_MAP:
            raw_val = best_row.get(label, "")
            if raw_val:
                try:
                    yields_by_tenor[label] = float(raw_val)
                except ValueError:
                    pass

        return self._build_yield_curve_snapshot(best_obs_date, yields_by_tenor)

    def _parse_yield_curve_xml(self, xml_text: str) -> TreasuryYieldCurveSnapshot:
        try:
            root = ET.fromstring(xml_text)
        except Exception as exc:
            raise ProviderError(f"Malformed XML from Treasury yield curve: {exc}", source="US Treasury") from exc

        entries = root.findall("atom:entry", NS)
        if not entries:
            raise DataUnavailableError("No entries found in US Treasury yield curve XML", capability="yield-curve", source="US Treasury")

        latest_entry = entries[-1]
        props = latest_entry.find(".//m:properties", NS)
        if props is None:
            raise ProviderError("Missing m:properties in Treasury yield curve entry", source="US Treasury")

        date_elem = props.find("d:NEW_DATE", NS)
        raw_date = date_elem.text if date_elem is not None and date_elem.text else ""
        obs_date = raw_date[:10] if len(raw_date) >= 10 else raw_date

        yields_by_tenor: Dict[str, float] = {}
        for label, tag in TENOR_MAP:
            elem = props.find(f"d:{tag}", NS)
            if elem is not None and elem.text and elem.text.strip():
                try:
                    yields_by_tenor[label] = float(elem.text.strip())
                except ValueError:
                    pass

        return self._build_yield_curve_snapshot(obs_date, yields_by_tenor)

    def _fetch_yield_curve(self, month_yyyymm: Optional[str] = None) -> TreasuryYieldCurveSnapshot:
        now = datetime.now(timezone.utc)
        candidate_urls: List[str] = []

        if month_yyyymm:
            year_str = month_yyyymm[:4]
            if year_str.isdigit() and len(year_str) == 4:
                candidate_urls.append(YIELD_CURVE_CSV_ARCHIVE_URL.format(year=year_str))
            candidate_urls.append(YIELD_CURVE_URL.format(yyyymm=month_yyyymm))
        else:
            candidate_urls.append(YIELD_CURVE_CSV_ARCHIVE_URL.format(year=now.year))
            candidate_urls.append(YIELD_CURVE_CSV_CURRENT_URL)
            if now.month == 1:
                candidate_urls.append(YIELD_CURVE_CSV_ARCHIVE_URL.format(year=now.year - 1))
            curr_month = now.strftime("%Y%m")
            prev_month = (now.replace(day=1) - timedelta(days=1)).strftime("%Y%m")
            candidate_urls.append(YIELD_CURVE_URL.format(yyyymm=curr_month))
            candidate_urls.append(YIELD_CURVE_URL.format(yyyymm=prev_month))

        for url in candidate_urls:
            try:
                resp = requests.get(url, headers=BROWSER_HEADERS, timeout=15)
                if resp.status_code != 200 or not resp.text:
                    continue
                body = resp.text.lstrip("\ufeff").strip()
                if "<entry>" in body:
                    return self._parse_yield_curve_xml(body)
                if body.startswith("Date,") and ('"10 Yr"' in body or "10 Yr" in body):
                    try:
                        return self._parse_yield_curve_csv(body, month_yyyymm=month_yyyymm)
                    except DataUnavailableError:
                        continue
            except Exception as exc:
                logger.debug("Failed to fetch Treasury yield curve from %s: %s", url, exc)
                continue

        raise DataUnavailableError("US Treasury yield curve unavailable", capability="yield-curve", source="US Treasury")

    def get_yield_curve(self, month_yyyymm: Optional[str] = None) -> TreasuryYieldCurveSnapshot:
        cache_key = f"treasury:yield_curve:{month_yyyymm or 'latest'}"
        return self._cache.get_or_set(
            key=cache_key,
            loader=lambda: self._fetch_yield_curve(month_yyyymm),
            ttl_seconds=TREASURY_TTL_SECONDS,
            max_stale_seconds=TREASURY_MAX_STALE_SECONDS,
        )

    def _fetch_auctions(self, limit: int) -> Tuple[TreasuryAuctionResult, ...]:
        url = AUCTIONS_URL.format(size=limit)
        try:
            resp = requests.get(url, headers=BROWSER_HEADERS, timeout=12)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise ProviderError(f"Failed to fetch Treasury auctions: {exc}", source="US Treasury Fiscal Data") from exc

        rows = data.get("data", [])
        return self._parse_auction_rows(rows)

    def _parse_auction_rows(self, rows: List[dict]) -> Tuple[TreasuryAuctionResult, ...]:
        results: List[TreasuryAuctionResult] = []
        now_epoch = time.time()

        def _flt(v: Optional[object]) -> Optional[float]:
            if v is None:
                return None
            try:
                return float(v)
            except (ValueError, TypeError):
                return None

        for row in rows:
            results.append(
                TreasuryAuctionResult(
                    auction_date=row.get("auction_date", ""),
                    issue_date=row.get("issue_date", ""),
                    security_type=row.get("security_type", ""),
                    security_term=row.get("security_term", ""),
                    high_yield=_flt(row.get("high_yield")),
                    high_investment_rate=_flt(row.get("high_investment_rate")),
                    high_discount_rate=_flt(row.get("high_discnt_rate")),
                    bid_to_cover_ratio=_flt(row.get("bid_to_cover_ratio")),
                    offering_amount_usd=_flt(row.get("offering_amt")),
                    total_accepted_usd=_flt(row.get("total_accepted")),
                    fetched_at=now_epoch,
                    source="US Treasury Fiscal Data",
                )
            )

        return tuple(results)

    def get_auctions(self, limit: int = 10) -> Tuple[TreasuryAuctionResult, ...]:
        capped = min(max(limit, 1), 50)
        cache_key = f"treasury:auctions:{capped}"
        return self._cache.get_or_set(
            key=cache_key,
            loader=lambda: self._fetch_auctions(capped),
            ttl_seconds=TREASURY_TTL_SECONDS,
            max_stale_seconds=TREASURY_MAX_STALE_SECONDS,
        )

    def _fetch_auction_history(self, security_type: str, security_term: str, limit: int) -> Tuple[TreasuryAuctionResult, ...]:
        if self._fixture_dir:
            fname = f"treasury_auctions_{security_type.lower()}_{security_term.lower().replace('-', '_').replace(' ', '_')}_fixture.json"
            fpath = self._fixture_dir / fname
            if fpath.exists():
                import json
                data = json.loads(fpath.read_text(encoding="utf-8"))
                return self._parse_auction_rows(data.get("data", []))

        url = (
            "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query?"
            f"filter={_auction_history_filter(security_type, security_term)}&sort=-auction_date&page[size]={limit}"
        )
        try:
            resp = requests.get(url, headers=BROWSER_HEADERS, timeout=12)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise ProviderError(f"Failed to fetch Treasury auction history for {security_type} {security_term}: {exc}", source="US Treasury Fiscal Data") from exc

        return self._parse_auction_rows(data.get("data", []))

    def fetch_completed_auction_history(
        self,
        security_type: str,
        security_term: str,
        limit: int = 15,
    ) -> Tuple[TreasuryAuctionResult, ...]:
        capped = min(max(limit, 1), 50)
        cache_key = f"treasury:auction_history:{security_type}:{security_term}:{capped}"
        return self._cache.get_or_set(
            key=cache_key,
            loader=lambda: self._fetch_auction_history(security_type, security_term, capped),
            ttl_seconds=TREASURY_TTL_SECONDS,
            max_stale_seconds=TREASURY_MAX_STALE_SECONDS,
        )

    def _fetch_debt(self, limit: int) -> Tuple[UsNationalDebtSnapshot, ...]:
        url = DEBT_TO_PENNY_URL.format(size=limit)
        try:
            resp = requests.get(url, headers=BROWSER_HEADERS, timeout=12)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise ProviderError(f"Failed to fetch Debt to the Penny: {exc}", source="US Treasury Fiscal Data") from exc

        rows = data.get("data", [])
        results: List[UsNationalDebtSnapshot] = []
        now_epoch = time.time()

        def _flt(v: Optional[object]) -> Optional[float]:
            if v is None:
                return None
            try:
                return float(v)
            except (ValueError, TypeError):
                return None

        for row in rows:
            tot = _flt(row.get("tot_pub_debt_out_amt"))
            if tot is None:
                continue

            results.append(
                UsNationalDebtSnapshot(
                    record_date=row.get("record_date", ""),
                    total_public_debt_usd=tot,
                    debt_held_by_public_usd=_flt(row.get("debt_held_public_amt")),
                    intragovernmental_holdings_usd=_flt(row.get("intragov_hold_amt")),
                    is_daily_close=True,
                    fetched_at=now_epoch,
                    source="US Treasury Fiscal Data",
                )
            )

        return tuple(results)

    def get_national_debt(self, limit: int = 5) -> Tuple[UsNationalDebtSnapshot, ...]:
        capped = min(max(limit, 1), 30)
        cache_key = f"treasury:debt:{capped}"
        return self._cache.get_or_set(
            key=cache_key,
            loader=lambda: self._fetch_debt(capped),
            ttl_seconds=TREASURY_TTL_SECONDS,
            max_stale_seconds=TREASURY_MAX_STALE_SECONDS,
        )
