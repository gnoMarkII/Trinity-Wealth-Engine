import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import requests

from core.data_health import Outcome, check, reason_of, report
from core.logger import get_logger
from core.portfolio.fund_performance_models import (
    DividendPolicy,
    FundFacts,
    FundNavHistory,
    FxHedgingPolicy,
    NavHistoryStatus,
    NavResolutionSource,
)
from core.portfolio.sector_taxonomy import normalize_sector_name
from tools._atomic_io import _atomic_write_to
from tools.portfolio.adapters.thai_fund.master_fund_catalog import find_master_fund
from tools.portfolio.adapters.thai_fund.pvd_symbol_mapper import resolve_pvd_symbol
from tools.portfolio.adapters.thai_fund.set_ticker_normalizer import normalize_set_company_name
from tools.portfolio.ports.thai_fund_port import (
    ThaiFundPricePort,
    FundNavData,
    FundConstituentsData,
    FundHoldingItem,
    FundSectorItem,
)

log = get_logger(__name__)

_CATALOG_URL = "https://www.finnomena.com/fn3/api/fund/public/list"
_NAV_URL_TEMPLATE = "https://www.finnomena.com/fn3/api/fund/v2/public/funds/{fund_id}/nav/q?range=1M"
_NAV_HISTORY_URL_TEMPLATE = "https://www.finnomena.com/fn3/api/fund/v2/public/funds/{fund_id}/nav/q?range=MAX"
_PORTFOLIO_URL_TEMPLATE = "https://www.finnomena.com/fn3/api/fund/v2/public/funds/{fund_id}/portfolio"
_FUND_FACT_URL_TEMPLATES = {
    "profile": "https://www.finnomena.com/fn3/api/fund/v2/public/funds/{fund_id}",
    "dividend": "https://www.finnomena.com/fn3/api/fund/v2/public/funds/{fund_id}/dividend",
    "performance": "https://www.finnomena.com/fn3/api/fund/v2/public/funds/{fund_id}/performance",
}
_FACTS_RETRY_COOLDOWN_SECONDS = 120.0
_DIVIDEND_POLICY_MAP: Dict[str, DividendPolicy] = {"จ่าย": "PAYING", "ไม่จ่าย": "NON_PAYING"}
_FX_HEDGING_MAP: Dict[str, FxHedgingPolicy] = {
    "ป้องกันความเสี่ยงอัตราแลกเปลี่ยนทั้งหมดหรือเกือบทั้งหมด": "HEDGED",
    "ไม่ป้องกันความเสี่ยงอัตราแลกเปลี่ยน": "UNHEDGED",
    "ป้องกันความเสี่ยงอัตราแลกเปลี่ยนบางส่วน": "VARIABLE",
    "ป้องกันความเสี่ยงอัตราแลกเปลี่ยนตามดุลยพินิจของผู้จัดการกองทุนรวม": "VARIABLE",
}
_DEFAULT_TIMEOUT = 8.0
_CATALOG_TTL_SECONDS = 86400.0  # 24 hours
_MISS_FORCE_REFRESH_COOLDOWN_SECONDS = 3600.0  # 1 hour cooldown between miss-triggered force refreshes
_CONSTITUENTS_TTL_SECONDS = 7 * 86400.0  # 7 days
_CONSTITUENTS_CACHE_VERSION = 5
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
def _extract_elements(val: Any) -> tuple[Optional[str], list[dict]]:
    """Extract (data_date, elements_list) from either a dict with 'elements' or a raw list."""
    if isinstance(val, dict):
        date_str = str(val.get("data_date") or "")[:10] if val.get("data_date") else None
        elems = val.get("elements")
        if isinstance(elems, list):
            return date_str, [e for e in elems if isinstance(e, dict)]
        return date_str, []
    elif isinstance(val, list):
        return None, [e for e in val if isinstance(e, dict)]
    return None, []


def _read_top_holdings(
    top_holdings: List[FundHoldingItem], sector_breakdown: List[FundSectorItem], master_fund_name: Optional[str],
    master_fund_ticker: Optional[str], master_price_symbol: Optional[str], raw_holdings: List[dict],
    raw_sector: List[dict],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """A master fund that fills most of the fund is replaced by the shares it holds."""
    # Parse top holdings with 2-Tier Resolution
    for item in raw_holdings:
        h_name = str(item.get("name") or "").strip()
        try:
            h_pct = Decimal(str(item.get("percent") or 0))
        except Exception:
            h_pct = Decimal("0")
        h_short = str(item.get("short_code") or "").strip()
        h_type = str(item.get("asset_type") or "EQUITY").upper()

        # Check if this holding is a master fund
        m_sub = find_master_fund(h_name) or (find_master_fund(h_short) if h_short else None)
        if m_sub and h_pct > Decimal("40.0"):
            master_fund_name = m_sub.master_name
            master_fund_ticker = m_sub.master_ticker
            master_price_symbol = m_sub.price_symbol
            feeder_ratio = h_pct / Decimal("100.0")
            for m_ticker, m_cname, m_weight in m_sub.top_holdings:
                effective_pct = (m_weight * feeder_ratio).quantize(Decimal("0.001"))
                top_holdings.append(
                    FundHoldingItem(
                        name=m_cname,
                        percent=effective_pct,
                        ticker=m_ticker,
                        asset_type="EQUITY",
                    )
                )
            if not raw_sector and m_sub.sector_breakdown:
                for s_en, s_weight in m_sub.sector_breakdown:
                    eff_sec_pct = (s_weight * feeder_ratio).quantize(Decimal("0.001"))
                    sec_en, sec_th = normalize_sector_name(s_en)
                    sector_breakdown.append(
                        FundSectorItem(
                            sector_name_th=sec_th,
                            sector_name_en=sec_en,
                            percent=eff_sec_pct,
                        )
                    )
        else:
            resolved_ticker = h_short if h_short and not re.search(r"[\u0E00-\u0E7F]", h_short) else None
            if not resolved_ticker:
                resolved_ticker = normalize_set_company_name(h_name)
            top_holdings.append(
                FundHoldingItem(
                    name=h_name,
                    percent=h_pct,
                    ticker=resolved_ticker,
                    asset_type=h_type,
                )
            )
    return master_fund_name, master_fund_ticker, master_price_symbol


def _read_sectors(sector_breakdown: List[FundSectorItem], raw_sector: List[dict]) -> None:
    if not sector_breakdown and raw_sector:
        raw_sector_names = {
            str(sec.get("name") or sec.get("sector_name") or "").strip()
            for sec in raw_sector
        }
        # Finnomena's Morningstar Thai feed labels Consumer Defensive/Staples as
        # "สาธารณูปโภคพื้นฐาน" when "อรรถประโยชน์" (Utilities) is also present.
        has_morningstar_staples_collision = (
            "สาธารณูปโภคพื้นฐาน" in raw_sector_names and "อรรถประโยชน์" in raw_sector_names
        )
        sector_totals: Dict[str, tuple[str, Decimal]] = {}
        for sec in raw_sector:
            sec_raw_name = str(sec.get("name") or sec.get("sector_name") or "").strip()
            try:
                sec_pct = Decimal(str(sec.get("percent") or 0))
            except Exception:
                sec_pct = Decimal("0")
            if has_morningstar_staples_collision and sec_raw_name == "สาธารณูปโภคพื้นฐาน":
                sec_en, sec_th = normalize_sector_name("Consumer Staples")
            else:
                sec_en, sec_th = normalize_sector_name(sec_raw_name)
            if sec_en in sector_totals:
                prev_th, prev_pct = sector_totals[sec_en]
                sector_totals[sec_en] = (prev_th, prev_pct + sec_pct)
            else:
                sector_totals[sec_en] = (sec_th, sec_pct)
        for sec_en, (sec_th, sec_pct) in sector_totals.items():
            sector_breakdown.append(
                FundSectorItem(
                    sector_name_th=sec_th,
                    sector_name_en=sec_en,
                    percent=sec_pct,
                )
            )


def _read_allocation(data_payload: dict, asset_allocation: Dict[str, Decimal], alloc_elems: List[dict]) -> None:
    if alloc_elems:
        for item in alloc_elems:
            k = str(item.get("name") or item.get("asset") or "").strip()
            try:
                asset_allocation[k] = Decimal(str(item.get("percent") or 0))
            except Exception:
                pass
    elif isinstance(data_payload.get("asset_allocation"), dict):
        for k, v in data_payload["asset_allocation"].items():
            if k not in ("data_date", "elements"):
                try:
                    asset_allocation[str(k)] = Decimal(str(v))
                except Exception:
                    pass
    elif isinstance(data_payload.get("asset_allocation"), list):
        for item in data_payload["asset_allocation"]:
            if isinstance(item, dict):
                k = str(item.get("name") or item.get("asset") or "").strip()
                try:
                    asset_allocation[k] = Decimal(str(item.get("percent") or 0))
                except Exception:
                    pass


def _use_master_fund(
    master_entry: Any, top_holdings: List[FundHoldingItem], sector_breakdown: List[FundSectorItem],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    master_fund_name = master_entry.master_name
    master_fund_ticker = master_entry.master_ticker
    master_price_symbol = master_entry.price_symbol
    for m_ticker, m_cname, m_weight in master_entry.top_holdings:
        top_holdings.append(
            FundHoldingItem(
                name=m_cname,
                percent=m_weight,
                ticker=m_ticker,
                asset_type="EQUITY",
            )
        )
    if not sector_breakdown:
        for s_en, s_weight in master_entry.sector_breakdown:
            sec_en, sec_th = normalize_sector_name(s_en)
            sector_breakdown.append(
                FundSectorItem(
                    sector_name_th=sec_th,
                    sector_name_en=sec_en,
                    percent=s_weight,
                )
            )
    return master_fund_name, master_fund_ticker, master_price_symbol


class FinnomenaFundAdapter(ThaiFundPricePort):
    """Adapter fetching Thai mutual fund catalog and NAV data from Finnomena Public API.
    
    Adheres to ThaiFundPricePort interface. Implements local cache for fund directory
    and look-through constituents to minimize external HTTP calls.
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        catalog_ttl: float = _CATALOG_TTL_SECONDS,
        constituents_ttl: float = _CONSTITUENTS_TTL_SECONDS,
        timeout: float = _DEFAULT_TIMEOUT,
    ):
        self._timeout = timeout
        self._catalog_ttl = catalog_ttl
        self._constituents_ttl = constituents_ttl
        cache_dir_env = os.environ.get("FINNOMENA_CACHE_DIR")
        self._cache_dir = Path(cache_dir) if cache_dir else (Path(cache_dir_env) if cache_dir_env else Path("data/cache"))
        self._cache_file = self._cache_dir / "finnomena_funds_catalog.json"
        self._names_cache_file = self._cache_dir / "finnomena_funds_names.json"
        self._constituents_cache_file = self._cache_dir / "finnomena_constituents_cache.json"
        self._nav_history_cache_file = self._cache_dir / "finnomena_nav_history_cache.json"
        self._nav_history_dir = self._cache_dir / "nav_history"
        self._fund_facts_dir = self._cache_dir / "fund_facts"

        self._lock = threading.RLock()
        self._owner_thread_id = threading.get_ident()
        self._thread_local = threading.local()
        self._catalog: Dict[str, str] = {}  # normalized_code -> fund_id
        self._fund_names: Dict[str, str] = {}  # normalized_code -> full fund name (Thai/English)
        self._catalog_loaded_at: float = 0.0
        self._last_miss_refresh_at: float = 0.0
        self._nav_history_cache: Dict[str, Dict[str, float]] = {}  # fund_id -> {date_iso: nav_value}
        self._nav_history_cached_at: Dict[str, float] = {}  # fund_id -> epoch seconds
        self._nav_history_disk_loaded: bool = False
        self._fund_facts_cache: Dict[str, Dict[str, dict]] = {}  # fund_id -> part -> {cached_at, data}
        self._fund_facts_failed_at: Dict[Tuple[str, str], float] = {}
        self._constituents_cache: Dict[str, dict] = {}  # symbol -> cached dict
        self._constituents_loaded: bool = False
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _USER_AGENT})

    def _get_http_session(self) -> requests.Session:
        """Return main session on creating thread (preserving test mocks) or thread-local session on workers."""
        if threading.get_ident() == self._owner_thread_id:
            return self._session
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": _USER_AGENT})
            self._thread_local.session = sess
        return sess

    @staticmethod
    def _cache_file_name(fund_id: str) -> str:
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", str(fund_id).strip()) or "unknown"
        return f"{safe_id}.json"

    def _per_fund_nav_cache_path(self, fund_id: str) -> Path:
        return self._nav_history_dir / self._cache_file_name(fund_id)

    def _normalize_code(self, symbol: str) -> str:
        """Normalize symbol for consistent lookup."""
        return " ".join(symbol.strip().upper().split())

    def _load_catalog_from_cache(self) -> bool:
        """Attempt to read fund catalog from local disk cache."""
        with self._lock:
            try:
                if not self._cache_file.exists():
                    return False
                mtime = self._cache_file.stat().st_mtime
                if time.time() - mtime > self._catalog_ttl:
                    return False  # expired
                with open(self._cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict) and data:
                        self._catalog = data
                        self._catalog_loaded_at = mtime
                        if self._names_cache_file.exists():
                            try:
                                with open(self._names_cache_file, "r", encoding="utf-8") as nf:
                                    names_data = json.load(nf)
                                    if isinstance(names_data, dict):
                                        self._fund_names = {
                                            str(k): str(v).strip()
                                            for k, v in names_data.items()
                                            if isinstance(v, str) and v.strip()
                                        }
                            except Exception as ne:
                                log.warning("Failed to load fund names from cache: %s", ne)
                        log.info("Loaded %d Thai funds from disk cache: %s", len(self._catalog), self._cache_file)
                        return True
            except Exception as e:
                log.warning("Failed to load fund catalog from cache: %s", e)
            return False

    def _save_catalog_to_cache(self) -> None:
        """Save fund catalog to disk cache."""
        try:
            from tools.archivist.maintenance_guard import assert_write_allowed
            assert_write_allowed(self._cache_dir)
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_to(self._cache_file, json.dumps(self._catalog, ensure_ascii=False, indent=2))
            if self._fund_names:
                _atomic_write_to(self._names_cache_file, json.dumps(self._fund_names, ensure_ascii=False, indent=2))
            log.info("Saved %d Thai funds to disk cache: %s", len(self._catalog), self._cache_file)
        except Exception as e:
            log.warning("Failed to save fund catalog to cache: %s", e)

    def refresh_catalog(self, force: bool = False) -> int:
        """Fetch all funds from Finnomena public list endpoint and refresh catalog."""
        with self._lock:
            now = time.time()
            if not force and self._catalog and (now - self._catalog_loaded_at < self._catalog_ttl):
                return len(self._catalog)

            if not force and self._load_catalog_from_cache():
                return len(self._catalog)

            try:
                log.info("Fetching Thai mutual fund directory from Finnomena: %s", _CATALOG_URL)
                resp = self._session.get(_CATALOG_URL, timeout=self._timeout)
                resp.raise_for_status()
                raw_list = resp.json()

                funds_list = raw_list if isinstance(raw_list, list) else raw_list.get("data", [])
                new_catalog: Dict[str, str] = {}
                new_names: Dict[str, str] = {}
                for item in funds_list:
                    short_code = item.get("short_code")
                    fund_id = item.get("id")
                    display_name = str(item.get("name_th") or item.get("name_en") or "").strip()
                    if short_code and fund_id:
                        norm = self._normalize_code(short_code)
                        new_catalog[norm] = str(fund_id).strip()
                        if display_name:
                            new_names[norm] = display_name
                        # Also index hyphen-separated or space-separated variations if they differ
                        hyphenated = norm.replace(" ", "-")
                        if hyphenated not in new_catalog:
                            new_catalog[hyphenated] = str(fund_id).strip()
                        if display_name and hyphenated not in new_names:
                            new_names[hyphenated] = display_name

                if new_catalog:
                    self._catalog = new_catalog
                    if new_names:
                        self._fund_names = new_names
                    self._catalog_loaded_at = now
                    self._save_catalog_to_cache()
                    report("funds.catalog", Outcome.OK)
                    log.info("Successfully loaded %d Thai mutual funds into catalog.", len(self._catalog))
                    return len(self._catalog)
                else:
                    log.warning("Finnomena returned empty fund list.")
                    report("funds.catalog", Outcome.SAVED if self._catalog else Outcome.FAILED, reason="no entries")
            except Exception as e:
                report("funds.catalog", Outcome.SAVED if self._catalog else Outcome.FAILED, reason=reason_of(e))
                log.warning("Failed to fetch Thai mutual funds from Finnomena: %s", e)

            return len(self._catalog)

    def _ensure_catalog(self) -> None:
        if not self._catalog:
            self.refresh_catalog(force=False)

    def has_fund(self, symbol: str) -> bool:
        """Return True if symbol is found in the fund catalog."""
        self._ensure_catalog()
        norm = self._normalize_code(symbol)
        if norm in self._catalog:
            return True
        hyphenated = norm.replace(" ", "-")
        return hyphenated in self._catalog

    def get_fund_id(self, symbol: str) -> Optional[str]:
        """Look up fund id for a given symbol."""
        self._ensure_catalog()
        norm = self._normalize_code(symbol)
        fid = self._catalog.get(norm)
        if not fid:
            fid = self._catalog.get(norm.replace(" ", "-"))
        if not fid:
            with self._lock:
                fid = self._catalog.get(norm) or self._catalog.get(norm.replace(" ", "-"))
                if not fid:
                    cooldown = min(self._catalog_ttl, _MISS_FORCE_REFRESH_COOLDOWN_SECONDS)
                    now = time.time()
                    if (now - self._last_miss_refresh_at) >= cooldown and (now - self._catalog_loaded_at) >= cooldown:
                        # Try reloading at most once per cooldown window in case of a newly listed fund
                        self._last_miss_refresh_at = now
                        self.refresh_catalog(force=True)
                        fid = self._catalog.get(norm) or self._catalog.get(norm.replace(" ", "-"))
        return fid

    def _lookup_fund_name_cached(self, symbol: str) -> Optional[str]:
        norm = self._normalize_code(symbol)
        return self._fund_names.get(norm) or self._fund_names.get(norm.replace(" ", "-"))

    def get_fund_name(self, symbol: str) -> Optional[str]:
        """Look up full display/Thai name for a Thai mutual fund symbol."""
        self._ensure_catalog()
        name = self._lookup_fund_name_cached(symbol)
        if not name and not self._fund_names:
            # Old catalog cache may predate finnomena_funds_names.json; refresh once to hydrate names
            self.refresh_catalog(force=True)
            name = self._lookup_fund_name_cached(symbol)
        return name

    def search_funds(self, query: str, limit: int = 20) -> List[Dict[str, str]]:
        """Search Thai mutual fund catalog by short code or Thai/English fund name."""
        self._ensure_catalog()
        clean_q = self._normalize_code(query or "")
        if not clean_q or limit <= 0:
            return []

        if not self._fund_names and self._catalog:
            self.refresh_catalog(force=True)

        seen_fids: set[str] = set()
        scored_matches: List[Tuple[int, str, Dict[str, str]]] = []
        for sym, fid in self._catalog.items():
            if fid in seen_fids:
                continue
            name = self._fund_names.get(sym, "")
            upper_name = name.upper()
            rank: Optional[int] = None
            if sym == clean_q or sym.replace("-", " ") == clean_q:
                rank = 0
            elif sym.startswith(clean_q):
                rank = 1
            elif clean_q in sym:
                rank = 2
            elif clean_q in upper_name:
                rank = 3
            if rank is not None:
                seen_fids.add(fid)
                scored_matches.append((rank, sym, {"symbol": sym, "name": name or sym, "fund_id": fid}))

        scored_matches.sort(key=lambda item: (item[0], len(item[1]), item[1]))
        return [item[2] for item in scored_matches[:limit]]

    def fetch_nav(self, symbol: str) -> Optional[FundNavData]:
        """Fetch latest daily NAV for a Thai mutual fund."""
        clean_sym = symbol.strip()
        fund_id = self.get_fund_id(clean_sym)
        if not fund_id:
            log.debug("Symbol '%s' not found in Thai mutual fund catalog.", clean_sym)
            return None

        url = _NAV_URL_TEMPLATE.format(fund_id=fund_id)
        try:
            log.debug("Fetching NAV for %s (id=%s) from %s", clean_sym, fund_id, url)
            resp = self._session.get(url, timeout=self._timeout)
            resp.raise_for_status()
            res_data = resp.json()

            navs = []
            if isinstance(res_data, list):
                navs = res_data
            elif isinstance(res_data, dict):
                inner_data = res_data.get("data")
                if isinstance(inner_data, dict):
                    navs = inner_data.get("navs", [])
                elif isinstance(inner_data, list):
                    navs = inner_data

            if not navs:
                log.warning("No NAV records returned for %s (id=%s)", clean_sym, fund_id)
                return None

            latest = navs[-1]
            raw_val = latest.get("value")
            if raw_val is None:
                return None

            nav_val = float(raw_val)
            raw_date = latest.get("date", "")
            nav_date = str(raw_date)[:10] if raw_date else ""
            raw_pct = latest.get("percent_change")
            pct_val = float(raw_pct) if raw_pct is not None else None

            return FundNavData(
                symbol=clean_sym,
                nav=round(nav_val, 4),
                nav_date=nav_date,
                percent_change=pct_val,
                currency="THB",
                name_th=self._lookup_fund_name_cached(clean_sym),
            )
        except Exception as e:
            log.warning("Failed to fetch NAV for %s (id=%s): %s", clean_sym, fund_id, e)
            return None

    def _load_nav_history_for_fund(self, fund_id: str) -> None:
        """Load per-fund cache file first, falling back to legacy combined cache file."""
        with self._lock:
            if fund_id in self._nav_history_cache:
                return
        per_fund_path = self._per_fund_nav_cache_path(fund_id)
        if per_fund_path.exists():
            try:
                with open(per_fund_path, "r", encoding="utf-8") as f:
                    entry = json.load(f)
                if isinstance(entry, dict) and isinstance(entry.get("navs"), dict):
                    navs = {str(k): float(v) for k, v in entry["navs"].items()}
                    cached_at = float(entry.get("cached_at", 0.0))
                    with self._lock:
                        if fund_id not in self._nav_history_cache:
                            self._nav_history_cache[fund_id] = navs
                            self._nav_history_cached_at[fund_id] = cached_at
                    return
            except Exception as e:
                log.warning("Failed to load per-fund NAV cache for %s: %s", fund_id, e)
        self._load_nav_history_disk_cache()

    def _save_nav_history_for_fund(self, fund_id: str, navs: Dict[str, float], cached_at: float) -> None:
        """Atomically persist a single fund's NAV history file under nav_history/<fund_id>.json."""
        try:
            from tools.archivist.maintenance_guard import assert_write_allowed
            assert_write_allowed(self._cache_dir)
            self._nav_history_dir.mkdir(parents=True, exist_ok=True)
            payload = {"cached_at": cached_at, "navs": navs}
            _atomic_write_to(
                self._per_fund_nav_cache_path(fund_id),
                json.dumps(payload, ensure_ascii=False),
            )
        except Exception as e:
            log.warning("Failed to save per-fund NAV cache for %s: %s", fund_id, e)

    def _load_nav_history_disk_cache(self) -> None:
        with self._lock:
            if self._nav_history_disk_loaded:
                return
            if self._nav_history_cache_file.exists():
                try:
                    with open(self._nav_history_cache_file, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                        if isinstance(raw, dict):
                            for fid, entry in raw.items():
                                if (
                                    fid not in self._nav_history_cache
                                    and isinstance(entry, dict)
                                    and isinstance(entry.get("navs"), dict)
                                ):
                                    self._nav_history_cache[fid] = {
                                        str(k): float(v) for k, v in entry["navs"].items()
                                    }
                                    self._nav_history_cached_at[fid] = float(entry.get("cached_at", 0.0))
                except Exception as e:
                    log.warning("Failed to load legacy NAV history cache: %s", e)
            self._nav_history_disk_loaded = True

    def _save_nav_history_disk_cache(self) -> None:
        try:
            from tools.archivist.maintenance_guard import assert_write_allowed
            assert_write_allowed(self._cache_dir)
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                fid: {
                    "cached_at": self._nav_history_cached_at.get(fid, time.time()),
                    "navs": navs,
                }
                for fid, navs in self._nav_history_cache.items()
            }
            _atomic_write_to(self._nav_history_cache_file, json.dumps(payload, ensure_ascii=False))
        except Exception as e:
            log.warning("Failed to save NAV history cache: %s", e)

    def _resolve_fund_id_with_fallbacks(self, symbol: str) -> Optional[str]:
        clean_sym = symbol.strip()
        resolved_sym, _ = resolve_pvd_symbol(clean_sym)
        fund_id = self.get_fund_id(resolved_sym)
        if not fund_id:
            candidate_base = re.sub(
                r"(?:-(?:UH|X|A|D|E|SSF|RMF|P|I|B|\([A-Z0-9]+\)))+$",
                "",
                resolved_sym,
                flags=re.IGNORECASE,
            )
            candidate_base = re.sub(r"\([A-Z0-9]+\)$", "", candidate_base).strip()
            fund_id = self.get_fund_id(candidate_base)
            if not fund_id and resolved_sym.endswith("E"):
                fund_id = self.get_fund_id(resolved_sym[:-1] + "(E)") or self.get_fund_id(resolved_sym[:-1] + "-E")
        return fund_id

    @staticmethod
    def _epoch_to_iso(epoch: float) -> Optional[str]:
        if epoch <= 0.0:
            return None
        return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")

    def _fetch_or_load_nav_history_by_id(
        self,
        fund_id: str,
        label: str,
        refresh: bool = False,
    ) -> Tuple[NavHistoryStatus, Dict[str, float], Optional[str]]:
        """Fetch or load cached NAV history dict by fund_id without caching empty responses."""
        self._load_nav_history_for_fund(fund_id)
        now = time.time()
        with self._lock:
            cached = self._nav_history_cache.get(fund_id)
            cached_at = self._nav_history_cached_at.get(fund_id, 0.0)
            has_cached = bool(cached)
            is_fresh = has_cached and (cached_at == 0.0 or (now - cached_at) < self._catalog_ttl)
            if is_fresh and cached is not None and not refresh:
                return "OK", dict(cached), self._epoch_to_iso(cached_at)

        url = _NAV_HISTORY_URL_TEMPLATE.format(fund_id=fund_id)
        try:
            log.info("Fetching historical NAV series for %s (id=%s)...", label, fund_id)
            resp = self._get_http_session().get(url, timeout=self._timeout)
            resp.raise_for_status()
            res_data = resp.json()

            nav_items = []
            if isinstance(res_data, dict):
                inner_data = res_data.get("data")
                if isinstance(inner_data, dict):
                    nav_items = inner_data.get("navs", [])
                elif isinstance(inner_data, list):
                    nav_items = inner_data

            history_dict: Dict[str, float] = {}
            for item in nav_items:
                if not isinstance(item, dict):
                    continue
                raw_d = item.get("date", "")
                raw_v = item.get("value")
                if raw_d and raw_v is not None:
                    try:
                        val_f = float(raw_v)
                    except (TypeError, ValueError):
                        continue
                    if val_f > 0.0:
                        history_dict[str(raw_d)[:10]] = val_f

            fetched_iso = self._epoch_to_iso(now)
            if not history_dict:
                # Never cache empty responses as fresh or overwrite valid cached history.
                report("funds.nav_history", Outcome.SAVED if has_cached else Outcome.EMPTY, label, "no entries")
                if has_cached and cached is not None:
                    return "STALE", dict(cached), self._epoch_to_iso(cached_at)
                return "NO_DATA", {}, fetched_iso

            with self._lock:
                self._nav_history_cache[fund_id] = history_dict
                self._nav_history_cached_at[fund_id] = now
            self._save_nav_history_for_fund(fund_id, history_dict, now)
            report("funds.nav_history", Outcome.OK, label)
            return "OK", dict(history_dict), fetched_iso
        except Exception as e:
            log.warning("Failed to fetch historical NAV for %s (id=%s): %s", label, fund_id, e)
            with self._lock:
                cached_after = self._nav_history_cache.get(fund_id)
                cached_at_after = self._nav_history_cached_at.get(fund_id, 0.0)
            report("funds.nav_history", Outcome.SAVED if cached_after else Outcome.FAILED, label, reason_of(e))
            if cached_after:
                return "STALE", dict(cached_after), self._epoch_to_iso(cached_at_after)
            return "UNAVAILABLE", {}, None

    def _fetch_fund_fact_part(self, fund_id: str, part: str) -> Optional[dict]:
        """Fetch one provider endpoint; None on any failure so callers never mistake it for 'no data'."""
        try:
            url = _FUND_FACT_URL_TEMPLATES[part].format(fund_id=fund_id)
            code = next((name for name, known in self._catalog.items() if known == fund_id), fund_id)
            with check("funds.facts", f"{code} {part}") as answer:
                resp = self._get_http_session().get(url, timeout=self._timeout)
                resp.raise_for_status()
                body = resp.json()
                data = body.get("data") if isinstance(body, dict) else None
                return answer.got(data if isinstance(data, dict) else None)
        except Exception as e:
            log.warning("Failed to fetch fund %s for id=%s: %s", part, fund_id, e)
            return None

    def _load_fund_fact_parts(self, fund_id: str) -> Dict[str, dict]:
        """Return cached provider payloads per part, refreshing expired ones in parallel."""
        path = self._fund_facts_dir / self._cache_file_name(fund_id)
        with self._lock:
            cached = self._fund_facts_cache.get(fund_id)
        if cached is None:
            cached = {}
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    cached = {
                        k: v
                        for k, v in raw.items()
                        if k in _FUND_FACT_URL_TEMPLATES and isinstance(v, dict) and isinstance(v.get("data"), dict)
                    }
                except Exception as e:
                    log.warning("Failed to load fund facts cache for %s: %s", fund_id, e)

        now = time.time()
        due = [
            part
            for part in _FUND_FACT_URL_TEMPLATES
            if now - float(cached.get(part, {}).get("cached_at", 0.0)) >= self._catalog_ttl
            and now - self._fund_facts_failed_at.get((fund_id, part), 0.0) >= _FACTS_RETRY_COOLDOWN_SECONDS
        ]
        parts = dict(cached)
        if due:
            with ThreadPoolExecutor(max_workers=len(due)) as executor:
                results = list(executor.map(lambda part: self._fetch_fund_fact_part(fund_id, part), due))
            for part, data in zip(due, results):
                if data is None:
                    self._fund_facts_failed_at[(fund_id, part)] = now
                else:
                    parts[part] = {"cached_at": now, "data": data}
        with self._lock:
            self._fund_facts_cache[fund_id] = parts
        if parts != cached:
            try:
                from tools.archivist.maintenance_guard import assert_write_allowed
                assert_write_allowed(self._cache_dir)
                self._fund_facts_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write_to(path, json.dumps(parts, ensure_ascii=False))
            except Exception as e:
                log.warning("Failed to save fund facts cache for %s: %s", fund_id, e)
        return {part: entry["data"] for part, entry in parts.items()}

    def fetch_fund_facts(self, fund_id: str) -> FundFacts:
        """Fetch dividend policy, currency, hedging, distributions, and calendar-year returns."""
        parts = self._load_fund_fact_parts(fund_id)
        profile = parts.get("profile", {})

        dividends: Optional[Tuple[Tuple[str, Decimal], ...]] = None
        if "dividend" in parts:
            rows = parts["dividend"].get("dividends") or []
            try:
                dividends = tuple(sorted(
                    (datetime.strptime(str(row["xd_date"])[:10], "%Y-%m-%d").date().isoformat(), Decimal(str(row["value"])))
                    for row in rows
                ))
            except (KeyError, TypeError, ValueError, InvalidOperation) as e:
                # A partly readable history would understate returns, so treat it as unavailable.
                log.warning("Unreadable dividend history for id=%s: %s", fund_id, e)

        annual: List[Tuple[int, Decimal]] = []
        for row in parts.get("performance", {}).get("returns_year") or []:
            if isinstance(row, dict) and row.get("value") is not None:
                try:
                    annual.append((int(row["year"]), Decimal(str(row["value"]))))
                except (KeyError, TypeError, ValueError, InvalidOperation):
                    continue

        return FundFacts(
            dividend_policy=_DIVIDEND_POLICY_MAP.get(str(profile.get("dividend_policy") or "").strip()),
            currency=str(profile.get("currency") or "").strip().upper() or None,
            fx_hedging=_FX_HEDGING_MAP.get(str(profile.get("exchange_rate_risk_spectrum") or "").strip(), "UNKNOWN"),
            has_currency_risk=(
                bool(str(profile["exchange_rate_risk_spectrum"]).strip())
                if profile.get("exchange_rate_risk_spectrum") is not None else None
            ),
            dividends=dividends,
            annual_returns_pct=tuple(annual),
            category=str(profile.get("aimc_category_name_th") or "").strip() or None,
            risk_level=profile["risk_level"] if isinstance(profile.get("risk_level"), int) else None,
            investment_strategy=str(profile.get("investment_strategy") or "").strip() or None,
        )

    def _ensure_nav_history(self, symbol: str) -> Optional[Dict[str, float]]:
        clean_sym = symbol.strip()
        fund_id = self._resolve_fund_id_with_fallbacks(clean_sym)
        if not fund_id:
            log.debug("Symbol '%s' not found for historical NAV query.", clean_sym)
            return None

        status, history_dict, _ = self._fetch_or_load_nav_history_by_id(fund_id, clean_sym)
        if status in ("UNAVAILABLE", "NOT_FOUND"):
            return None
        return history_dict

    def fetch_nav_history(self, symbol: str, *, refresh: bool = False) -> FundNavHistory:
        """Fetch full NAV history with explicit status and provenance (no suffix fallback)."""
        clean_sym = (symbol or "").strip()
        if not clean_sym:
            return FundNavHistory(status="NOT_FOUND", requested_symbol=clean_sym)

        self._ensure_catalog()
        if not self._catalog:
            return FundNavHistory(status="UNAVAILABLE", requested_symbol=clean_sym)

        norm = self._normalize_code(clean_sym)
        fund_id = self.get_fund_id(clean_sym)
        resolved_symbol: Optional[str] = None
        resolution_source: Optional[NavResolutionSource] = None

        if fund_id:
            resolved_symbol = norm
            resolution_source = "EXACT"
        else:
            pvd_sym, is_pvd = resolve_pvd_symbol(clean_sym)
            if is_pvd and pvd_sym:
                pvd_norm = self._normalize_code(pvd_sym)
                pvd_fid = self.get_fund_id(pvd_norm)
                if pvd_fid:
                    fund_id = pvd_fid
                    resolved_symbol = pvd_norm
                    resolution_source = "BUILTIN_PVD"

        if not fund_id:
            return FundNavHistory(status="NOT_FOUND", requested_symbol=clean_sym)

        status, history_dict, fetched_at = self._fetch_or_load_nav_history_by_id(fund_id, clean_sym, refresh)
        series_list: List[Tuple[str, Decimal]] = []
        for d_str in sorted(history_dict.keys()):
            val = history_dict[d_str]
            if val is not None and val > 0.0:
                series_list.append((d_str, Decimal(str(round(val, 4)))))

        return FundNavHistory(
            status=status,
            requested_symbol=clean_sym,
            resolved_symbol=resolved_symbol,
            fund_id=fund_id,
            resolution_source=resolution_source,
            series=tuple(series_list),
            fetched_at=fetched_at,
        )

    def fetch_historical_nav(self, symbol: str, target_date: str) -> Optional[float]:
        """Fetch historical NAV for a Thai mutual fund on a specific date (YYYY-MM-DD).

        If exact date is not available (e.g. weekend/holiday), returns the latest
        available NAV on or before target_date.
        """
        clean_sym = symbol.strip()
        history = self._ensure_nav_history(clean_sym)
        if not history:
            return None

        # 1. Exact match
        target_iso = target_date.strip()[:10]
        if target_iso in history:
            return round(history[target_iso], 4)

        # 2. Closest preceding date (e.g., if trade effective date falls on holiday)
        eligible_dates = [d for d in history.keys() if d <= target_iso]
        if eligible_dates:
            closest_date = max(eligible_dates)
            log.debug("No exact NAV for %s on %s; using closest prior date %s (NAV=%.4f)",
                      clean_sym, target_iso, closest_date, history[closest_date])
            return round(history[closest_date], 4)

        return None

    def fetch_nav_series(self, symbol: str, lookback_days: int = 756) -> List[Tuple[str, Decimal]]:
        """Fetch sorted ascending (YYYY-MM-DD, Decimal_nav) history series for a fund."""
        history = self._ensure_nav_history(symbol)
        if not history:
            return []

        sorted_dates = sorted(history.keys())
        if not sorted_dates:
            return []

        cutoff_iso: Optional[str] = None
        if lookback_days > 0:
            try:
                latest_d = datetime.strptime(sorted_dates[-1], "%Y-%m-%d").date()
                cutoff_iso = (latest_d - timedelta(days=lookback_days)).isoformat()
            except ValueError:
                cutoff_iso = None

        series: List[Tuple[str, Decimal]] = []
        for d_str in sorted_dates:
            if cutoff_iso and d_str < cutoff_iso:
                continue
            val = history[d_str]
            if val is not None and val > 0:
                series.append((d_str, Decimal(str(round(val, 4)))))
        return series

    def _load_constituents_cache(self) -> None:
        """Load constituents from disk cache into memory."""
        with self._lock:
            if self._constituents_loaded:
                return
            if self._constituents_cache_file.exists():
                try:
                    with open(self._constituents_cache_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, dict):
                            self._constituents_cache = data
                except Exception as e:
                    log.warning("Failed to load constituents cache: %s", e)
            self._constituents_loaded = True

    def _save_constituents_cache(self) -> None:
        """Save in-memory constituents cache to disk using atomic swap."""
        try:
            content = json.dumps(self._constituents_cache, ensure_ascii=False, indent=2)
            _atomic_write_to(self._constituents_cache_file, content)
        except Exception as e:
            log.warning("Failed to save constituents cache to disk: %s", e)

    def _find_fund_id(self, resolved_sym: str) -> Optional[str]:
        # Resolve fund_id
        fund_id = self.get_fund_id(resolved_sym)
        if not fund_id:
            # Try stripped variations (e.g. TLNDQINCOME-UH-X -> TLNDQINCOME, SCBS&P500E -> SCBS&P500)
            candidate_base = re.sub(r"(?:-(?:UH|X|A|D|E|SSF|RMF|P|I|B|\([A-Z0-9]+\)))+$", "", resolved_sym, flags=re.IGNORECASE)
            candidate_base = re.sub(r"\([A-Z0-9]+\)$", "", candidate_base).strip()
            fund_id = self.get_fund_id(candidate_base)
            if not fund_id and resolved_sym.endswith("E"):
                fund_id = self.get_fund_id(resolved_sym[:-1] + "(E)") or self.get_fund_id(resolved_sym[:-1] + "-E")
        return fund_id

    def fetch_constituents(self, symbol: str) -> Optional[FundConstituentsData]:
        """Fetch constituents breakdown (top holdings, sectors, asset allocation) for a fund."""
        clean_sym = symbol.strip()
        resolved_sym, is_pvd = resolve_pvd_symbol(clean_sym)
        cache_key = self._normalize_code(clean_sym)

        self._load_constituents_cache()
        now = time.time()

        # Check in-memory cache
        cached_entry = self._constituents_cache.get(cache_key)
        if cached_entry:
            cached_at = cached_entry.get("cached_at", 0.0)
            if (
                cached_entry.get("version") == _CONSTITUENTS_CACHE_VERSION
                and now - cached_at < self._constituents_ttl
            ):
                try:
                    return FundConstituentsData.model_validate(cached_entry["data"])
                except Exception as e:
                    log.warning("Failed to parse cached constituents for %s: %s", clean_sym, e)

        fund_id = self._find_fund_id(resolved_sym)

        # Fallback: if not found in Finnomena catalog or API, check if master fund catalog matches
        master_entry = find_master_fund(resolved_sym) or find_master_fund(clean_sym)

        if not fund_id and not master_entry:
            log.debug("No fund ID or master fund found for '%s' (resolved '%s')", clean_sym, resolved_sym)
            if cached_entry:
                return FundConstituentsData.model_validate(cached_entry["data"])
            return None

        data_payload: Optional[dict] = None
        if fund_id:
            url = _PORTFOLIO_URL_TEMPLATE.format(fund_id=fund_id)
            try:
                log.info("Fetching fund portfolio for %s (id=%s) from %s", resolved_sym, fund_id, url)
                resp = self._get_http_session().get(url, timeout=self._timeout)
                resp.raise_for_status()
                res_json = resp.json()
                if isinstance(res_json, dict):
                    data_payload = res_json.get("data") if "data" in res_json else res_json
                report("funds.holdings", Outcome.OK if data_payload else Outcome.EMPTY, clean_sym)
            except Exception as e:
                report("funds.holdings", Outcome.SAVED if cached_entry else Outcome.FAILED, clean_sym, reason_of(e))
                log.warning("Failed to fetch fund portfolio for %s (id=%s): %s", resolved_sym, fund_id, e)
                if cached_entry:
                    log.info("Returning stale cached constituents for %s", clean_sym)
                    return FundConstituentsData.model_validate(cached_entry["data"])

        as_of_date = ""
        top_holdings: List[FundHoldingItem] = []
        sector_breakdown: List[FundSectorItem] = []
        asset_allocation: Dict[str, Decimal] = {}
        master_fund_name: Optional[str] = master_entry.master_name if master_entry else None
        master_fund_ticker: Optional[str] = master_entry.master_ticker if master_entry else None
        master_price_symbol: Optional[str] = master_entry.price_symbol if master_entry else None

        if data_payload and isinstance(data_payload, dict):
            h_date, raw_holdings = _extract_elements(data_payload.get("top_holdings"))
            s_date, raw_sector = _extract_elements(data_payload.get("sector") or data_payload.get("global_stock_sector"))
            a_date, alloc_elems = _extract_elements(data_payload.get("asset_allocation"))

            as_of_date = str(data_payload.get("as_of_date") or h_date or s_date or a_date or "")[:10]

            master_fund_name, master_fund_ticker, master_price_symbol = _read_top_holdings(
                top_holdings, sector_breakdown, master_fund_name, master_fund_ticker, master_price_symbol,
                raw_holdings, raw_sector,
            )
            _read_sectors(sector_breakdown, raw_sector)
            _read_allocation(data_payload, asset_allocation, alloc_elems)

        # If top_holdings is still empty, and we have master_entry fallback:
        if not top_holdings and master_entry:
            master_fund_name, master_fund_ticker, master_price_symbol = _use_master_fund(
                master_entry, top_holdings, sector_breakdown,
            )

        is_curated = False
        if not as_of_date:
            if master_entry and getattr(master_entry, "as_of_date", None):
                as_of_date = master_entry.as_of_date
                is_curated = getattr(master_entry, "is_curated", True)
            else:
                as_of_date = "UNKNOWN"

        result = FundConstituentsData(
            fund_id=fund_id or "MASTER_FALLBACK",
            symbol=clean_sym,
            as_of_date=as_of_date,
            master_fund_name=master_fund_name,
            master_fund_ticker=master_fund_ticker,
            master_price_symbol=master_price_symbol,
            top_holdings=top_holdings,
            sector_breakdown=sector_breakdown,
            asset_allocation=asset_allocation,
            is_curated=is_curated,
            fetched_at=datetime.now(timezone.utc).isoformat(),
        )

        with self._lock:
            self._constituents_cache[cache_key] = {
                "version": _CONSTITUENTS_CACHE_VERSION,
                "cached_at": now,
                "data": json.loads(result.model_dump_json()),
            }
            self._save_constituents_cache()

        return result
