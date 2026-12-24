"""Keyless adapter for Thailand headline and core CPI YoY from the Ministry of Commerce.

Source: Trade Policy and Strategy Office (สนค. / TPSO) public index site
``index.tpso.go.th``. FRAGILE: this is the site's undocumented JSON API (CSRF token
+ session cookie), not a published data service, so it may change without notice.
Callers must treat any failure as "keep the stored record".

Published ``changeYear`` values are used as the official YoY, but every month whose
prior-year index is in the response is re-derived from the index with Decimal and must
agree within tolerance; any disagreement fails the whole parse closed.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json

import requests

from core.data_health import watched
from core.logger import get_logger
from tools.macro.adapters._official_series import (
    OfficialSeriesSnapshot,
    build_snapshot,
    month_end_iso,
    pct_change,
)

logger = get_logger(__name__)

TPSO_BASE_URL = "https://index.tpso.go.th"
TPSO_HEADLINE_CODE = "00000"  # รวมทุกรายการ / All commodities
TPSO_CORE_CODE = "93000"  # All items less raw food and energy
TPSO_PRICE_TYPE = "TG"  # whole-country general CPI
BUDDHIST_ERA_OFFSET = 543
HISTORY_MONTHS = 25
CROSS_CHECK_TOLERANCE = Decimal("0.05")
TPSO_SOURCE_AUTHORITY = "Trade Policy and Strategy Office, Ministry of Commerce (TPSO / MOC / กระทรวงพาณิชย์)"

_SERIES = {
    "TH_CPI_YOY": (TPSO_HEADLINE_CODE, "Thailand CPI Inflation YoY"),
    "TH_CORE_CPI_YOY": (TPSO_CORE_CODE, "Thailand Core CPI YoY"),
}


def _to_decimal(raw: Any) -> Optional[Decimal]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return Decimal(str(raw).strip())
    except InvalidOperation:
        return None


def _commodities(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("cpig")
    if not isinstance(payload, list):
        raise ValueError("TPSO CPI: unexpected response shape (expected a commodity list)")
    return [c for c in payload if isinstance(c, dict)]


def parse_tpso_cpi(payload: Any, series_id: str) -> OfficialSeriesSnapshot:
    """Parse a ``/api/cpig/filter`` response into a validated snapshot for ``series_id``."""
    code, indicator_name = _SERIES[series_id]
    commodity = next((c for c in _commodities(payload) if str(c.get("commodityCode")) == code), None)
    if commodity is None:
        raise ValueError(f"TPSO CPI: commodity {code} missing from response")

    points: Dict[Tuple[int, int], Tuple[Optional[Decimal], Decimal]] = {}
    for year_block in commodity.get("years") or []:
        try:
            year_ce = int(year_block.get("year")) - BUDDHIST_ERA_OFFSET
        except (TypeError, ValueError):
            continue
        for month_row in year_block.get("months") or []:
            if month_row.get("type") not in (None, TPSO_PRICE_TYPE):
                continue
            try:
                month = int(month_row.get("month"))
            except (TypeError, ValueError):
                continue
            yoy = _to_decimal(month_row.get("changeYear"))
            if yoy is None or not 1 <= month <= 12:
                continue
            points[(year_ce, month)] = (_to_decimal(month_row.get("index")), yoy)

    for (year, month), (index, yoy) in points.items():
        base = points.get((year - 1, month), (None, None))[0]
        if index is None or base is None:
            continue
        derived = pct_change(index, base)
        if abs(derived - yoy) > CROSS_CHECK_TOLERANCE:
            raise ValueError(
                f"TPSO CPI {code} {year}-{month:02d}: published YoY {yoy} disagrees with index-derived {derived:.2f}"
            )

    yoy_points = [
        (f"{year:04d}-{month:02d}", month_end_iso(year, month), points[(year, month)][1])
        for (year, month) in sorted(points)
    ]
    return build_snapshot(
        series_id=series_id,
        indicator_name=indicator_name,
        source_authority=TPSO_SOURCE_AUTHORITY,
        frequency="Monthly",
        yoy_points=yoy_points,
        ma_window=12,
        min_points=13,
    )


def _shift_month(year: int, month: int, delta: int) -> Tuple[int, int]:
    total = year * 12 + (month - 1) + delta
    return total // 12, total % 12 + 1


class TpsoCpiHttpAdapter:
    """Fetches headline (00000) and core (93000) CPI from the TPSO index site."""

    def __init__(
        self,
        fixture_path: Optional[Path] = None,
        timeout: int = 30,
        today: Optional[date] = None,
    ) -> None:
        self._fixture_path = fixture_path
        self._timeout = timeout
        self._today = today

    @watched("macro.thai_cpi")
    def fetch_payload(self) -> Any:
        if self._fixture_path and self._fixture_path.exists():
            return json.loads(self._fixture_path.read_text(encoding="utf-8"))

        today = self._today or date.today()
        end_year, end_month = today.year + BUDDHIST_ERA_OFFSET, today.month
        start_year, start_month = _shift_month(end_year, end_month, -HISTORY_MONTHS)
        with requests.Session() as session:
            session.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
            master = session.get(f"{TPSO_BASE_URL}/api/cpig/master", timeout=self._timeout)
            master.raise_for_status()
            bases = [int(b) for b in (master.json().get("yearBase") or []) if str(b).isdigit()]
            if not bases:
                raise ValueError("TPSO CPI: no base year advertised by /api/cpig/master")
            token = session.get(f"{TPSO_BASE_URL}/api/csrf-token", timeout=self._timeout)
            token.raise_for_status()
            csrf = token.json().get("csrfToken")
            if not csrf:
                raise ValueError("TPSO CPI: CSRF token missing")
            body = {
                "YearBase": max(bases),
                "TimeOption": True,
                "Categories": [TPSO_HEADLINE_CODE, TPSO_CORE_CODE],
                "Types": [TPSO_PRICE_TYPE],
                "Period": {
                    "StartYear": start_year,
                    "StartMonth": start_month,
                    "EndYear": end_year,
                    "EndMonth": end_month,
                },
            }
            resp = session.post(
                f"{TPSO_BASE_URL}/api/cpig/filter",
                json=body,
                headers={"X-CSRF-Token": csrf},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            return resp.json()

    def fetch_cpi_yoy(self, series_id: str) -> OfficialSeriesSnapshot:
        return parse_tpso_cpi(self.fetch_payload(), series_id)
