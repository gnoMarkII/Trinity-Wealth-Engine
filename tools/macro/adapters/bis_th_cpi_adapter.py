"""Keyless HTTP Adapter for Thailand Headline CPI YoY via BIS SDMX v2 API.

Source: Bank for International Settlements (stats.bis.org) — WS_LONG_CPI (M.TH.771)
Reports monthly year-on-year consumer price inflation for Thailand consolidated from
official national statistics (MOC / BOT) with zero API key required.
"""
from __future__ import annotations

import calendar
import csv
import io
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import List, Optional, Tuple

import requests

from core.data_health import watched
from core.logger import get_logger
from tools.market.bis_bulk_file import fetch_monthly_csv

logger = get_logger(__name__)

BIS_TH_CPI_YOY_URL = (
    "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_LONG_CPI/1.0/"
    "M.TH.771?startPeriod=2024-01&format=csv"
)


@dataclass(frozen=True)
class BisThailandCpiSnapshot:
    series_id: str
    indicator_name: str
    source_authority: str
    frequency: str
    unit: str
    value: float
    prev: Optional[float]
    ma: Optional[float]
    period: str
    observed_at: str
    observation_count: int


def _month_end_iso(period: str) -> str:
    clean = period.strip()
    if len(clean) == 7 and clean[4] == "-":
        year = int(clean[:4])
        month = int(clean[5:7])
        last_day = calendar.monthrange(year, month)[1]
        return f"{year:04d}-{month:02d}-{last_day:02d}"
    return clean


def parse_bis_th_cpi_csv(csv_text: str) -> BisThailandCpiSnapshot:
    """Parse BIS WS_LONG_CPI SDMX CSV text into a validated snapshot using Decimal math."""
    if not csv_text or not csv_text.strip():
        raise ValueError("Empty BIS Thailand CPI CSV response")
    if "<html" in csv_text[:400].lower() or "request rejected" in csv_text[:400].lower():
        raise ValueError("BIS Thailand CPI response rejected by upstream HTML/WAF page")

    clean_text = csv_text.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(clean_text))
    points: List[Tuple[str, Decimal]] = []

    for row in reader:
        if not row:
            continue
        period = (row.get("TIME_PERIOD") or row.get("time_period") or "").strip()
        raw_val = (row.get("OBS_VALUE") or row.get("obs_value") or "").strip()
        ref_area = (row.get("REF_AREA") or row.get("ref_area") or "TH").strip().upper()
        if ref_area and ref_area != "TH":
            continue
        if not period or not raw_val or raw_val in {".", "-", "NaN", "nan"}:
            continue
        try:
            dec_val = Decimal(raw_val)
        except InvalidOperation:
            continue
        points.append((period, dec_val))

    if not points:
        raise ValueError("No valid Thailand CPI YoY observations found in BIS CSV")

    # Sort chronologically by YYYY-MM period and deduplicate keeping latest row
    deduped = dict(sorted(points, key=lambda item: item[0]))
    ordered = sorted(deduped.items(), key=lambda item: item[0])

    latest_period, latest_dec = ordered[-1]
    prev_dec = ordered[-2][1] if len(ordered) >= 2 else None
    # 12-month MA, matching the monthly US series in ingest.py so momentum
    # scores compare the same horizon across countries.
    window = [val for _, val in ordered[-12:]]
    ma_dec = (sum(window, Decimal("0")) / Decimal(len(window))).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    latest_rounded = latest_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    prev_rounded = (
        prev_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if prev_dec is not None
        else None
    )

    return BisThailandCpiSnapshot(
        series_id="TH_CPI_YOY",
        indicator_name="Thailand CPI Inflation YoY",
        source_authority="BIS Consolidated National Statistics (MOC / BOT Thailand)",
        frequency="Monthly",
        unit="% YoY",
        value=float(latest_rounded),
        prev=float(prev_rounded) if prev_rounded is not None else None,
        ma=float(ma_dec),
        period=latest_period,
        observed_at=_month_end_iso(latest_period),
        observation_count=len(ordered),
    )


class BisThailandCpiHttpAdapter:
    """Fetches Thailand monthly Headline CPI YoY (%) from BIS SDMX without an API key."""

    def __init__(
        self,
        fixture_path: Optional[Path] = None,
        timeout: int = 15,
    ) -> None:
        self._fixture_path = fixture_path
        self._timeout = timeout

    @watched("macro.thai_cpi_backup")
    def fetch_thailand_cpi_yoy(self) -> BisThailandCpiSnapshot:
        if self._fixture_path and self._fixture_path.exists():
            text = self._fixture_path.read_text(encoding="utf-8")
        else:
            try:
                resp = requests.get(
                    BIS_TH_CPI_YOY_URL,
                    timeout=self._timeout,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                )
                resp.raise_for_status()
                text = resp.text
            except requests.RequestException as exc:
                logger.warning("BIS API failed, reading the download file instead: %s", exc)
                text = fetch_monthly_csv("WS_LONG_CPI", {"REF_AREA": {"TH"}, "UNIT_MEASURE": {"771"}}, self._timeout)
        return parse_bis_th_cpi_csv(text)
