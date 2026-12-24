"""Keyless adapter for Thailand Manufacturing Production Index (MPI) YoY from OIE.

Source: Office of Industrial Economics (สศอ.) — fixed-URL workbook ``Prodidx1_E.xlsx``
(listed on data.go.th). The monthly sheet holds the chain-linked index (2021=100);
YoY, prev and the 12-month MA are computed here with Decimal. The parser locates the
row and month columns by their labels, and fails closed if the base year changes so
indices from two bases are never mixed.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from core.data_health import watched
from core.logger import get_logger
from tools.macro.adapters._official_series import (
    OfficialSeriesSnapshot,
    build_snapshot,
    month_end_iso,
    pct_change,
)
from tools.macro.adapters._xlsx_reader import column_index, read_sheet

logger = get_logger(__name__)

OIE_MPI_XLSX_URL = (
    "https://www.oie.go.th/assets/portals/1/fileups/2/files/Industrial%20index/"
    "indexes_eng/month/Prodidx1_E.xlsx"
)
OIE_MPI_SHEET = "รายเดือน"
OIE_MPI_BASE_LABEL = "2021=100"
OIE_MPI_ROW_LABEL = "integrated index (not seasonally adjusted)"
# Official YoY may differ from ours only by display rounding of the published index.
OFFICIAL_YOY_TOLERANCE = Decimal("0.05")

_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1
)}
_YEAR_RE = re.compile(r"^(20\d{2})$")


def _month_number(label: str) -> Optional[int]:
    clean = re.sub(r"[^A-Z]", "", (label or "").upper())
    return _MONTHS.get(clean[:3]) if clean else None


def _to_decimal(raw: Optional[str]) -> Optional[Decimal]:
    try:
        return Decimal(str(raw).strip()) if raw not in (None, "") else None
    except InvalidOperation:
        return None


def parse_oie_mpi_xlsx(content: bytes) -> OfficialSeriesSnapshot:
    rows = read_sheet(content, OIE_MPI_SHEET, source="OIE MPI")

    preamble = " ".join(v for n in sorted(rows)[:6] for v in rows[n].values())
    if OIE_MPI_BASE_LABEL not in preamble.replace(" ", ""):
        raise ValueError(f"OIE MPI: reference year is no longer {OIE_MPI_BASE_LABEL}; parser needs review")

    header_no = next(
        (n for n in sorted(rows) if sum(1 for v in rows[n].values() if _YEAR_RE.match(v.strip())) >= 2),
        None,
    )
    if header_no is None or header_no + 1 not in rows:
        raise ValueError("OIE MPI: year/month header rows not found")
    year_row, month_row = rows[header_no], rows[header_no + 1]

    target = next(
        (rows[n] for n in sorted(rows) if any(v.strip().lower() == OIE_MPI_ROW_LABEL for v in rows[n].values())),
        None,
    )
    if target is None:
        raise ValueError("OIE MPI: 'Integrated Index (Not seasonally adjusted)' row not found")

    levels: Dict[Tuple[int, int], Decimal] = {}
    current_year: Optional[int] = None
    official_yoy: Optional[Decimal] = None
    for col in sorted(set(year_row) | set(month_row), key=column_index):
        year_label = year_row.get(col, "").strip()
        if _YEAR_RE.match(year_label):
            current_year = int(year_label)
        elif "previous year" in year_label.lower():
            official_yoy = _to_decimal(target.get(col))
            continue
        month = _month_number(month_row.get(col, ""))
        if current_year is None or month is None:
            continue
        value = _to_decimal(target.get(col))
        if value is not None:
            levels[(current_year, month)] = value

    yoy_points: List[Tuple[str, str, Decimal]] = []
    for (year, month) in sorted(levels):
        base = levels.get((year - 1, month))
        if base is None:
            continue
        yoy_points.append(
            (f"{year:04d}-{month:02d}", month_end_iso(year, month), pct_change(levels[(year, month)], base))
        )

    if official_yoy is not None and yoy_points:
        if abs(yoy_points[-1][2] - official_yoy) > OFFICIAL_YOY_TOLERANCE:
            raise ValueError(
                f"OIE MPI: computed YoY {yoy_points[-1][2]:.2f} disagrees with published {official_yoy:.2f}"
            )

    return build_snapshot(
        series_id="TH_MPI_YOY",
        indicator_name="Thailand Manufacturing Production Index YoY (MPI)",
        source_authority="Office of Industrial Economics (OIE / สศอ. กระทรวงอุตสาหกรรม)",
        frequency="Monthly",
        yoy_points=yoy_points,
        ma_window=12,
        min_points=13,
    )


class OieMpiHttpAdapter:
    """Downloads the OIE MPI workbook (keyless) and parses the national NSA index."""

    def __init__(self, fixture_path: Optional[Path] = None, timeout: int = 30) -> None:
        self._fixture_path = fixture_path
        self._timeout = timeout

    @watched("macro.thai_output")
    def fetch_mpi_yoy(self) -> OfficialSeriesSnapshot:
        if self._fixture_path and self._fixture_path.exists():
            content = self._fixture_path.read_bytes()
        else:
            resp = requests.get(
                OIE_MPI_XLSX_URL,
                timeout=self._timeout,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            resp.raise_for_status()
            content = resp.content
        return parse_oie_mpi_xlsx(content)
