"""Application service for Keyless Thailand Hard Data Sync & Official Release Updates.

Architecture Layer 2 (Application):
Pure Python + Decimal validation, zero direct filesystem I/O and zero HTTP imports.
All persistence and external keyless sync calls flow through ThaiHardDataPort.
"""
from __future__ import annotations

import calendar
import logging
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional

from application.macro.ports import ThaiHardDataPort
from core.market_calendar import BANGKOK_TZ

log = logging.getLogger(__name__)

# Refresh-on-use threshold for keyless feeds (see ThaiHardDataPort.sync_if_stale).
AUTO_SYNC_MAX_AGE_HOURS = 24.0

_QUARTER_RE = re.compile(r"^(20\d{2})-Q([1-4])$")
_MONTH_RE = re.compile(r"^(20\d{2})-(0[1-9]|1[0-2])$")
_DATE_RE = re.compile(r"^(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")

_SERIES_CATALOG: Dict[str, Dict[str, Any]] = {
    "TH_REAL_GDP": {
        "indicator_name": "Thailand Real GDP YoY",
        "thai_label": "การเติบโต GDP ไทย (Real GDP YoY)",
        "source_authority": "สำนักงานสภาพัฒนาการเศรษฐกิจและสังคมแห่งชาติ (สศช. / NESDC)",
        "frequency": "Quarterly",
        "unit": "% YoY",
        "cutoff_days": 180,
        "min_val": Decimal("-30"),
        "max_val": Decimal("30"),
        "sync_mode": "keyless_auto",
    },
    "TH_CPI_YOY": {
        "indicator_name": "Thailand CPI Inflation YoY",
        "thai_label": "เงินเฟ้อทั่วไปไทย (Headline CPI YoY)",
        "source_authority": "สำนักงานนโยบายและยุทธศาสตร์การค้า กระทรวงพาณิชย์ (สนค. / MOC; สำรอง: BIS)",
        "frequency": "Monthly",
        "unit": "% YoY",
        "cutoff_days": 90,
        "min_val": Decimal("-20"),
        "max_val": Decimal("40"),
        "sync_mode": "keyless_auto",
    },
    "TH_CORE_CPI_YOY": {
        "indicator_name": "Thailand Core CPI YoY",
        "thai_label": "เงินเฟ้อพื้นฐานไทย (Core CPI YoY)",
        "source_authority": "สำนักงานนโยบายและยุทธศาสตร์การค้า กระทรวงพาณิชย์ (สนค. / MOC)",
        "frequency": "Monthly",
        "unit": "% YoY",
        "cutoff_days": 90,
        "min_val": Decimal("-10"),
        "max_val": Decimal("30"),
        "sync_mode": "keyless_auto",
    },
    "TH_MPI_YOY": {
        "indicator_name": "Thailand Manufacturing Production Index YoY (MPI)",
        "thai_label": "ดัชนีผลผลิตอุตสาหกรรมไทย (MPI YoY)",
        "source_authority": "สำนักงานเศรษฐกิจอุตสาหกรรม (สศอ. / OIE)",
        "frequency": "Monthly",
        "unit": "% YoY",
        "cutoff_days": 90,
        "min_val": Decimal("-50"),
        "max_val": Decimal("50"),
        "sync_mode": "keyless_auto",
    },
    "TH_POLICY_RATE": {
        "indicator_name": "Bank of Thailand Policy Rate",
        "thai_label": "อัตราดอกเบี้ยนโยบายไทย (กนง. / BOT)",
        "source_authority": "ธนาคารแห่งประเทศไทย (ธปท. / BOT via BIS)",
        "frequency": "Event / Daily",
        "unit": "% per annum",
        "cutoff_days": 180,
        "min_val": Decimal("0"),
        "max_val": Decimal("25"),
        "sync_mode": "keyless_auto",
    },
    "TH_DEBT_TO_GDP_PCT": {
        "indicator_name": "Thailand Debt to GDP Ratio",
        "thai_label": "หนี้สาธารณะต่อ GDP ไทย",
        "source_authority": "สำนักงานบริหารหนี้สาธารณะ กระทรวงการคลัง (สบน. / MOF)",
        "frequency": "Monthly",
        "unit": "%",
        "cutoff_days": 150,  # MOF publishes ~3 months after the reference month
        "min_val": Decimal("0"),
        "max_val": Decimal("200"),
        "sync_mode": "keyless_auto",
    },
    "TH_PUBLIC_DEBT_TOTAL": {
        "indicator_name": "Thailand Public Debt Total",
        "thai_label": "ยอดหนี้สาธารณะคงค้างรวม",
        "source_authority": "สำนักงานบริหารหนี้สาธารณะ กระทรวงการคลัง (สบน. / MOF)",
        "frequency": "Monthly",
        "unit": "Million THB",
        "cutoff_days": 150,  # MOF publishes ~3 months after the reference month
        "min_val": Decimal("0"),
        "max_val": Decimal("100000000"),
        "sync_mode": "keyless_auto",
    },
    "TH_GOV_YIELD_2Y": {
        "indicator_name": "Thailand 2Y Gov Bond Yield",
        "thai_label": "ผลตอบแทนพันธบัตรรัฐบาลไทย 2 ปี",
        "source_authority": "สมาคมตลาดตราสารหนี้ไทย (ThaiBMA)",
        "frequency": "Daily",
        "unit": "%",
        "cutoff_days": 7,
        "min_val": Decimal("-5"),
        "max_val": Decimal("25"),
        "sync_mode": "keyless_auto",
    },
    "TH_GOV_YIELD_10Y": {
        "indicator_name": "Thailand 10Y Gov Bond Yield",
        "thai_label": "ผลตอบแทนพันธบัตรรัฐบาลไทย 10 ปี",
        "source_authority": "สมาคมตลาดตราสารหนี้ไทย (ThaiBMA)",
        "frequency": "Daily",
        "unit": "%",
        "cutoff_days": 7,
        "min_val": Decimal("-5"),
        "max_val": Decimal("25"),
        "sync_mode": "keyless_auto",
    },
}

EDITABLE_OFFICIAL_SERIES = frozenset(
    {"TH_REAL_GDP", "TH_CPI_YOY", "TH_CORE_CPI_YOY", "TH_MPI_YOY", "TH_POLICY_RATE"}
)

PRIMARY_DISPLAY_ORDER = (
    "TH_REAL_GDP",
    "TH_CPI_YOY",
    "TH_CORE_CPI_YOY",
    "TH_MPI_YOY",
    "TH_POLICY_RATE",
    "TH_DEBT_TO_GDP_PCT",
    "TH_GOV_YIELD_2Y",
    "TH_GOV_YIELD_10Y",
)


def _normalize_observed_at(period: Optional[str], observed_at: Optional[str]) -> str:
    candidate = (observed_at or period or "").strip()
    if not candidate:
        raise ValueError("ต้องระบุงวดข้อมูล (period) หรือวันที่สังเกตการณ์ (observed_at)")

    if _DATE_RE.match(candidate):
        datetime.strptime(candidate, "%Y-%m-%d")
        return candidate

    m_month = _MONTH_RE.match(candidate)
    if m_month:
        year = int(m_month.group(1))
        month = int(m_month.group(2))
        last_day = calendar.monthrange(year, month)[1]
        return f"{year:04d}-{month:02d}-{last_day:02d}"

    m_quarter = _QUARTER_RE.match(candidate)
    if m_quarter:
        year = int(m_quarter.group(1))
        quarter = int(m_quarter.group(2))
        month = quarter * 3
        last_day = calendar.monthrange(year, month)[1]
        return f"{year:04d}-{month:02d}-{last_day:02d}"

    raise ValueError(
        "รูปแบบวันที่/งวดไม่ถูกต้อง — ใช้ YYYY-MM-DD, YYYY-MM หรือ YYYY-Q1..Q4 เท่านั้น"
    )


def _parse_decimal_bound(raw: Any, min_val: Decimal, max_val: Decimal, field_name: str) -> float:
    try:
        dec = Decimal(str(raw).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} ต้องเป็นตัวเลขที่ถูกต้อง") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} ต้องเป็นตัวเลขจำกัดค่าได้")
    if dec < min_val or dec > max_val:
        raise ValueError(f"{field_name} อยู่นอกช่วงที่สมเหตุสมผล ({min_val} ถึง {max_val})")
    return float(dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


class ThaiHardDataApplicationService:
    """Manages keyless Thailand hard data sync and verified official release updates."""

    def __init__(self, store: ThaiHardDataPort) -> None:
        self._store = store

    def get_snapshot(self, as_of_date: Optional[str] = None) -> Dict[str, Any]:
        raw = self._store.load_snapshot_raw()
        return self._build_snapshot(raw, as_of_date=as_of_date)

    def sync_keyless(self, as_of_date: Optional[str] = None) -> Dict[str, Any]:
        raw = self._store.sync_keyless()
        return self._build_snapshot(raw, as_of_date=as_of_date)

    def ensure_fresh(self, max_age_hours: float = AUTO_SYNC_MAX_AGE_HOURS) -> bool:
        """Refresh-on-use: sync the keyless feeds when the last sync is too old.

        Safe to call from request handlers and background tasks: it never raises,
        and returns True only when a new sync was recorded.
        """
        try:
            return bool(self._store.sync_if_stale(max_age_hours))
        except Exception as exc:  # pragma: no cover - adapter already swallows errors
            log.warning("[THAI SYNC] | ensure_fresh failed | %s", exc)
            return False

    def record_official_release(
        self,
        *,
        series_id: str,
        value: Optional[float] = None,
        prev: Optional[float] = None,
        period: Optional[str] = None,
        observed_at: Optional[str] = None,
        published_at: Optional[str] = None,
        source_authority: Optional[str] = None,
        csv_text: Optional[str] = None,
        as_of_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_id = (series_id or "").strip().upper()
        if clean_id not in EDITABLE_OFFICIAL_SERIES:
            raise ValueError(
                f"ไม่รองรับการบันทึก series_id '{series_id}' (รองรับเฉพาะ: {', '.join(sorted(EDITABLE_OFFICIAL_SERIES))})"
            )

        meta = _SERIES_CATALOG[clean_id]
        authority = (source_authority or "").strip() or meta["source_authority"]

        if csv_text is not None and csv_text.strip():
            raw = self._store.import_csv(clean_id, csv_text, authority)
            imported = (raw.get("records") or {}).get(clean_id)
            if not imported or imported.get("value") is None:
                reason = (imported or {}).get("gap_reason") or "ไม่พบค่าตัวเลขใน CSV ที่นำเข้า"
                raise ValueError(reason)
            return self._build_snapshot(raw, as_of_date=as_of_date)

        if value is None:
            raise ValueError("ต้องระบุค่าตัวเลข (value) หรือวางข้อมูล CSV ทางการ (csv_text)")

        validated_val = _parse_decimal_bound(value, meta["min_val"], meta["max_val"], "value")
        validated_prev = (
            _parse_decimal_bound(prev, meta["min_val"], meta["max_val"], "prev")
            if prev is not None
            else None
        )
        iso_observed = _normalize_observed_at(period, observed_at)

        today_str = as_of_date or datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d")
        obs_dt = datetime.strptime(iso_observed, "%Y-%m-%d")
        today_dt = datetime.strptime(today_str, "%Y-%m-%d")
        if obs_dt > today_dt:
            raise ValueError(f"วันที่สังเกตการณ์ ({iso_observed}) ต้องไม่อยู่ในอนาคต")

        clean_published: Optional[str] = None
        if published_at and published_at.strip():
            clean_published = _normalize_observed_at(published_at.strip(), published_at.strip())

        clean_period = (period or "").strip() or iso_observed[:7]
        record_dict = {
            "series_id": clean_id,
            "indicator_name": meta["indicator_name"],
            "source_authority": authority,
            "frequency": meta["frequency"],
            "unit": meta["unit"],
            "value": validated_val,
            "prev": validated_prev,
            "ma": None,
            "period": clean_period,
            "observed_at": iso_observed,
            "published_at": clean_published or today_str,
            "is_verified": True,
            "status": "verified",
            "gap_reason": "",
        }
        raw = self._store.save_record(clean_id, record_dict)
        return self._build_snapshot(raw, as_of_date=as_of_date)

    def _build_snapshot(self, raw: Dict[str, Any], as_of_date: Optional[str] = None) -> Dict[str, Any]:
        today_str = as_of_date or datetime.now(BANGKOK_TZ).strftime("%Y-%m-%d")
        today_dt = datetime.strptime(today_str, "%Y-%m-%d")
        records_map = raw.get("records") if isinstance(raw, dict) else {}
        if not isinstance(records_map, dict):
            records_map = {}

        items: List[Dict[str, Any]] = []
        data_gaps: List[str] = []

        for series_id in PRIMARY_DISPLAY_ORDER:
            meta = _SERIES_CATALOG[series_id]
            rec = records_map.get(series_id) if isinstance(records_map.get(series_id), dict) else None
            val = rec.get("value") if rec else None
            observed_raw = (rec.get("observed_at") or rec.get("period") or "") if rec else ""
            observed_iso: Optional[str] = None
            age_days: Optional[int] = None
            status = "missing"
            gap_reason = (rec.get("gap_reason") or "") if rec else "ยังไม่มีข้อมูลตัวเลขในคลัง"
            is_verified = False

            if val is not None and observed_raw:
                try:
                    observed_iso = _normalize_observed_at(str(observed_raw), str(observed_raw))
                    age_days = (today_dt - datetime.strptime(observed_iso, "%Y-%m-%d")).days
                    if age_days < 0:
                        status = "unverified"
                        gap_reason = "วันที่ข้อมูลอยู่ในอนาคต"
                    elif age_days > meta["cutoff_days"]:
                        status = "stale"
                        gap_reason = f"ข้อมูลอายุ {age_days} วัน (เกินกรอบความสด {meta['cutoff_days']} วัน)"
                    else:
                        status = "verified"
                        gap_reason = ""
                        is_verified = True
                except ValueError:
                    status = "unverified"
                    gap_reason = "รูปแบบวันที่ไม่ถูกต้อง"

            if series_id in ("TH_REAL_GDP", "TH_CPI_YOY") and not is_verified:
                data_gaps.append(f"{meta['thai_label']} ({gap_reason or 'รออัปเดต'})")

            items.append(
                {
                    "series_id": series_id,
                    "indicator_name": meta["indicator_name"],
                    "thai_label": meta["thai_label"],
                    "source_authority": (rec.get("source_authority") if rec else None) or meta["source_authority"],
                    "frequency": (rec.get("frequency") if rec else None) or meta["frequency"],
                    "unit": (rec.get("unit") if rec else None) or meta["unit"],
                    "value": val,
                    "prev": rec.get("prev") if rec else None,
                    "ma": rec.get("ma") if rec else None,
                    "period": rec.get("period") if rec else None,
                    "observed_at": observed_iso or (str(observed_raw) if observed_raw else None),
                    "published_at": rec.get("published_at") if rec else None,
                    "is_verified": is_verified,
                    "status": status,
                    "age_days": age_days,
                    "cutoff_days": meta["cutoff_days"],
                    "sync_mode": meta["sync_mode"],
                    "editable": series_id in EDITABLE_OFFICIAL_SERIES,
                    "gap_reason": gap_reason,
                }
            )

        verified_count = sum(1 for item in items if item["is_verified"])
        return {
            "as_of_date": today_str,
            "last_refreshed_at": raw.get("last_refreshed_at") if isinstance(raw, dict) else None,
            "last_synced_at": raw.get("last_synced_at") if isinstance(raw, dict) else None,
            "records": items,
            "verified_count": verified_count,
            "total_count": len(items),
            "data_gaps": data_gaps,
            "is_hard_data_complete": len(data_gaps) == 0,
        }
