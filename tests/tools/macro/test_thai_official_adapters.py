"""Thai official-source adapters (OIE MPI, NESDC QGDP, MOC/TPSO CPI) and refresh-on-use sync.

All fixtures are built in-memory; nothing here touches the network or the real store.
"""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import escape

import pytest
from fastapi.testclient import TestClient

from tools.macro.adapters import thai_hard_data_adapter as thai
from tools.macro.adapters._official_series import OfficialSeriesSnapshot
from tools.macro.adapters._xlsx_reader import column_index, read_sheet
from tools.macro.adapters.nesdc_qgdp_adapter import (
    _require_nesdc,
    find_all_tables_page,
    find_excel_link,
    parse_nesdc_qgdp_xlsx,
)
from tools.macro.adapters.oie_mpi_adapter import parse_oie_mpi_xlsx
from tools.macro.adapters.tpso_cpi_adapter import parse_tpso_cpi


# ── xlsx fixture builder ────────────────────────────────────────────────────

def _col_letters(idx: int) -> str:
    out = ""
    while idx:
        idx, rem = divmod(idx - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


def _make_xlsx(sheets: dict[str, dict[int, dict[str, object]]]) -> bytes:
    """Minimal workbook: inline strings for text, plain <v> for numbers."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        sheet_entries, rels = [], []
        for i, (name, rows) in enumerate(sheets.items(), start=1):
            sheet_entries.append(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>')
            rels.append(
                f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/'
                f'2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
            )
            xml_rows = []
            for r in sorted(rows):
                cells = []
                for col in sorted(rows[r], key=column_index):
                    val = rows[r][col]
                    if isinstance(val, (int, float)):
                        cells.append(f'<c r="{col}{r}"><v>{val}</v></c>')
                    else:
                        cells.append(f'<c r="{col}{r}" t="inlineStr"><is><t>{escape(str(val))}</t></is></c>')
                xml_rows.append(f'<row r="{r}">{"".join(cells)}</row>')
            zf.writestr(
                f"xl/worksheets/sheet{i}.xml",
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{"".join(xml_rows)}</sheetData></worksheet>',
            )
        zf.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(sheet_entries)}</sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels)}</Relationships>',
        )
    return buf.getvalue()


# ── OIE MPI ────────────────────────────────────────────────────────────────

_MONTHS = ["JAN.", "FEB.", "MAR.", "APR.", "MAY.", "JUN.", "JUL.", "AUG.", "SEP.", "OCT.", "NOV.", "DEC."]


def _mpi_workbook(base_label="2021=100", official_yoy=2.0, row_label="Integrated Index (Not seasonally adjusted)"):
    """2024 index 100, 2025 index 102 (+2%), 2026 Jan-Sep 103.02 (+1%), Oct 104.04 (+2%)."""
    year_row = {"A": "Product", "D": "Weight"}
    month_row: dict[str, object] = {}
    nsa = {"C": row_label, "D": 100}
    sa = {"C": "Integrated Index (Seasonally adjusted)", "D": 100}
    col = 5
    for year, months in ((2024, 12), (2025, 12), (2026, 10)):
        year_row[_col_letters(col)] = str(year)
        for m in range(1, months + 1):
            letter = _col_letters(col)
            month_row[letter] = _MONTHS[m - 1] + ("*" if (year, m) == (2026, 10) else "")
            level = {2024: 100, 2025: 102}.get(year, 104.04 if m == 10 else 103.02)
            nsa[letter] = level
            sa[letter] = 999  # decoy row must never be read
            col += 1
    year_row[_col_letters(col)] = "% Change from previous month"
    year_row[_col_letters(col + 1)] = "% Change from previous year"
    nsa[_col_letters(col)] = 0.99
    nsa[_col_letters(col + 1)] = official_yoy
    return _make_xlsx({
        "รายเดือน": {
            1: {"A": "INDICES BY INDUSTRY AND COMMODITY"},
            3: {"A": f"(by Chain Link Approach, Refence Year {base_label})"},
            4: year_row,
            5: month_row,
            6: sa,
            7: nsa,
        }
    })


def test_xlsx_reader_reads_named_sheet_inline_and_numbers():
    rows = read_sheet(_make_xlsx({"Other": {1: {"A": "x"}}, "Data": {2: {"A": "label", "BX": 1.5}}}), "Data")
    assert rows[2] == {"A": "label", "BX": "1.5"}


def test_oie_mpi_parses_nsa_row_by_labels():
    snap = parse_oie_mpi_xlsx(_mpi_workbook())
    assert snap.series_id == "TH_MPI_YOY"
    assert snap.period == "2026-10"
    assert snap.observed_at == "2026-10-31"
    assert snap.value == 2.0
    assert snap.prev == 1.0
    # last 12 YoY: Nov/Dec 2025 (2, 2) + Jan-Sep 2026 (1 x 9) + Oct 2026 (2) = 15 / 12
    assert snap.ma == 1.25
    assert snap.observation_count == 22


def test_oie_mpi_fails_closed_on_rebase():
    with pytest.raises(ValueError, match="reference year"):
        parse_oie_mpi_xlsx(_mpi_workbook(base_label="2026=100"))


def test_oie_mpi_fails_closed_when_row_missing():
    with pytest.raises(ValueError, match="not found"):
        parse_oie_mpi_xlsx(_mpi_workbook(row_label="Integrated Index (renamed)"))


def test_oie_mpi_fails_closed_when_published_yoy_disagrees():
    with pytest.raises(ValueError, match="disagrees"):
        parse_oie_mpi_xlsx(_mpi_workbook(official_yoy=5.0))


def test_oie_mpi_rejects_html_page():
    with pytest.raises(ValueError, match="HTML"):
        parse_oie_mpi_xlsx(b"<!DOCTYPE html><html><body>blocked</body></html>")


# ── NESDC QGDP ─────────────────────────────────────────────────────────────

def _qgdp_workbook(title="Table 2 :  Expenditure on gross domestic product, chain volume measures "
                         "[reference year = 2002] (original)"):
    rows: dict[int, dict[str, object]] = {
        1: {"A": title},
        5: {"O": "Expenditure on gross domestic product (CVM) (14)", "Q": "Gross domestic product (CVM) (15)"},
    }
    r = 6
    data = [
        ("2024", [("Q1", 1000), ("Q2", 1000), ("Q3", 1000), ("Q4", 1000)]),
        ("2025p1", [("Q1", 1020), ("Q2", 1020), ("Q3", 1020), ("Q4", 1020)]),
        ("2026p1", [("Q1r", 1030.2), ("Q2r", 1030.2), ("Q3", 1050.6)]),
    ]
    for year_label, quarters in data:
        rows[r] = {"A": year_label, "O": 1, "Q": 4000}
        r += 1
        for q_label, value in quarters:
            rows[r] = {"A": q_label, "O": 1, "Q": value}
            r += 1
    rows[r] = {"A": "Note : Chain volume series are not additive."}
    return _make_xlsx({"Table 1": {1: {"A": "decoy"}}, "Table 2": rows})


def test_nesdc_qgdp_computes_same_quarter_yoy():
    snap = parse_nesdc_qgdp_xlsx(_qgdp_workbook())
    assert snap.series_id == "TH_REAL_GDP"
    assert snap.period == "2026-Q3"
    assert snap.observed_at == "2026-09-30"
    assert snap.value == 3.0
    assert snap.prev == 1.0  # revised Q2 (Q2r) is used
    assert snap.ma == 1.75  # Q4'25 2 + Q1 1 + Q2 1 + Q3 3
    assert snap.frequency == "Quarterly"


def test_nesdc_qgdp_fails_closed_when_table_is_not_original_cvm():
    with pytest.raises(ValueError, match="chain volume"):
        parse_nesdc_qgdp_xlsx(_qgdp_workbook(title="Table 2 : GDP chain volume measures (seasonally adjusted)"))


def test_nesdc_discovery_helpers_and_host_pinning():
    feed = (
        "<rss><channel><item><title>Infographic QGDP3/2569</title><link>https://www.nesdc.go.th/x/</link></item>"
        "<item><title>All Tables QGDP (Download Excel Files)</title>"
        "<link>https://www.nesdc.go.th/download/all-tables-qgdp-download-excel-files/</link></item></channel></rss>"
    )
    assert find_all_tables_page(feed) == "https://www.nesdc.go.th/download/all-tables-qgdp-download-excel-files/"
    assert find_all_tables_page("<rss></rss>") is None
    page = '<td><a href="https://www.nesdc.go.th/?p=122021&amp;ddl=122135" class="icon_excel">excel</a></td>'
    assert find_excel_link(page) == "https://www.nesdc.go.th/?p=122021&ddl=122135"
    with pytest.raises(ValueError, match="non-NESDC"):
        _require_nesdc("https://evil.example.com/QGDP.xlsx")
    with pytest.raises(ValueError, match="non-NESDC"):
        _require_nesdc("http://www.nesdc.go.th/QGDP.xlsx")


# ── MOC / TPSO CPI ─────────────────────────────────────────────────────────

def _tpso_payload(core_mismatch=False):
    """Headline: index +1%/yr from Nov 2024 (BE 2567); Nov 2026 jumps to +1.99%. Core: flat 0.5%."""
    def commodity(code, name, build):
        years: dict[int, list] = {}
        for year, month, index, yoy in build():
            years.setdefault(year + 543, []).append(
                {"month": month, "type": "TG", "index": index, "changeYear": yoy}
            )
        return {
            "commodityCode": code,
            "commodityNameEN": name,
            "years": [{"year": y, "months": list(reversed(ms))} for y, ms in sorted(years.items(), reverse=True)],
        }

    def headline():
        out = []
        for year in (2024, 2025, 2026):
            for month in range(1, 13):
                if (year, month) < (2024, 11) or (year, month) > (2026, 11):
                    continue
                index = {2024: 100.0, 2025: 101.0, 2026: 102.01}[year]
                yoy = 0.4 if year == 2024 else 1.0
                if (year, month) == (2026, 11):
                    index, yoy = 103.02, 1.99
                out.append((year, month, index, yoy))
        return out

    def core():
        out = []
        for year, month, _, _ in headline():
            index = {2024: 100.0, 2025: 100.5, 2026: 101.0}[year]
            yoy = 0.1 if year == 2024 else round((index / {2025: 100.0, 2026: 100.5}[year] - 1) * 100, 2)
            if core_mismatch and (year, month) == (2026, 6):
                yoy = 3.0
            out.append((year, month, index, yoy))
        return out

    return [commodity("00000", "ALL COMMODITIES", headline), commodity("93000", "All Items Less Raw Food and Energy", core)]


def test_tpso_headline_and_core_use_official_yoy():
    payload = _tpso_payload()
    head = parse_tpso_cpi(payload, "TH_CPI_YOY")
    assert (head.period, head.observed_at) == ("2026-11", "2026-11-30")
    assert head.value == 1.99
    assert head.prev == 1.0
    assert head.ma == pytest.approx(1.08, abs=0.005)  # (1.0 x 11 + 1.99) / 12 = 1.0825
    assert head.observation_count == 25
    core = parse_tpso_cpi(payload, "TH_CORE_CPI_YOY")
    assert core.series_id == "TH_CORE_CPI_YOY"
    assert core.value == 0.5


def test_tpso_accepts_dict_wrapped_payload():
    assert parse_tpso_cpi({"cpig": _tpso_payload()}, "TH_CPI_YOY").value == 1.99


def test_tpso_fails_closed_when_published_yoy_disagrees_with_index():
    with pytest.raises(ValueError, match="disagrees"):
        parse_tpso_cpi(_tpso_payload(core_mismatch=True), "TH_CORE_CPI_YOY")


def test_tpso_fails_closed_when_commodity_missing_or_history_short():
    with pytest.raises(ValueError, match="missing"):
        parse_tpso_cpi([_tpso_payload()[0]], "TH_CORE_CPI_YOY")
    short = _tpso_payload()[0]
    short["years"] = short["years"][:1]  # only 2026 (11 months)
    with pytest.raises(ValueError, match="need at least 13"):
        parse_tpso_cpi([short], "TH_CPI_YOY")


# ── sync wiring ────────────────────────────────────────────────────────────

def _raise(*args, **kwargs):
    raise RuntimeError("feed unavailable")


def _snap(series_id, value, period, observed_at, source="test-source", frequency="Monthly"):
    return OfficialSeriesSnapshot(
        series_id=series_id, indicator_name=series_id, source_authority=source, frequency=frequency,
        unit="% YoY", value=value, prev=value - 0.1, ma=value, period=period, observed_at=observed_at,
        observation_count=24,
    )


def _stub_feeds(monkeypatch, *, tpso=None, oie=None, nesdc=None, bis_cpi=None):
    from tools.macro.adapters import bis_th_cpi_adapter, nesdc_qgdp_adapter, oie_mpi_adapter, tpso_cpi_adapter
    from tools.market.terminal_v2.adapters import bis_adapter, mof_th_adapter, thaibma_adapter

    monkeypatch.setattr(mof_th_adapter, "MofThailandAdapter", _raise)
    monkeypatch.setattr(bis_adapter, "BisPolicyRatesHttpAdapter", _raise)
    monkeypatch.setattr(thaibma_adapter, "ThaiBmaPublicAdapter", _raise)
    monkeypatch.setattr(
        tpso_cpi_adapter, "TpsoCpiHttpAdapter",
        (lambda: SimpleNamespace(fetch_payload=lambda: tpso)) if tpso is not None else _raise,
    )
    monkeypatch.setattr(
        oie_mpi_adapter, "OieMpiHttpAdapter",
        (lambda: SimpleNamespace(fetch_mpi_yoy=lambda: oie)) if oie is not None else _raise,
    )
    monkeypatch.setattr(
        nesdc_qgdp_adapter, "NesdcQgdpHttpAdapter",
        (lambda: SimpleNamespace(fetch_real_gdp_yoy=lambda: nesdc)) if nesdc is not None else _raise,
    )
    monkeypatch.setattr(
        bis_th_cpi_adapter, "BisThailandCpiHttpAdapter",
        (lambda: SimpleNamespace(fetch_thailand_cpi_yoy=lambda: bis_cpi)) if bis_cpi is not None else _raise,
    )


def _stored(series_id, value, period, observed_at):
    return {
        "series_id": series_id, "indicator_name": series_id, "source_authority": "stored",
        "frequency": "Monthly", "unit": "% YoY", "value": value, "prev": None, "ma": None,
        "period": period, "observed_at": observed_at, "is_verified": True, "status": "verified",
        "gap_reason": "",
    }


def test_sync_writes_official_feeds_and_prefers_tpso_headline(tmp_path, monkeypatch):
    store = tmp_path / "official_hard_data.json"
    bis_called = SimpleNamespace(count=0)

    def bis_sentinel():
        bis_called.count += 1
        raise AssertionError("BIS must not be used when TPSO headline succeeds")

    _stub_feeds(
        monkeypatch,
        tpso=_tpso_payload(),
        oie=_snap("TH_MPI_YOY", 0.35, "2026-10", "2026-10-31"),
        nesdc=_snap("TH_REAL_GDP", 2.87, "2026-Q3", "2026-09-30", frequency="Quarterly"),
    )
    from tools.macro.adapters import bis_th_cpi_adapter
    monkeypatch.setattr(bis_th_cpi_adapter, "BisThailandCpiHttpAdapter", bis_sentinel)

    records = thai.sync_thai_macro_data(store_path=store)

    assert bis_called.count == 0
    assert records["TH_CPI_YOY"].value == 1.99
    assert "TPSO" in records["TH_CPI_YOY"].source_authority
    assert records["TH_CORE_CPI_YOY"].value == 0.5
    assert records["TH_MPI_YOY"].value == 0.35
    assert records["TH_REAL_GDP"].period == "2026-Q3"
    assert records["TH_REAL_GDP"].is_verified is True
    persisted = json.loads(store.read_text(encoding="utf-8"))
    assert persisted["last_synced_at"]
    assert persisted["records"]["TH_REAL_GDP"]["observed_at"] == "2026-09-30"


def test_sync_falls_back_to_bis_and_keeps_stored_records_when_feeds_fail(tmp_path, monkeypatch):
    store = tmp_path / "official_hard_data.json"
    store.write_text(json.dumps({"records": {
        "TH_CORE_CPI_YOY": _stored("TH_CORE_CPI_YOY", 1.44, "2026-08", "2026-08-31"),
        "TH_MPI_YOY": _stored("TH_MPI_YOY", 4.2, "2026-08", "2026-08-31"),
    }}), encoding="utf-8")
    _stub_feeds(monkeypatch, bis_cpi=_snap("TH_CPI_YOY", 3.9, "2026-10", "2026-10-31", source="BIS"))

    records = thai.sync_thai_macro_data(store_path=store)

    assert records["TH_CPI_YOY"].source_authority == "BIS"
    assert records["TH_CORE_CPI_YOY"].value == 1.44  # TPSO down: stored kept
    assert records["TH_MPI_YOY"].value == 4.2  # OIE down: stored kept
    assert "TH_REAL_GDP" not in records  # NESDC down, nothing stored: no synthetic value


def test_sync_never_replaces_newer_stored_official_record(tmp_path, monkeypatch):
    store = tmp_path / "official_hard_data.json"
    store.write_text(json.dumps({"records": {
        "TH_MPI_YOY": _stored("TH_MPI_YOY", 0.35, "2026-10", "2026-10-31"),
    }}), encoding="utf-8")
    _stub_feeds(monkeypatch, oie=_snap("TH_MPI_YOY", 1.84, "2026-09", "2026-09-30"))

    records = thai.sync_thai_macro_data(store_path=store)

    assert records["TH_MPI_YOY"].period == "2026-10"
    assert records["TH_MPI_YOY"].value == 0.35


def test_previous_period_helper():
    assert thai._is_previous_period("2026-09", "2026-10")
    assert thai._is_previous_period("2025-12", "2026-01")
    assert thai._is_previous_period("2026-Q2", "2026-Q3")
    assert thai._is_previous_period("2025-Q4", "2026-Q1")
    assert not thai._is_previous_period("2026-08", "2026-10")
    assert not thai._is_previous_period("2026-Q3", "2026-10")


# ── refresh-on-use ─────────────────────────────────────────────────────────

def _write_store(path: Path, last_synced_at):
    path.write_text(json.dumps({
        "records": {"TH_MPI_YOY": _stored("TH_MPI_YOY", 0.35, "2026-10", "2026-10-31")},
        "last_refreshed_at": last_synced_at,
        "last_synced_at": last_synced_at,
    }), encoding="utf-8")


@pytest.fixture
def counting_sync(monkeypatch):
    calls = SimpleNamespace(count=0)

    def fake_sync(store_path=None):
        calls.count += 1
        data = json.loads(Path(store_path).read_text(encoding="utf-8")) if Path(store_path).exists() else {"records": {}}
        data["last_synced_at"] = datetime.now().isoformat()
        Path(store_path).write_text(json.dumps(data), encoding="utf-8")
        return {}

    monkeypatch.setattr(thai, "sync_thai_macro_data", fake_sync)
    return calls


def test_auto_sync_disabled_by_flag(tmp_path, monkeypatch, counting_sync):
    monkeypatch.setenv("THAI_AUTO_SYNC_ENABLED", "false")
    store = thai.ThaiHardDataStoreAdapter(store_path=tmp_path / "s.json")
    assert store.sync_if_stale() is False
    assert counting_sync.count == 0


def test_auto_sync_skips_fresh_and_runs_when_stale_or_never_synced(tmp_path, monkeypatch, counting_sync):
    monkeypatch.setenv("THAI_AUTO_SYNC_ENABLED", "true")
    path = tmp_path / "s.json"
    store = thai.ThaiHardDataStoreAdapter(store_path=path)

    _write_store(path, (datetime.now() - timedelta(hours=2)).isoformat())
    assert store.sync_if_stale(max_age_hours=24) is False
    assert counting_sync.count == 0

    _write_store(path, (datetime.now() - timedelta(hours=30)).isoformat())
    assert store.sync_if_stale(max_age_hours=24) is True
    assert counting_sync.count == 1

    _write_store(path, None)
    assert store.sync_if_stale(max_age_hours=24) is True
    assert counting_sync.count == 2


def test_auto_sync_skips_while_another_sync_holds_the_lock(tmp_path, monkeypatch, counting_sync):
    monkeypatch.setenv("THAI_AUTO_SYNC_ENABLED", "true")
    store = thai.ThaiHardDataStoreAdapter(store_path=tmp_path / "s.json")
    assert thai._SYNC_LOCK.acquire(blocking=False)
    try:
        assert store.sync_if_stale() is False
    finally:
        thai._SYNC_LOCK.release()
    assert counting_sync.count == 0


def test_auto_sync_swallows_feed_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("THAI_AUTO_SYNC_ENABLED", "true")
    monkeypatch.setattr(thai, "sync_thai_macro_data", _raise)
    store = thai.ThaiHardDataStoreAdapter(store_path=tmp_path / "s.json")
    assert store.sync_if_stale() is False
    assert not thai._SYNC_LOCK.locked()


def test_manual_save_does_not_count_as_feed_sync(tmp_path):
    path = tmp_path / "s.json"
    _write_store(path, "2026-12-01T09:00:00")
    store = thai.ThaiHardDataStoreAdapter(store_path=path)
    store.save_record("TH_MPI_YOY", _stored("TH_MPI_YOY", 0.4, "2026-10", "2026-10-31"))
    raw = store.load_snapshot_raw()
    assert raw["last_synced_at"] == "2026-12-01T09:00:00"
    assert raw["last_refreshed_at"] != "2026-12-01T09:00:00"


def test_service_ensure_fresh_delegates_and_never_raises():
    from application.macro.thai_hard_data_service import ThaiHardDataApplicationService

    ok = ThaiHardDataApplicationService(store=SimpleNamespace(sync_if_stale=lambda hours: True))
    assert ok.ensure_fresh() is True
    broken = ThaiHardDataApplicationService(store=SimpleNamespace(sync_if_stale=_raise))
    assert broken.ensure_fresh() is False


def test_get_hard_data_schedules_background_refresh(tmp_path, monkeypatch, counting_sync):
    from api.auth import require_session
    from api.dependencies import get_thai_hard_data_service
    from api.main import app
    from application.macro.thai_hard_data_service import ThaiHardDataApplicationService

    monkeypatch.setenv("THAI_AUTO_SYNC_ENABLED", "true")
    path = tmp_path / "s.json"
    _write_store(path, None)
    svc = ThaiHardDataApplicationService(store=thai.ThaiHardDataStoreAdapter(store_path=path))
    app.dependency_overrides[require_session] = lambda: {"user": "test_pm"}
    app.dependency_overrides[get_thai_hard_data_service] = lambda: svc
    try:
        resp = TestClient(app).get("/api/macro/thailand/hard-data")
        assert resp.status_code == 200
        assert resp.json()["last_synced_at"] is None  # answered from the stored snapshot
        assert counting_sync.count == 1  # refresh ran as a background task
        assert json.loads(path.read_text(encoding="utf-8"))["last_synced_at"]
    finally:
        app.dependency_overrides.pop(require_session, None)
        app.dependency_overrides.pop(get_thai_hard_data_service, None)


def test_sync_with_every_feed_down_does_not_advance_last_synced_at(tmp_path, monkeypatch):
    path = tmp_path / "official_hard_data.json"
    _write_store(path, "2026-12-01T09:00:00")
    _stub_feeds(monkeypatch)  # every upstream raises

    records = thai.sync_thai_macro_data(store_path=path)

    assert records["TH_MPI_YOY"].value == 0.35
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["last_synced_at"] == "2026-12-01T09:00:00"  # offline run is not a sync


def test_auto_sync_reports_false_when_no_feed_succeeds(tmp_path, monkeypatch):
    monkeypatch.setenv("THAI_AUTO_SYNC_ENABLED", "true")
    path = tmp_path / "official_hard_data.json"
    _write_store(path, (datetime.now() - timedelta(hours=30)).isoformat())
    _stub_feeds(monkeypatch)

    assert thai.ThaiHardDataStoreAdapter(store_path=path).sync_if_stale() is False


def test_manual_save_waits_for_in_flight_sync_instead_of_being_overwritten(tmp_path):
    import threading

    path = tmp_path / "s.json"
    _write_store(path, None)
    store = thai.ThaiHardDataStoreAdapter(store_path=path)
    done = threading.Event()

    def manual_edit():
        store.save_record("TH_MPI_YOY", _stored("TH_MPI_YOY", 9.99, "2026-10", "2026-10-31"))
        done.set()

    assert thai._SYNC_LOCK.acquire(blocking=False)  # a feed sync is "in flight"
    try:
        worker = threading.Thread(target=manual_edit)
        worker.start()
        assert not done.wait(0.3)  # blocked behind the sync
        # The in-flight sync persists its (older) view of the store.
        _write_store(path, "2026-12-18T10:00:00")
    finally:
        thai._SYNC_LOCK.release()
    worker.join(5)
    assert done.is_set()
    raw = store.load_snapshot_raw()
    assert raw["records"]["TH_MPI_YOY"]["value"] == 9.99  # manual edit lands last
    assert raw["last_synced_at"] == "2026-12-18T10:00:00"


# ── per-series freshness ───────────────────────────────────────────────────

def _debt_record(series_id, value, observed_at):
    return thai.ThaiHardDataRecord(
        series_id=series_id, indicator_name={"TH_DEBT_TO_GDP_PCT": "Thailand Debt to GDP Ratio"}.get(
            series_id, "Thailand Public Debt Total"),
        source_authority="MOF", frequency="Monthly", unit="%", value=value, period=observed_at[:7],
        observed_at=observed_at, is_verified=True, status="verified",
    )


def _debt_observables(observed_at, as_of):
    recs = {
        "TH_DEBT_TO_GDP_PCT": _debt_record("TH_DEBT_TO_GDP_PCT", 67.94, observed_at),
        "TH_PUBLIC_DEBT_TOTAL": _debt_record("TH_PUBLIC_DEBT_TOTAL", 13191837.86, observed_at),
    }
    obs = thai.ThaiHardDataAdapter(override_records=recs, load_defaults=False).as_observables(as_of_date=as_of)
    return {o.observable_id: o for o in obs if "debt" in o.observable_id}


def test_public_debt_uses_150_day_window_for_mof_publication_lag():
    from tools.macro.scoring import _calculate_matrix_scores_from_observables

    obs = _debt_observables("2026-08-31", "2026-12-18")  # 109 days: past 90, within 150
    assert all(o.is_valid and o.status == "verified" for o in obs.values())
    fiscal = _calculate_matrix_scores_from_observables(list(obs.values()))["Thailand"]["fiscal_health"]
    assert fiscal["debt_to_gdp_pct"] == 67.94
    assert fiscal["status"] == "within_ceiling"


def test_public_debt_still_goes_stale_past_150_days():
    obs = _debt_observables("2026-06-30", "2026-12-18")  # 171 days
    assert all(o.status == "stale" and not o.is_valid for o in obs.values())
    assert "150-day" in obs["obs_th_debt_to_gdp_mof"].stale_reason


def test_freshness_cutoffs_match_application_catalog():
    from application.macro.thai_hard_data_service import _SERIES_CATALOG

    for series_id, meta in _SERIES_CATALOG.items():
        assert thai.freshness_cutoff_days(series_id, meta["frequency"]) == meta["cutoff_days"], series_id
