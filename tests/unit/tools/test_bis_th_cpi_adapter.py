"""Unit tests for Keyless BIS SDMX Thailand Headline CPI YoY adapter."""
from pathlib import Path
import pytest

from tools.macro.adapters.bis_th_cpi_adapter import (
    BisThailandCpiHttpAdapter,
    parse_bis_th_cpi_csv,
)

SAMPLE_BIS_CSV = """FREQ,REF_AREA,UNIT_MEASURE,OBS_CONF,TIME_PERIOD,OBS_VALUE
M,TH,771,F,2026-07,1.95
M,TH,771,F,2026-08,2.50599
M,TH,771,F,2026-09,2.816901
M,TH,771,F,2026-10,3.9
"""


def test_parse_bis_th_cpi_csv_uses_decimal_and_computes_12m_ma():
    snap = parse_bis_th_cpi_csv(SAMPLE_BIS_CSV)
    assert snap.series_id == "TH_CPI_YOY"
    assert snap.period == "2026-10"
    assert snap.observed_at == "2026-10-31"
    assert snap.value == 3.9
    assert snap.prev == 2.82
    # 12-month window; only 4 months available: (1.95 + 2.50599 + 2.816901 + 3.9) / 4 = 2.793223 -> 2.79
    assert snap.ma == 2.79
    assert snap.observation_count == 4


def test_parse_bis_th_cpi_csv_rejects_waf_html():
    with pytest.raises(ValueError, match="HTML/WAF"):
        parse_bis_th_cpi_csv("<html><title>Request Rejected</title></html>")


def test_parse_bis_th_cpi_csv_rejects_empty_observations():
    with pytest.raises(ValueError, match="No valid Thailand CPI"):
        parse_bis_th_cpi_csv("FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE\nM,TH,2026-10,.\n")


def test_bis_th_cpi_adapter_loads_fixture(tmp_path: Path):
    fixture = tmp_path / "bis_cpi.csv"
    fixture.write_text(SAMPLE_BIS_CSV, encoding="utf-8")
    adapter = BisThailandCpiHttpAdapter(fixture_path=fixture)
    snap = adapter.fetch_thailand_cpi_yoy()
    assert snap.period == "2026-10"
    assert snap.value == 3.9
