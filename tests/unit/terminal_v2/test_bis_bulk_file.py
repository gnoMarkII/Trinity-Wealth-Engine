"""When the BIS API is down, policy rates and Thai inflation come from the portal's download file."""
import io
from unittest.mock import MagicMock
import zipfile

import pytest
import requests

from tools.macro.adapters.bis_th_cpi_adapter import BisThailandCpiHttpAdapter
from tools.market.terminal_v2.adapters.bis_adapter import BisPolicyRatesHttpAdapter
from tools.market.terminal_v2.domain.errors import ProviderError

HEAD = "FREQ,REF_AREA,UNIT_MEASURE,COMPILATION,2026-10,2026-10-01,2026-11,2026-12\n"
FILES = {
    "WS_CBPOL": HEAD + "D,TH,368,repo,,9,,\nM,TH,368,repo,1.25,,1.00,\nM,US,368,target,3.875,,3.625,NaN\nM,CH,368,x,0,,0,\n",
    "WS_LONG_CPI": HEAD + "M,TH,628,index,100,,101,\nM,TH,771,change,0.4,,0.6,\nM,US,771,change,3,,3,\n",
}


@pytest.fixture
def api_down(monkeypatch):
    broken = {"file": False}

    def get(url, **_):
        dataset = next((d for d in FILES if f"/bulk/{d}_" in url), None)
        response = MagicMock()
        if dataset is None or broken["file"]:
            response.raise_for_status.side_effect = requests.HTTPError("503")
            return response
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            archive.writestr(f"{dataset}.csv", FILES[dataset])
        response.content = packed.getvalue()
        return response

    monkeypatch.setattr(requests, "get", get)
    return broken


def test_policy_rates_use_the_latest_month_of_the_monthly_series(api_down):
    rates = {r.country: r for r in BisPolicyRatesHttpAdapter().fetch_global_policy_rates().rates}
    assert sorted(rates) == ["TH", "US"]
    assert (rates["TH"].rate_value, rates["TH"].effective_date, rates["TH"].previous_rate) == (1.0, "2026-11", 1.25)
    assert (rates["US"].rate_value, rates["US"].effective_date) == (3.625, "2026-11")


def test_thai_inflation_is_the_yearly_change_not_the_index(api_down):
    cpi = BisThailandCpiHttpAdapter().fetch_thailand_cpi_yoy()
    assert (cpi.value, cpi.prev, cpi.period) == (0.6, 0.4, "2026-11")


def test_both_down_is_an_error(api_down):
    api_down["file"] = True
    with pytest.raises(ProviderError):
        BisPolicyRatesHttpAdapter().fetch_global_policy_rates()
