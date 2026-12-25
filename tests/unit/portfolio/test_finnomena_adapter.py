import json
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from tools.portfolio.adapters.price_history_adapter import PriceHistoryAdapter
from tools.portfolio.adapters.thai_fund.finnomena_adapter import FinnomenaFundAdapter
from tools.portfolio.ports.thai_fund_port import FundNavData


@pytest.fixture
def sample_catalog_json():
    return [
        {"id": "F00000ZMXD", "short_code": "PRINCIPAL VNEQ-A", "name_th": "พรินซิเพิล เวียดนาม อิควิตี้"},
        {"id": "F000016LB4", "short_code": "KT-ASIAG-A", "name_th": "เคแทม เอเชีย โกรท อิควิตี้"},
        {"id": "F00001LRQS", "short_code": "DAOL-KOREAEQ", "name_th": "ดาโอ โคเรีย อิควิตี้"},
    ]


@pytest.fixture
def sample_nav_json():
    return {
        "status": True,
        "data": {
            "fund_id": "F00000ZMXD",
            "short_code": "PRINCIPAL VNEQ-A",
            "navs": [
                {
                    "date": "2026-09-03T00:00:00Z",
                    "value": 12.0125,
                    "percent_change": 0.5,
                },
                {
                    "date": "2026-09-04T00:00:00Z",
                    "value": 12.1371,
                    "percent_change": 1.04,
                },
            ],
        },
    }


def test_has_fund_with_mock_catalog(tmp_path, sample_catalog_json):
    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    
    mock_resp = MagicMock()
    mock_resp.json.return_value = sample_catalog_json
    mock_resp.raise_for_status.return_value = None

    with patch.object(adapter._session, "get", return_value=mock_resp):
        assert adapter.has_fund("PRINCIPAL VNEQ-A") is True
        assert adapter.has_fund("KT-ASIAG-A") is True
        assert adapter.has_fund("DAOL-KOREAEQ") is True
        assert adapter.has_fund("UNKNOWN-FUND") is False


def test_fetch_nav_success(tmp_path, sample_catalog_json, sample_nav_json):
    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    
    mock_catalog_resp = MagicMock()
    mock_catalog_resp.json.return_value = sample_catalog_json
    mock_catalog_resp.raise_for_status.return_value = None

    mock_nav_resp = MagicMock()
    mock_nav_resp.json.return_value = sample_nav_json
    mock_nav_resp.raise_for_status.return_value = None

    def mock_get(url, *args, **kwargs):
        if "public/list" in url:
            return mock_catalog_resp
        return mock_nav_resp

    with patch.object(adapter._session, "get", side_effect=mock_get):
        nav_data = adapter.fetch_nav("PRINCIPAL VNEQ-A")
        assert nav_data is not None
        assert isinstance(nav_data, FundNavData)
        assert nav_data.symbol == "PRINCIPAL VNEQ-A"
        assert nav_data.nav == 12.1371
        assert nav_data.nav_date == "2026-09-04"
        assert nav_data.percent_change == 1.04
        assert nav_data.currency == "THB"


def test_fetch_nav_unknown_fund_returns_none(tmp_path, sample_catalog_json):
    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    
    mock_catalog_resp = MagicMock()
    mock_catalog_resp.json.return_value = sample_catalog_json
    mock_catalog_resp.raise_for_status.return_value = None

    with patch.object(adapter._session, "get", return_value=mock_catalog_resp) as mock_get:
        nav_data = adapter.fetch_nav("NOT-A-FUND")
        assert nav_data is None
        called_urls = [c.args[0] for c in mock_get.call_args_list]
        assert len(called_urls) >= 1
        assert all("public/list" in u for u in called_urls)
        assert not any("/nav/" in u for u in called_urls)


def test_fetch_nav_network_error_returns_none(tmp_path, sample_catalog_json, caplog):
    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    adapter._catalog = {"PRINCIPAL VNEQ-A": "F00000ZMXD"}
    adapter._catalog_loaded_at = 9999999999.0

    with patch.object(adapter._session, "get", side_effect=Exception("Connection reset")) as mock_get:
        nav_data = adapter.fetch_nav("PRINCIPAL VNEQ-A")
        assert nav_data is None
        mock_get.assert_called_once()
        assert "F00000ZMXD" in mock_get.call_args.args[0]
        assert "/nav/" in mock_get.call_args.args[0]
        assert "Connection reset" in caplog.text


def test_get_fund_name_and_nav_includes_name_th(tmp_path, sample_catalog_json, sample_nav_json):
    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))

    mock_catalog_resp = MagicMock()
    mock_catalog_resp.json.return_value = sample_catalog_json
    mock_catalog_resp.raise_for_status.return_value = None

    mock_nav_resp = MagicMock()
    mock_nav_resp.json.return_value = sample_nav_json
    mock_nav_resp.raise_for_status.return_value = None

    def mock_get(url, *args, **kwargs):
        if "public/list" in url:
            return mock_catalog_resp
        return mock_nav_resp

    with patch.object(adapter._session, "get", side_effect=mock_get):
        assert adapter.get_fund_name("PRINCIPAL VNEQ-A") == "พรินซิเพิล เวียดนาม อิควิตี้"
        assert adapter.get_fund_name("PRINCIPAL-VNEQ-A") == "พรินซิเพิล เวียดนาม อิควิตี้"
        assert adapter.get_fund_name("KT-ASIAG-A") == "เคแทม เอเชีย โกรท อิควิตี้"
        assert adapter.get_fund_name("UNKNOWN-FUND") is None

        nav_data = adapter.fetch_nav("PRINCIPAL VNEQ-A")
        assert nav_data is not None
        assert nav_data.name_th == "พรินซิเพิล เวียดนาม อิควิตี้"

    # Reload from disk cache in a fresh adapter instance without network calls
    adapter2 = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    with patch.object(adapter2._session, "get", side_effect=AssertionError("Should read from cache")):
        assert adapter2.get_fund_name("PRINCIPAL VNEQ-A") == "พรินซิเพิล เวียดนาม อิควิตี้"


def test_get_fund_id_throttles_miss_refreshes_within_cooldown(tmp_path, sample_catalog_json):
    import os
    import time

    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    mock_resp = MagicMock()
    mock_resp.json.return_value = sample_catalog_json
    mock_resp.raise_for_status.return_value = None

    # 1. Fresh catalog loaded from HTTP: multiple unknown symbols do 0 extra HTTP refreshes
    with patch.object(adapter._session, "get", return_value=mock_resp) as mock_get:
        assert adapter.get_fund_id("PRINCIPAL VNEQ-A") == "F00000ZMXD"
        assert adapter.get_fund_id("GOLD-99.99") is None
        assert adapter.get_fund_id("NVDA") is None
        assert adapter.get_fund_id("UNKNOWN_PVD") is None
        assert mock_get.call_count == 1

    # 2. Disk cache older than 1 hour cooldown (still within 24h TTL):
    #    at most 1 miss-triggered force refresh across multiple unknown symbols
    cache_file = tmp_path / "finnomena_funds_catalog.json"
    stale_mtime = time.time() - 7200  # 2 hours ago (> 1h miss cooldown, < 24h catalog TTL)
    os.utime(cache_file, (stale_mtime, stale_mtime))

    adapter_stale = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    with patch.object(adapter_stale._session, "get", return_value=mock_resp) as mock_get2:
        assert adapter_stale.get_fund_id("GOLD-99.99") is None
        assert adapter_stale.get_fund_id("NVDA") is None
        assert adapter_stale.get_fund_id("UNKNOWN_PVD") is None
        assert mock_get2.call_count == 1


def test_fetch_nav_history_statuses_and_provenance(tmp_path):
    catalog = [
        {"id": "FID_BGLOBAL", "short_code": "B-GLOBAL", "name_th": "บัวหลวงโกลบอล"},
        {"id": "FID_EMPTY", "short_code": "NEW-FUND", "name_th": "กองเปิดใหม่"},
    ]
    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path), catalog_ttl=60.0)

    def make_resp(payload):
        r = MagicMock()
        r.json.return_value = payload
        r.raise_for_status.return_value = None
        return r

    nav_payload = {
        "data": {
            "navs": [
                {"date": "2026-01-01T00:00:00Z", "value": 10.0},
                {"date": "2026-01-02T00:00:00Z", "value": 10.25},
                {"date": "2026-01-03T00:00:00Z", "value": 0.0},  # filtered out
            ]
        }
    }

    # 1. Exact hit -> OK, EXACT, positive ascending series
    with patch.object(
        adapter._session,
        "get",
        side_effect=lambda url, *a, **kw: make_resp(catalog if "public/list" in url else nav_payload),
    ):
        res = adapter.fetch_nav_history("B-GLOBAL")
        assert res.status == "OK"
        assert res.resolution_source == "EXACT"
        assert res.resolved_symbol == "B-GLOBAL"
        assert res.fund_id == "FID_BGLOBAL"
        assert len(res.series) == 2
        assert res.fetched_at is not None

    # 2. Suffix fallback is forbidden in fetch_nav_history -> NOT_FOUND
    res_missing = adapter.fetch_nav_history("B-GLOBAL-D")
    assert res_missing.status == "NOT_FOUND"
    assert res_missing.series == ()

    # Legacy fetch_nav_series keeps suffix fallback for backward compatibility
    legacy_series = adapter.fetch_nav_series("B-GLOBAL-D", lookback_days=0)
    assert len(legacy_series) == 2

    # 3. Built-in PVD mapping -> BUILTIN_PVD
    with patch(
        "tools.portfolio.adapters.thai_fund.finnomena_adapter.resolve_pvd_symbol",
        return_value=("B-GLOBAL", True),
    ):
        res_pvd = adapter.fetch_nav_history("PVD_SINSA_GLOB")
        assert res_pvd.status == "OK"
        assert res_pvd.resolution_source == "BUILTIN_PVD"
        assert res_pvd.resolved_symbol == "B-GLOBAL"

    # 4. Empty response -> NO_DATA, NOT cached as fresh 24h
    empty_payload = {"data": {"navs": []}}
    with patch.object(adapter._session, "get", return_value=make_resp(empty_payload)) as mock_get:
        res_empty_1 = adapter.fetch_nav_history("NEW-FUND")
        res_empty_2 = adapter.fetch_nav_history("NEW-FUND")
        assert res_empty_1.status == "NO_DATA"
        assert res_empty_2.status == "NO_DATA"
        assert mock_get.call_count == 2
        assert "FID_EMPTY" not in adapter._nav_history_cache

    # 5. Network failure with expired cache -> STALE (and existing cache preserved)
    adapter._nav_history_cached_at["FID_BGLOBAL"] = 1.0  # expired
    with patch.object(adapter._session, "get", side_effect=RuntimeError("timeout")):
        res_stale = adapter.fetch_nav_history("B-GLOBAL")
        assert res_stale.status == "STALE"
        assert len(res_stale.series) == 2

    # 6. Network failure with NO cache -> UNAVAILABLE
    with patch.object(adapter._session, "get", side_effect=RuntimeError("timeout")):
        res_unavail = adapter.fetch_nav_history("NEW-FUND")
        assert res_unavail.status == "UNAVAILABLE"

    # 7. Catalog load failure when empty -> UNAVAILABLE
    adapter_no_cat = FinnomenaFundAdapter(cache_dir=str(tmp_path / "empty_cat"))
    with patch.object(adapter_no_cat._session, "get", side_effect=RuntimeError("dns error")):
        res_cat_fail = adapter_no_cat.fetch_nav_history("B-GLOBAL")
        assert res_cat_fail.status == "UNAVAILABLE"


def test_per_fund_nav_cache_and_legacy_fallback(tmp_path):
    # 1. Writing creates nav_history/<fund_id>.json
    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    adapter._catalog = {"FUND-A": "FID_A", "FUND-B": "FID_B"}
    adapter._catalog_loaded_at = 9999999999.0

    nav_resp = MagicMock()
    nav_resp.raise_for_status.return_value = None
    nav_resp.json.return_value = {
        "data": {"navs": [{"date": "2026-05-01T00:00:00Z", "value": 11.25}]}
    }
    with patch.object(adapter._session, "get", return_value=nav_resp):
        res_a = adapter.fetch_nav_history("FUND-A")
        assert res_a.status == "OK"

    assert (tmp_path / "nav_history" / "FID_A.json").exists()

    # 2. Legacy combined cache file fallback when per-fund file is absent
    import time
    legacy_payload = {
        "FID_B": {
            "cached_at": time.time(),
            "navs": {"2026-05-01": 9.8, "2026-05-02": 10.1},
        }
    }
    (tmp_path / "finnomena_nav_history_cache.json").write_text(
        json.dumps(legacy_payload), encoding="utf-8"
    )
    adapter2 = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    adapter2._catalog = {"FUND-A": "FID_A", "FUND-B": "FID_B"}
    adapter2._catalog_loaded_at = 9999999999.0
    with patch.object(adapter2._session, "get", side_effect=AssertionError("Should read cache")):
        res_a2 = adapter2.fetch_nav_history("FUND-A")
        res_b2 = adapter2.fetch_nav_history("FUND-B")
        assert res_a2.status == "OK" and len(res_a2.series) == 1
        assert res_b2.status == "OK" and len(res_b2.series) == 2


def test_closing_prices_include_a_nav_that_came_out_after_the_last_look(tmp_path):
    from decimal import Decimal

    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    adapter._catalog = {"FUND-A": "FID_A"}
    adapter._catalog_loaded_at = 9999999999.0
    navs = [{"date": "2026-12-23T00:00:00Z", "value": 10.0}]
    response = MagicMock()
    response.json.side_effect = lambda: {"data": {"navs": list(navs)}}
    closes = PriceHistoryAdapter(adapter)

    with patch.object(adapter._session, "get", return_value=response) as get:
        adapter.fetch_nav_history("FUND-A")
        navs.append({"date": "2026-12-24T00:00:00Z", "value": 11.0})
        assert len(adapter.fetch_nav_history("FUND-A").series) == 1  # the copy of a moment ago will do elsewhere
        assert get.call_count == 1
        history = closes.fetch_closes("FUND-A", "THB", "2026-12-01")
        assert (history.asset_class, history.closes[-1]) == ("Fund", ("2026-12-24", Decimal("11.0")))
        assert len(adapter.fetch_nav_history("FUND-A").series) == 2

    with patch.object(adapter._session, "get", side_effect=RuntimeError("timeout")):
        with pytest.raises(ValueError, match="FUND-A"):  # the kept copy may be out of date, so say so
            closes.fetch_closes("FUND-A", "THB", "2026-12-01")


def test_fetch_fund_facts_parses_caches_and_separates_unavailable_from_empty(tmp_path):
    from decimal import Decimal

    adapter = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    payloads = {
        "profile": {
            "dividend_policy": "จ่าย",
            "currency": "THB",
            "exchange_rate_risk_spectrum": "ป้องกันความเสี่ยงอัตราแลกเปลี่ยนทั้งหมดหรือเกือบทั้งหมด",
        },
        "dividend": {
            "dividends": [
                {"xd_date": "2026-05-12T00:00:00Z", "value": "0.7"},
                {"xd_date": "2025-11-07T00:00:00Z", "value": "0.45"},
            ]
        },
        "performance": {"returns_year": [{"year": 2024, "value": None}, {"year": 2025, "value": -8.11836}]},
    }
    with patch.object(adapter, "_fetch_fund_fact_part", side_effect=lambda _fid, part: payloads[part]) as fetch:
        facts = adapter.fetch_fund_facts("FID1")
        assert adapter.fetch_fund_facts("FID1") == facts
        assert fetch.call_count == 3
        assert facts.has_currency_risk is True
        payloads["profile"] = {"exchange_rate_risk_spectrum": ""}
        assert adapter.fetch_fund_facts("THAI").has_currency_risk is False
        for fund_id, profile in (("NOLABEL", {"currency": "THB"}), ("NULL", {"exchange_rate_risk_spectrum": None})):
            payloads["profile"] = profile
            assert adapter.fetch_fund_facts(fund_id).has_currency_risk is None
    assert (facts.dividend_policy, facts.currency, facts.fx_hedging) == ("PAYING", "THB", "HEDGED")
    assert facts.dividends == (("2025-11-07", Decimal("0.45")), ("2026-05-12", Decimal("0.7")))
    assert facts.annual_returns_pct == ((2025, Decimal("-8.11836")),)

    # A new instance reads the disk cache without touching the network.
    reloaded = FinnomenaFundAdapter(cache_dir=str(tmp_path))
    with patch.object(reloaded, "_fetch_fund_fact_part", side_effect=AssertionError("network")):
        assert reloaded.fetch_fund_facts("FID1") == facts

    # A failed dividend request stays unknown, is not cached, and is not retried immediately.
    payloads["dividend"] = None
    with patch.object(adapter, "_fetch_fund_fact_part", side_effect=lambda _fid, part: payloads[part]) as fetch:
        assert adapter.fetch_fund_facts("FID2").dividends is None
        assert adapter.fetch_fund_facts("FID2").dividends is None
        assert fetch.call_count == 3
        adapter._fund_facts_failed_at.clear()
        payloads["dividend"] = {"dividends": None}
        assert adapter.fetch_fund_facts("FID2").dividends == ()

    # One unreadable row invalidates the history instead of silently understating returns.
    payloads["dividend"] = {"dividends": [{"xd_date": "2026-05-12", "value": "0.7"}, {"xd_date": None, "value": "1"}]}
    with patch.object(adapter, "_fetch_fund_fact_part", side_effect=lambda _fid, part: payloads[part]):
        assert adapter.fetch_fund_facts("FID3").dividends is None
