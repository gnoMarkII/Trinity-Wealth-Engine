import json
from unittest.mock import Mock

import pandas as pd
import pytest

from tools.macro import ingest
from tools.macro.evaluation import _extract_market_observables
from tools.macro.evaluation import _apply_validity, _infer_provider, _infer_unit
from schemas.macro_schemas import MarketObservable


@pytest.mark.parametrize('snapshot_kind', ['global', 'regional', 'country'])
def test_market_snapshot_preserves_bar_date_and_previous_price(monkeypatch, snapshot_kind):
    history = pd.DataFrame({'Close': [100.0, 105.0]}, index=pd.to_datetime(['2026-10-01', '2026-10-02']))
    ticker = Mock()
    ticker.history.return_value = history
    monkeypatch.setattr(ingest.yf, 'Ticker', lambda symbol: ticker)
    monkeypatch.delenv('FRED_API_KEY', raising=False)
    monkeypatch.setenv('ALLOW_MOCK_MACRO_INGEST', 'false')
    if snapshot_kind == 'global':
        monkeypatch.setattr(ingest, '_MACRO_TICKERS', {'^VIX': ('VIX Index', '30-day risk sentiment')})
        monkeypatch.setattr(ingest, '_GLOBAL_GROUPS', [('Risk', ['^VIX'])])
        markdown = ingest.ingest_global_macro.invoke({})
        source_key = 'Global_Macro_Snapshot'
    elif snapshot_kind == 'regional':
        monkeypatch.setattr(ingest, '_REGIONAL_TICKERS', {'EWJ': ('Japan ETF', '12-month proxy')})
        monkeypatch.setattr(ingest, '_REGIONAL_GROUPS_MAP', {'Japan': {'Growth': ['EWJ']}})
        markdown = ingest.ingest_regional_macro.invoke({})
        source_key = 'Regional_Macro_Snapshot'
    else:
        monkeypatch.setattr(ingest, '_THAI_INDICATORS', {'THB=X': ('USD/THB', 'FX')})
        monkeypatch.setattr(ingest, '_THAI_GROUPS', [('FX', ['THB=X'])])
        monkeypatch.setattr(ingest, '_CHINA_GROUPS', [])
        monkeypatch.setattr(ingest, '_JAPAN_GROUPS', [])
        monkeypatch.setattr(ingest, '_INDIA_GROUPS', [])
        monkeypatch.setattr(ingest, '_LATAM_GROUPS', [])
        markdown = ingest.ingest_country_macro.invoke({})
        source_key = 'Country_Macro_Snapshot'

    observables = _extract_market_observables({source_key: markdown}, {}, '2026-10-04')
    assert len(observables) == 1
    observable = observables[0]
    assert observable.observed_at == '2026-10-02'
    assert observable.is_valid
    assert observable.metadata['prev'] == 100.0
    # Do not read percent change or digits in description as the moving average.
    if snapshot_kind != 'country':
        assert 'ma' not in observable.metadata


def test_a_future_without_five_days_on_a_holiday_is_read_from_the_month(monkeypatch):
    month = pd.DataFrame({'Close': [76.36, 80.87]}, index=pd.to_datetime(['2026-12-30', '2026-12-31']))
    ticker = Mock()
    ticker.history.side_effect = lambda period, **_: month if period == '1mo' else pd.DataFrame()
    monkeypatch.setattr(ingest.yf, 'Ticker', lambda symbol: ticker)
    assert ingest._fetch_price_once('CL=F') == (80.87, 76.36, '2026-12-31')


def test_empty_market_history_never_fabricates_observation_date(monkeypatch):
    ticker = Mock()
    ticker.history.return_value = pd.DataFrame()
    monkeypatch.setattr(ingest.yf, 'Ticker', lambda symbol: ticker)
    assert ingest._fetch_price_once('^VIX') == (None, None, None)


@pytest.mark.parametrize('symbol,unit', [('HYG', 'USD'), ('LQD', 'USD'), ('DX-Y.NYB', 'pts'), ('NG=F', 'USD/MMBtu')])
def test_market_provider_and_units_remain_correct(symbol, unit):
    indicator = f'Market (`{symbol}`)'
    assert _infer_provider(indicator, 'Global_Macro_Snapshot') == 'Yahoo'
    assert _infer_unit('100', indicator) == unit


def test_quarterly_fred_period_start_is_not_mistaken_for_release_age():
    observable = MarketObservable(observable_id='gdp', asset_bucket='equities', region='United States',
        indicator='Real GDP (`GDPC1`)', value='2.3', unit='% YoY', observed_at='2026-04-01', source_file='FRED')
    result = _apply_validity(observable, '2026-10-04')
    assert result.is_valid
    assert result.observed_at == '2026-04-01'
    assert result.metadata['freshness_basis'] == 'quarter_end'


def test_fred_jobless_claims_use_persons_unit_and_preserve_numeric_scale(monkeypatch):
    from schemas.macro_schemas import _has_hard_data_numbers
    from tools.macro.dashboard import _numeric_value
    from tools.macro.ticker_config import FRED_SERIES_SPECS

    for sid in ('ICSA', 'CCSA'):
        spec = FRED_SERIES_SPECS[sid]
        assert spec.raw_unit == 'Number'
        assert spec.display_unit == 'persons'
        assert '(K/' not in spec.name
        assert 'K' != spec.display_unit

    class FakeFred:
        def __init__(self, api_key: str):
            self.api_key = api_key

        def get_series(self, series_id: str, **kwargs):
            dates = pd.to_datetime(['2026-11-21', '2026-11-28'])
            if series_id == 'ICSA':
                return pd.Series([189000.0, 181000.0], index=dates)
            if series_id == 'CCSA':
                return pd.Series([1697000.0, 1730000.0], index=dates)
            return pd.Series(dtype=float)

    monkeypatch.setenv('FRED_API_KEY', 'test-key')
    monkeypatch.setenv('ALLOW_MOCK_MACRO_INGEST', 'false')
    monkeypatch.setattr(ingest, 'Fred', FakeFred)
    monkeypatch.setattr(ingest, '_FRED_SERIES', {
        'ICSA': (FRED_SERIES_SPECS['ICSA'].name, FRED_SERIES_SPECS['ICSA'].description),
        'CCSA': (FRED_SERIES_SPECS['CCSA'].name, FRED_SERIES_SPECS['CCSA'].description),
    })
    monkeypatch.setattr(ingest, '_US_GROUPS', [('Growth', ['ICSA', 'CCSA'])])
    monkeypatch.setattr(ingest, '_THAI_INDICATORS', {})
    monkeypatch.setattr(ingest, '_THAI_GROUPS', [])
    monkeypatch.setattr(ingest, '_EURO_GROUPS', [])
    monkeypatch.setattr(ingest, '_CHINA_GROUPS', [])
    monkeypatch.setattr(ingest, '_JAPAN_GROUPS', [])
    monkeypatch.setattr(ingest, '_INDIA_GROUPS', [])
    monkeypatch.setattr(ingest, '_LATAM_GROUPS', [])

    markdown = ingest.ingest_country_macro.invoke({})
    assert '181,000 persons' in markdown
    assert '1,730,000 persons' in markdown
    assert '181000.00 K' not in markdown
    assert '1730000.00 K' not in markdown

    observables = _extract_market_observables({'Country_Macro_Snapshot': markdown}, {}, '2026-12-04')
    by_sym = {
        ('ICSA' if 'icsa' in o.observable_id else 'CCSA'): o
        for o in observables
    }
    assert by_sym['ICSA'].unit == 'persons'
    assert by_sym['ICSA'].metadata['val'] == 181000.0
    assert by_sym['ICSA'].metadata['prev'] == 189000.0
    assert _numeric_value(by_sym['ICSA']) == 181000.0
    assert by_sym['CCSA'].unit == 'persons'
    assert by_sym['CCSA'].metadata['val'] == 1730000.0
    assert _numeric_value(by_sym['CCSA']) == 1730000.0
    assert _has_hard_data_numbers(['Initial Jobless Claims = 181,000 persons']) is True


def test_bis_policy_rate_replaces_fred_discount_rate(monkeypatch):
    """FRED INTDSRBRM193N is Brazil's IMF discount rate (~20%), not the Selic target."""
    from types import SimpleNamespace
    from tools.market.terminal_v2 import bootstrap

    class FakeFred:
        def __init__(self, api_key: str):
            self.api_key = api_key

        def get_series(self, series_id: str, **kwargs):
            dates = pd.to_datetime(['2026-09-01', '2026-10-01'])
            if series_id == 'INTDSRBRM193N':
                return pd.Series([20.61, 20.47], index=dates)
            return pd.Series(dtype=float)

    selic = SimpleNamespace(country='BR', rate_value=13.75, previous_rate=14.25,
                            effective_date='2026-11', is_stale=False)
    service = SimpleNamespace(get_global_policy_rates=lambda: SimpleNamespace(is_stale=False, rates=[selic]))
    monkeypatch.setattr(bootstrap, 'get_terminal_data_service', lambda: service)
    monkeypatch.setenv('FRED_API_KEY', 'test-key')
    monkeypatch.setenv('ALLOW_MOCK_MACRO_INGEST', 'false')
    monkeypatch.setattr(ingest, 'Fred', FakeFred)
    monkeypatch.setattr(ingest, '_FRED_SERIES', {'INTDSRBRM193N': ('Brazil Discount Rate (IMF, not Selic)', 'x')})
    monkeypatch.setattr(ingest, '_US_GROUPS', [])
    monkeypatch.setattr(ingest, '_THAI_INDICATORS', {})
    monkeypatch.setattr(ingest, '_THAI_GROUPS', [])
    monkeypatch.setattr(ingest, '_EURO_GROUPS', [])
    monkeypatch.setattr(ingest, '_CHINA_GROUPS', [])
    monkeypatch.setattr(ingest, '_JAPAN_GROUPS', [])
    monkeypatch.setattr(ingest, '_INDIA_GROUPS', [])
    monkeypatch.setattr(ingest, '_LATAM_GROUPS', [('Monetary', ['INTDSRBRM193N'])])

    markdown = ingest.ingest_country_macro.invoke({})
    assert 'Selic' in markdown
    assert '13.75' in markdown
    assert '20.47' not in markdown


def test_stale_bis_feed_keeps_fred_row_labelled_as_discount_rate():
    from tools.macro.ticker_config import FRED_SERIES_SPECS
    spec = FRED_SERIES_SPECS['INTDSRBRM193N']
    assert 'policy rate' not in spec.name.lower()
    assert 'discount' in spec.name.lower()


def test_us_sector_tool_answers_in_json_outside_a_report_run():
    assert json.loads(ingest.ingest_us_sectors.invoke({})) == {
        "status": "unavailable", "reason": "macro_run_binding_required",
    }
