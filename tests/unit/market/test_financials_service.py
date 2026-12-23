"""Unit tests for FinancialsService dependency injection and caching."""
import time
import pytest
from unittest.mock import MagicMock
from tools.market.financials.ports.cache_port import FinancialCachePort, CacheEntry
from tools.market.financials.ports.provider_port import FinancialStatementProviderPort
from tools.market.financials.domain.models import FinancialStatementsDTO
from tools.market.financials.domain.reporting_currency import CURRENCY_UNCHECKED_WARNING
from tools.market.financials.service import FinancialsService


def test_financials_service_cache_hit():
    mock_cache = MagicMock(spec=FinancialCachePort)
    mock_us_provider = MagicMock(spec=FinancialStatementProviderPort)
    mock_th_provider = MagicMock(spec=FinancialStatementProviderPort)

    dummy_dto = FinancialStatementsDTO(
        ticker="AAPL",
        provider_symbol="AAPL",
        company_name="Apple Inc.",
        currency="USD",
        market="US",
        data_status="ok",
    )
    mock_cache.get.return_value = CacheEntry(
        statements=dummy_dto,
        provider="edgartools",
        synced_at=time.time() - 60,
    )

    service = FinancialsService(
        cache_port=mock_cache,
        us_provider=mock_us_provider,
        th_provider=mock_th_provider,
    )

    result = service.get_financial_statements(ticker="AAPL", market="US", force_refresh=False)
    assert result.ticker == "AAPL"
    mock_cache.get.assert_called_once_with("US", "AAPL")
    mock_us_provider.fetch_statements.assert_not_called()


def test_financials_service_uses_injected_us_fallback_provider():
    """The application service must use a port, never construct a concrete fallback."""
    mock_cache = MagicMock(spec=FinancialCachePort)
    mock_cache.get.return_value = None
    primary = MagicMock(spec=FinancialStatementProviderPort)
    fallback = MagicMock(spec=FinancialStatementProviderPort)
    primary.fetch_statements.return_value = None
    fallback.fetch_statements.return_value = None

    service = FinancialsService(
        cache_port=mock_cache,
        us_provider=primary,
        us_fallback_provider=fallback,
    )

    result = service.get_financial_statements(ticker="USFALLBACK", market="US")

    primary.fetch_statements.assert_called_once_with("USFALLBACK", "USFALLBACK")
    fallback.fetch_statements.assert_called_once_with("USFALLBACK", "USFALLBACK")
    assert result.data_status == "empty"


def test_legacy_financials_entrypoint_uses_composition_root(monkeypatch):
    """Compatibility API must not instantiate an under-wired FinancialsService."""
    import tools.market.financials as financials

    expected = MagicMock()
    expected.get_financial_statements.return_value = "result"
    monkeypatch.setattr(
        "tools.market.financials.bootstrap.build_default_financials_service",
        lambda: expected,
    )

    result = financials.get_financial_statements("AAPL", provider_symbol="AAPL-US")

    assert result == "result"
    expected.get_financial_statements.assert_called_once_with(
        ticker="AAPL",
        market="US",
        provider_symbol="AAPL-US",
        force_refresh=False,
    )


@pytest.mark.parametrize(("answer", "fetches"), [(False, 0), (True, 1), (None, 1), (OSError("down"), 1)])
def test_expired_statements_are_fetched_again_only_when_sec_may_have_something_new(answer, fetches):
    from tools.market.financials.adapters.in_memory_cache_adapter import InMemoryCacheAdapter

    symbol = f"RENEW{type(answer).__name__}{answer}".upper()
    old = FinancialStatementsDTO(ticker=symbol, provider_symbol=symbol, currency="USD", market="US", data_status="ok")
    synced = time.time() - 2 * 86400
    cache = InMemoryCacheAdapter()
    cache.save("US", symbol, CacheEntry(statements=old, provider="edgartools", synced_at=synced))
    provider = MagicMock(spec=FinancialStatementProviderPort)
    provider.has_new_filings.side_effect = [answer]
    provider.fetch_statements.return_value = None
    service = FinancialsService(cache_port=cache, us_provider=provider)

    assert service.get_financial_statements(symbol, "US").ticker == symbol
    assert provider.fetch_statements.call_count == fetches
    assert (cache.get("US", symbol).synced_at > synced) is (fetches == 0)
    if fetches == 0:  # renewed: the next view asks nobody
        service.get_financial_statements(symbol, "US")
        provider.has_new_filings.assert_called_once()


def test_statements_saved_without_a_split_check_are_not_renewed():
    from tools.market.financials.adapters.in_memory_cache_adapter import InMemoryCacheAdapter
    from tools.market.financials.domain.stock_splits import SPLITS_UNCHECKED_WARNING

    old = FinancialStatementsDTO(
        ticker="NOSPLIT", provider_symbol="NOSPLIT", currency="USD", market="US", data_status="ok",
        warnings=[SPLITS_UNCHECKED_WARNING],
    )
    cache = InMemoryCacheAdapter()
    cache.save("US", "NOSPLIT", CacheEntry(statements=old, provider="edgartools", synced_at=time.time() - 2 * 86400))
    provider = MagicMock(spec=FinancialStatementProviderPort)
    provider.has_new_filings.return_value = False
    provider.fetch_statements.return_value = None

    FinancialsService(cache_port=cache, us_provider=provider).get_financial_statements("NOSPLIT", "US")
    provider.fetch_statements.assert_called_once()


@pytest.mark.parametrize(("warnings", "fetches"), [([], 0), ([CURRENCY_UNCHECKED_WARNING], 1)])
def test_thai_statements_with_an_unconfirmed_currency_are_fetched_again_sooner(warnings, fetches):
    cache = MagicMock(spec=FinancialCachePort)
    dto = FinancialStatementsDTO(
        ticker="CCYTEST", provider_symbol="CCYTEST.BK", currency="THB", market="TH", data_status="ok", warnings=warnings,
    )
    cache.get.return_value = CacheEntry(statements=dto, provider="yfinance", synced_at=time.time() - 2 * 3600)
    provider = MagicMock(spec=FinancialStatementProviderPort)
    provider.fetch_statements.return_value = None
    FinancialsService(cache_port=cache, th_provider=provider).get_financial_statements(
        ticker="CCYTEST", market="TH", provider_symbol="CCYTEST.BK",
    )
    assert provider.fetch_statements.call_count == fetches
