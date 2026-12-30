from __future__ import annotations

from functools import lru_cache

from application.company_data.service import CompanyDataService


@lru_cache(maxsize=1)
def get_company_data() -> CompanyDataService:
    """One for the process, so its readers share what was fetched."""
    from tools.market.company_data.sqlite_store import SqliteCompanyStore
    from tools.market.company_data.yahoo_source import YahooCompanySource

    return CompanyDataService(YahooCompanySource(), SqliteCompanyStore())
