from __future__ import annotations

from functools import lru_cache

from application.company_data.service import CompanyDataService
from core.company_data.models import Part


@lru_cache(maxsize=1)
def get_company_data() -> CompanyDataService:
    """One for the process, so its readers share what was fetched."""
    from tools.market.company_data.sec_source import SecCompanySource
    from tools.market.company_data.sqlite_store import SqliteCompanyStore
    from tools.market.company_data.yahoo_source import YahooCompanySource, has_the_newest_quarter

    sec = SecCompanySource()
    return CompanyDataService(
        YahooCompanySource(), SqliteCompanyStore(), others={Part.FILED: sec, Part.YEARS: sec},
        has_the_newest_quarter=has_the_newest_quarter,
    )
