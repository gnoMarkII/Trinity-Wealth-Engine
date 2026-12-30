"""The only place that asks Yahoo for a company's profile and statements."""
from __future__ import annotations

from datetime import date, datetime, timezone

import yfinance as yf

from core.company_data.four_quarters import SAME_END
from core.company_data.models import CompanyAnswer, Fetched, Part
from core.retry import with_retry
from tools.market.company_data.tables import pack
from tools.market.financials.adapters.yahoo_currency_source import fetch_currencies
from tools.market.yahoo_session import get_yahoo_session, is_whole_info, read_info

YEARLY = ("financials", "cashflow", "balance_sheet")
QUARTERLY = ("quarterly_financials", "quarterly_cashflow", "quarterly_balance_sheet")
TRAILING = ("ttm_income_stmt", "ttm_cashflow")


class YahooCompanySource:
    """Implements CompanySourcePort."""

    name = "yahoo"

    def fetch(self, symbol: str, part: Part) -> Fetched:
        if part is Part.PROFILE:
            info = with_retry(lambda: read_info(symbol))
            is_known = bool(info.get("quoteType"))
            return Fetched(info, is_whole=is_known and is_whole_info(info), is_known=is_known)
        return with_retry(lambda: self._trailing(symbol) if part is Part.TRAILING else self._statements(symbol))

    def _statements(self, symbol: str) -> Fetched:
        ticker = yf.Ticker(symbol, session=get_yahoo_session())
        tables = {name: getattr(ticker, name) for name in (*YEARLY, *QUARTERLY)}
        has_years = [tables[name] is not None and not tables[name].empty for name in YEARLY]
        currencies = fetch_currencies(symbol, timeout=3)
        return Fetched(
            {**{name: pack(table) for name, table in tables.items()}, "currencies": currencies},
            is_whole=currencies is not None and all(has_years),
            is_known=any(has_years),
        )

    def _trailing(self, symbol: str) -> Fetched:
        ticker = yf.Ticker(symbol, session=get_yahoo_session())
        # Many companies have no such total, so an empty table is an answer
        return Fetched({name: pack(getattr(ticker, name)) for name in TRAILING}, is_whole=True)


def has_the_newest_quarter(accounts: CompanyAnswer, profile: CompanyAnswer) -> bool:
    """Whether every table goes up to the last quarter, or the last year, that Yahoo's profile knows of."""
    names = {"mostRecentQuarter": QUARTERLY, "lastFiscalYearEnd": YEARLY} if accounts.part is Part.STATEMENTS else {"mostRecentQuarter": TRAILING}
    for field, tables in names.items():
        epoch = profile.content.get(field)
        if not epoch:
            return False
        last = datetime.fromtimestamp(epoch, timezone.utc).date()
        for name in tables:
            days = [date.fromisoformat(day[:10]) for day in (accounts.content[name] or {}).get("dates", ())]
            if not days or (last - max(days)).days > SAME_END:
                return False
    return True
