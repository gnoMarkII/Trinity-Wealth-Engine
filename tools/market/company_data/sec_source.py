"""Asks the SEC what a company filed and keeps only the lines that the last four quarters are worked out from,
and those that show a one-off gain in them."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Sequence

from core.company_data import filed_accounts, one_off
from core.company_data.filed_accounts import Filed
from core.company_data.models import Fetched, Part
from core.equity_analytics.advantage import YearOfAccounts
from core.equity_analytics.filed_facts import read_amounts

TAGS = tuple(sorted({*filed_accounts.TAGS, *one_off.TAGS}))
CURRENCY = "USD"  # companies that file every quarter at the SEC do so in dollars, with a few exceptions
KEPT = timedelta(days=1200)  # the newest quarters, the year before them, and the same of the year before that


class SecCompanySource:
    """Implements CompanySourcePort."""

    name = "sec"

    def fetch(self, symbol: str, part: Part) -> Fetched:
        from tools.market.adapters.yearly_accounts_adapter import YearlyAccounts, download_facts

        if part is Part.YEARS:
            return Fetched({"margins_pct": yearly_margins(YearlyAccounts(download_facts).of(symbol))}, is_whole=True)
        # A fund or a company that files no figures has none, which is an answer too
        return Fetched(only_what_is_used(download_facts(symbol).get("us-gaap", {})), is_whole=True)


def yearly_margins(years: Sequence[YearOfAccounts]) -> List[str]:
    """Operating profit in percent of the revenue, oldest first."""
    return [
        str((year.operating_profit / year.revenue * 100).quantize(Decimal("0.01")))
        for year in years if year.revenue and year.revenue > 0 and year.operating_profit is not None
    ]


def only_what_is_used(facts: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """The whole answer is several megabytes, this is some ten kilobytes."""
    entries: Dict[str, List[Mapping[str, Any]]] = {
        tag: [entry for _, entry in read_amounts(facts, tag, CURRENCY) if entry.get("start")] for tag in TAGS
    }
    newest = max((entry["end"] for found in entries.values() for entry in found), default=None)
    if newest is None:
        return {"amounts": {}}
    oldest = (date.fromisoformat(newest) - KEPT).isoformat()
    amounts = {
        tag: [{name: entry.get(name) for name in ("start", "end", "val", "filed", "accn")} for entry in found if entry["end"] >= oldest]
        for tag, found in entries.items()
    }
    return {"amounts": {tag: found for tag, found in amounts.items() if found}}


def filed_amounts(content: Mapping[str, Any]) -> Filed:
    facts = {tag: {"units": {CURRENCY: found}} for tag, found in content["amounts"].items()}
    return {tag: [amount for amount, _ in read_amounts(facts, tag, CURRENCY)] for tag in facts}
