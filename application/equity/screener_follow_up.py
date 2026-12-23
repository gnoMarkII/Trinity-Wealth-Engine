"""What to look at after a stock was found: portfolio fit, the filed accounts, and changes since it was picked."""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Optional, Sequence

from application.equity.ports import FinancialsQueryPort
from application.equity.screener_ports import PortfolioFitPort, WatchlistItemsPort
from application.equity.screener_service import OUTSIDE_UNIVERSE, EquityScreenerService
from core.equity_screener.accounts_check import PeriodFigures, compare_year, latest_quarter, newer_year
from core.equity_screener.tracking import change_since, newest_baseline
from core.opportunity_finder.models import ListedStock, PortfolioFit

MAX_STOCKS = 50
SEC_PROVIDER = "edgartools"


class AccountsUnavailableError(RuntimeError):
    """The accounts could not be fetched now; asking again later may work."""


def _amount(value: Optional[float]) -> Optional[Decimal]:
    return None if value is None else Decimal(str(value))


def _periods(points: Iterable[Any]) -> List[PeriodFigures]:
    return [PeriodFigures(date.fromisoformat(p.date), _amount(p.revenue), _amount(p.net_income)) for p in points if p.date]


class ScreenerFollowUpService:
    def __init__(
        self,
        screener: EquityScreenerService,
        portfolios: PortfolioFitPort,
        watchlists: WatchlistItemsPort,
        accounts: FinancialsQueryPort,
    ) -> None:
        self._screener = screener
        self._portfolios = portfolios
        self._watchlists = watchlists
        self._accounts = accounts

    def portfolio_fit(self, symbols: Sequence[str], portfolio_id: str = "default") -> PortfolioFit:
        """Names and sectors come from the ranking, so a caller cannot get a stock past a rule by renaming it."""
        wanted = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
        if not 1 <= len(wanted) <= MAX_STOCKS:
            raise ValueError(f"between 1 and {MAX_STOCKS} symbols are needed")
        found = self._screener.find(wanted)
        return self._portfolios.evaluate_listed(
            [ListedStock(s, found[s]["name"], found[s]["sector"]) for s in wanted if s in found], portfolio_id=portfolio_id
        )

    def fund_held_ranking(
        self, recipe: str, sector: Optional[str] = None, limit: int = MAX_STOCKS, portfolio_id: str = "default"
    ) -> Dict[str, Any]:
        """The ranking reduced to stocks the portfolio's funds hold, plus the ones it does not rank and why."""
        listed = [ListedStock(s["symbol"], s["name"], s["sector"]) for s in self._screener.stocks()]
        if not listed:
            return self._screener.get_ranking(recipe, sector=sector, limit=limit)
        held = self._portfolios.fund_held(listed, portfolio_id=portfolio_id)
        ranking = self._screener.get_ranking(recipe, sector=sector, limit=limit, only=held.listed)
        left_out = [(held.listed[row["symbol"]], row["reason"]) for row in ranking["left_out"]]
        left_out += [(stock, OUTSIDE_UNIVERSE) for stock in held.others]
        return {
            **ranking,
            "has_funds": held.has_funds,
            "funds_read_pct": held.funds_read_pct,
            "fund_holdings_known_pct": held.fund_holdings_known_pct,
            "left_out": [{**asdict(stock), "reason": reason} for stock, reason in left_out],
        }

    def watchlist_changes(self, portfolio_id: str = "default") -> Dict[str, Any]:
        """State of every watchlist stock that was picked from a ranking; others have nothing to compare with."""
        items = self._watchlists.load_watchlist(portfolio_id=portfolio_id).items
        picked = {i.symbol: b for i in items if (b := newest_baseline(i.source_refs or [])) is not None}
        if not picked:
            return {"status": "ready", "stocks": []}
        snapshot = self._screener.current()
        if snapshot is None:
            return {"status": "building", "stocks": []}
        found = self._screener.find(picked)
        changes = {s: change_since(b, found.get(s), snapshot["recipe_version"]) for s, b in picked.items()}
        return {
            "status": "ready",
            "as_of": snapshot["as_of"],
            "refreshing": self._screener.refreshing,
            "stocks": [
                {
                    "symbol": symbol,
                    "status": c.status,
                    "needs_attention": c.needs_attention,
                    "recipe": c.baseline.recipe,
                    "picked_on": c.baseline.as_of,
                    "picked_rank": c.baseline.rank,
                    "rank": c.rank,
                    "reason": c.reason,
                    "new_warnings": c.new_warnings,
                }
                for symbol, c in changes.items()
            ],
        }

    def check_accounts(self, symbol: str) -> Dict[str, Any]:
        """Compare the year behind the rank with the SEC filing. Slow the first time a company is asked for."""
        stock = self._screener.find([symbol]).get(symbol)
        if stock is None:
            raise LookupError(f"{symbol} is not in the current ranking")
        statements = self._accounts.get_financial_statements(ticker=symbol, market="US", provider_symbol=symbol)
        if statements.data_status == "empty":
            raise AccountsUnavailableError("accounts are temporarily unavailable")
        answer: Dict[str, Any] = {
            "symbol": symbol,
            "status": "not_comparable",
            "fiscal_end": stock["fiscal_end"],
            "used_source": stock["fundamentals_source"],
            "is_financial": stock["is_financial"],
            "figures": [],
        }
        # The provider falls back to Yahoo for companies SEC has no statements of, which would only repeat our source.
        if statements.provider != SEC_PROVIDER:
            return {**answer, "status": "no_sec_data"}
        filed, quarters = _periods(statements.summary_chart_annual), _periods(statements.summary_chart_quarterly)
        if stock["is_financial"]:
            # Banks and insurers file income under several headings and the statements pick one of them.
            filed, quarters = ([replace(p, revenue=None) for p in periods] for periods in (filed, quarters))
        quarter = latest_quarter(quarters)
        same_currency = stock["reporting_currency"] in (None, statements.currency)
        if quarter and same_currency:
            answer["latest_quarter"] = asdict(quarter)
        if stock["fiscal_end"] is None:
            return answer
        used = PeriodFigures(
            date.fromisoformat(stock["fiscal_end"]), _amount(stock.get("latest_revenue")), _amount(stock.get("latest_net_income"))
        )
        answer["newer_fiscal_end"] = newer_year(used.end, filed)
        figures = compare_year(used, filed)
        compared = [f for f in figures if f.matches is not None]
        if not same_currency:
            # The statements are always labelled USD. Equal amounts prove the label wrong; others prove nothing.
            if not compared or not all(f.matches for f in compared):
                return answer
            answer["latest_quarter"] = asdict(quarter) if quarter else None
        if compared:
            answer["status"] = "matches" if all(f.matches for f in compared) else "differs"
        answer["figures"] = [asdict(f) for f in figures]
        return answer
