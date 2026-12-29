"""What a company does, where its revenue comes from, what becomes of it and how well it did over the years, kept so
that a page opens at once."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from decimal import Decimal
import hashlib
import logging
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from application.equity.ports import AssetResolverPort
from application.equity.validation import validate_ticker
from core.equity_analytics.advantage import HIGH, YearOfAccounts, advantage
from core.equity_analytics.income_flow import YearlyReport, margin_pct
from core.equity_analytics.revenue_parts import REST
from core.portfolio.security_identity import resolve_market

log = logging.getLogger(__name__)

KEPT = timedelta(days=7)
SPLIT_GAP = Decimal("0.01")  # of revenue, between the total and what the company splits
TRY_AGAIN = timedelta(minutes=10)  # when a source did not answer


class CompanyProfileSourcePort(Protocol):
    def business(self, provider_symbol: str) -> Tuple[str, str]:
        """Industry and the company's own description. Raises when the source does not answer."""

    def report(self, symbol: str) -> YearlyReport:
        """Raises when the source does not answer."""

    def accounts(self, symbol: str) -> Sequence[YearOfAccounts]:
        """Of all years that are known. Raises when the source does not answer."""

    def in_thai(self, business: str) -> str:
        """A short summary, empty when it cannot be trusted. Raises when the model does not answer."""

    def opinion(self, business: str) -> Tuple[List[str], str]:
        """Where an advantage may come from, and why; both empty when it is unclear. Raises when the model does not answer."""


class CompanyProfileStorePort(Protocol):
    def load(self, symbol: str) -> Optional[Dict[str, Any]]: ...

    def save(self, symbol: str, profile: Mapping[str, Any]) -> None: ...


def _parts(shares: Mapping[str, Decimal]) -> List[Dict[str, Any]]:
    found = []
    for name, share in shares.items():
        kind, _, part = name.partition("_pct.")
        found.append({"kind": kind, "name": None if part == REST else part, "percent": str(share)})
    return found


def _flow(report: YearlyReport) -> Optional[Dict[str, Any]]:
    flow = report.flow
    if flow is None:
        return None

    def text(value: Optional[Decimal]) -> Optional[str]:
        return None if value is None else str(value)

    return {
        "currency": flow.currency, "year_end": flow.year_end, "revenue": str(flow.revenue), "revenue_change_pct": text(flow.revenue_change_pct),
        "split_fits": report.parts_of is not None and abs(report.parts_of - flow.revenue) <= flow.revenue * SPLIT_GAP,
        "stages": [
            {
                "kind": stage.kind, "amount": str(stage.amount), "change_pct": text(stage.change_pct),
                "items": [{"kind": i.kind, "label": i.label, "amount": str(i.amount), "change_pct": text(i.change_pct)} for i in stage.items],
            }
            for stage in flow.stages
        ],
    }


def _advantage(accounts: Sequence[YearOfAccounts], today: date) -> Optional[Dict[str, Any]]:
    """Nothing for a company without any accounts, such as a fund."""
    if not accounts:
        return None
    found = advantage(accounts, today)
    margins = found.middle_and_lowest_margin()
    return {
        "level": found.level, "high_pct": str(HIGH), "high_years": found.high_years, "is_falling": found.is_falling,
        "high_years_without_goodwill": found.high_years_without_goodwill, "is_estimate": found.is_estimate,
        "years": [{"end": y.end.isoformat(), "fiscal_year": y.fiscal_year, "return_pct": str(y.return_pct)} for y in found.years],
        "margin_middle_pct": str(margins[0]) if margins else None, "margin_lowest_pct": str(margins[1]) if margins else None,
    }


def _has_all_parts(kept: Mapping[str, Any]) -> bool:
    """False for a profile kept before one of the parts existed, which has to be read again."""
    if not {"income_flow", "advantage", "opinion"} <= kept.keys():
        return False
    return kept["advantage"] is None or {"high_years_without_goodwill", "is_estimate"} <= kept["advantage"].keys()


def _with_margins(flow: Mapping[str, Any]) -> Dict[str, Any]:
    """Worked out on the way out, so profiles already kept have them too."""
    revenue = Decimal(flow["revenue"])
    return {**flow, "stages": [{**s, "margin_pct": str(margin_pct(Decimal(s["amount"]), revenue))} for s in flow["stages"]]}


class CompanyProfileService:
    def __init__(
        self, resolver: AssetResolverPort, source: CompanyProfileSourcePort, store: CompanyProfileStorePort,
        clock: Callable[[], datetime], sector_rank: Callable[[str], Optional[float]] = lambda symbol: None,
    ) -> None:
        """`sector_rank` is the percent of its sector that a stock beats in profit on its assets, where that is known."""
        self._resolver = resolver
        self._source = source
        self._store = store
        self._clock = clock
        self._sector_rank = sector_rank
        self._guard = threading.Lock()
        self._locks: Dict[str, threading.Lock] = {}

    def get(self, ticker: str) -> Dict[str, Any]:
        """Raises ValueError for a ticker that cannot be one."""
        clean = validate_ticker(ticker)
        resolved = self._resolver.resolve(clean)
        symbol = str(getattr(resolved, "provider_symbol", None) or clean).upper()
        validate_ticker(symbol)
        market = resolve_market(symbol, getattr(resolved, "market", None)) or "US"
        with self._guard:
            lock = self._locks.setdefault(symbol, threading.Lock())
        # A page opened twice asks the sources once
        with lock:
            kept = self._store.load(symbol)
            if kept is None or not _has_all_parts(kept) or datetime.fromisoformat(kept["ask_again_at"]) <= self._clock():
                kept = self._ask(symbol, market, kept or {})
                self._store.save(symbol, kept)
        flow, past = kept["income_flow"], kept["advantage"]
        return {
            **kept, "ticker": clean, "income_flow": flow and _with_margins(flow),
            "advantage": past and {**past, "sector_percentile": self._sector_rank(symbol), "opinion": kept["opinion"]},
        }

    def _ask(self, symbol: str, market: str, before: Mapping[str, Any]) -> Dict[str, Any]:
        """What a source does not answer stays as it was."""
        if before and not _has_all_parts(before):
            before = {**before, "advantage": None}  # may be of an older form
        found: Dict[str, Any] = {
            "industry": "", "business": "", "summary_th": "", "summary_of": "", "revenue_year": "", "revenue_parts": [], "income_flow": None,
            "advantage": None, "opinion": None, **before,
        }
        missing: List[str] = []
        with ThreadPoolExecutor(2, thread_name_prefix="company-reports") as pool:
            # Only companies that report to the SEC say this in a form that can be read
            report = pool.submit(self._source.report, symbol) if market == "US" else None
            accounts = pool.submit(self._source.accounts, symbol) if market == "US" else None
            try:
                found["industry"], found["business"] = self._source.business(symbol)
                found.update(self._summary(found, missing))
            except Exception as exc:
                log.warning("[COMPANY PROFILE] | %s | business not read: %s", symbol, type(exc).__name__)
                missing.append("business")
            if report is not None:
                try:
                    told = report.result()
                    found.update(revenue_year=told.year_end, revenue_parts=_parts(told.parts), income_flow=_flow(told))
                except Exception as exc:
                    log.warning("[COMPANY PROFILE] | %s | revenue not read: %s", symbol, type(exc).__name__)
                    missing.append("revenue")
            if accounts is not None:
                try:
                    found["advantage"] = _advantage(accounts.result(), self._clock().date())
                except Exception as exc:
                    log.warning("[COMPANY PROFILE] | %s | accounts not read: %s", symbol, type(exc).__name__)
                    missing.append("advantage")
        found["opinion"] = self._opinion(found, missing)
        now = self._clock()
        return {**found, "missing": missing, "checked_at": now.isoformat(), "ask_again_at": (now + (TRY_AGAIN if missing else KEPT)).isoformat()}

    def _opinion(self, found: Mapping[str, Any], missing: List[str]) -> Optional[Dict[str, Any]]:
        """Asked for once a year, and only for a company with a level to set it against."""
        past, before = found["advantage"], found["opinion"]
        if not past or past["level"] in ("few_years", "no_measure") or not found["business"]:
            return None
        year_end = past["years"][-1]["end"]
        if before and before["of"] == year_end:
            return before
        try:
            origins, reason = self._source.opinion(str(found["business"]))
        except Exception as exc:
            log.warning("[COMPANY PROFILE] | no opinion: %s", type(exc).__name__)
            missing.append("opinion")
            return before
        return {"of": year_end, "origins": origins, "reason_th": reason}

    def _summary(self, found: Mapping[str, Any], missing: List[str]) -> Dict[str, str]:
        """Written once for each text of the company."""
        text = str(found["business"])
        mark = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""
        if mark == found["summary_of"] and (found["summary_th"] or not text):
            return {}
        try:
            return {"summary_th": self._source.in_thai(text) if text else "", "summary_of": mark}
        except Exception as exc:
            log.warning("[COMPANY PROFILE] | no summary: %s", type(exc).__name__)
            missing.append("summary")
            return {"summary_th": "", "summary_of": ""}
