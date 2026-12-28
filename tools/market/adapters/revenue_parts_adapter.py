"""Reads where the revenue of a company comes from in its latest yearly report at the SEC."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import date, timedelta
from decimal import Decimal
import logging
import re
import time
from typing import AbstractSet, Any, Callable, Dict, List, Mapping, Sequence, Set, Tuple

from core.equity_analytics.revenue_parts import RevenueFact, revenue_parts
from core.data_health import Outcome, report
from core.equity_analytics.canary_guard import scan_untrusted_text
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient, list_recent_filings_only

log = logging.getLogger(__name__)

FORMS = ["10-K", "20-F", "40-F"]
REVENUE = frozenset({
    "Revenues", "Revenue", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenueFromContractsWithCustomers", "RevenuesNetOfInterestExpense",
})
KIND_OF_AXIS = {
    "StatementBusinessSegmentsAxis": "segment", "SegmentsAxis": "segment",
    "ProductOrServiceAxis": "product", "ProductsAndServicesAxis": "product",
    "StatementGeographicalAxis": "place", "GeographicalAreasAxis": "place",
}
OLDEST = timedelta(days=550)  # since the end of the year reported on
LABEL_LENGTH = 60
AT_ONCE = 3  # processes; reading is computation, so threads would not help
WAIT_SECONDS = 180
KEPT_SECONDS = 7 * 24 * 3600

Parts = Tuple[Mapping[str, Decimal], str]  # percent by name, and the end of the year
NOTHING: Parts = ({}, "")


def _bare(name: Any) -> str:
    return str(name).split(":")[-1]


def _label(raw: Any, member: str, not_a_name: AbstractSet[str]) -> str:
    if member == "US":
        return "United States"  # some reports label it by its use elsewhere, such as in the taxes
    label = re.sub(r"\s*\[Member\]|\s+Segment$", "", str(raw or ""), flags=re.IGNORECASE).strip()
    if not label or str(raw) in not_a_name:
        # Without a label of its own the tag is taken apart
        label = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub(r"(Segment)?Member$", "", member))
    return " ".join(label.replace(".", "").split())[:LABEL_LENGTH]


def facts_of(rows: Sequence[Mapping[str, Any]], today: date) -> Tuple[List[RevenueFact], str]:
    """`rows` are tagged figures with their `axes`. Only the latest full year counts."""
    years = [
        r for r in rows
        if 340 < (date.fromisoformat(str(r["period_end"])[:10]) - date.fromisoformat(str(r["period_start"])[:10])).days < 380
    ]
    end = max((str(r["period_end"])[:10] for r in years), default="")
    if not end or today - date.fromisoformat(end) > OLDEST:
        return [], ""
    latest = [r for r in years if str(r["period_end"])[:10] == end]
    usable: List[Tuple[Dict[str, str], str, Mapping[str, Any]]] = []  # what it is about, whom the label names, the figure
    for r in latest:
        axes = {_bare(k): _bare(v) for k, v in r["axes"].items()}
        if axes.get("ConsolidationItemsAxis") == "OperatingSegmentsMember":
            del axes["ConsolidationItemsAxis"]
        about = {KIND_OF_AXIS[a]: member for a, member in axes.items() if a in KIND_OF_AXIS}
        if len(about) == len(axes):
            usable.append((about, about.get("product") or next(iter(about.values()), ""), r))
    # A label of the whole company, or one that several members share, says nothing about this one
    named: Dict[str, Set[str]] = {}
    for about, member, r in usable:
        named.setdefault(str(r["label"]), set()).add(member)
    no_name = {label for label, members in named.items() if len(members) > 1 or "" in members}
    found = []
    for about, member, r in usable:
        digits = str(r.get("decimals"))
        unit = Decimal(10) ** -int(digits) if re.fullmatch(r"-\d+", digits) else Decimal(1)
        found.append(RevenueFact(about, _label(r["label"], member, no_name) if about else "", Decimal(str(r["value"])), unit))
    return found, end


def read_parts(symbol: str) -> Parts:
    """Runs in a process of its own. Raises whatever the reader raises."""
    if not EdgarSubclient().init_identity():
        raise RuntimeError("no SEC identity")
    from edgar import Company

    company = Company(symbol.replace(".", "-"))
    list_recent_filings_only(company)
    filing = company.get_filings(form=FORMS, amendments=False).latest(1)
    report = filing.xbrl() if filing is not None else None
    if report is None:
        return NOTHING
    table = report.facts.query().to_dataframe()
    table = table[
        table["concept"].astype(str).map(_bare).isin(REVENUE) & table["numeric_value"].notna()
        & table["period_start"].notna() & table["period_end"].notna()
    ]
    rows = [
        {**row, "value": row["numeric_value"], "axes": dict(report.contexts[row["context_ref"]].dimensions or {})}
        for row in table.to_dict("records")
    ]
    facts, end = facts_of(rows, date.today())
    parts = revenue_parts(facts)
    return (parts, end) if parts and scan_untrusted_text(" ".join(parts)).is_safe else NOTHING


class RevenueParts:
    """Keeps an answer for a week, because the reports come once a year. A failure is not kept."""

    def __init__(
        self, read: Callable[[str], Parts] = read_parts, pool: Callable[[], Any] = lambda: ProcessPoolExecutor(AT_ONCE),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._pool = pool
        self._clock = clock
        self._kept: Dict[str, Tuple[float, Parts]] = {}

    def of(self, symbols: Sequence[str]) -> Dict[str, Parts]:
        """What could be read in time. The rest is left out."""
        now = self._clock()
        found = {s: self._kept[s][1] for s in symbols if s in self._kept and now - self._kept[s][0] < KEPT_SECONDS}
        todo = [s for s in symbols if s not in found]
        if not todo:
            return found
        # Starting a process takes longer than reading one report
        pool = self._pool() if len(todo) > 1 else ThreadPoolExecutor(1, thread_name_prefix="revenue-parts")
        try:
            running = {pool.submit(self._read, s): s for s in todo}
            done, late = wait(running, timeout=WAIT_SECONDS)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        for future in done:
            symbol, failure = running[future], future.exception()
            if failure is not None:
                log.warning("[REVENUE PARTS] | %s | not read: %s", symbol, type(failure).__name__)
                report("equity.revenue_parts", Outcome.FAILED, symbol, type(failure).__name__)
                continue
            found[symbol] = future.result()
            self._kept[symbol] = (now, found[symbol])
            report("equity.revenue_parts", Outcome.OK, symbol)
        for future in late:
            report("equity.revenue_parts", Outcome.FAILED, running[future], "timeout")
        if late:
            log.warning("[REVENUE PARTS] | %s | took too long", ", ".join(running[f] for f in late))
        return found
