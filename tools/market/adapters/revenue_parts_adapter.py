"""Reads where the revenue of a company comes from, and what becomes of it, in its latest yearly report at the SEC."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import date, timedelta
from decimal import Decimal
import logging
import re
import time
from typing import AbstractSet, Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from core.equity_analytics.income_flow import REVENUE as FLOW_REVENUE, IncomeFlow, Line, YearlyReport, income_flow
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
NO_LABELS = frozenset({"Total", "Other"})  # say nothing away from the lines around them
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


def flow_of(rows: Sequence[Mapping[str, Any]], trees: Sequence[Any], today: date) -> Optional[IncomeFlow]:
    """`rows` are the tagged figures of the whole company, `trees` say which of them add up to which."""
    ends = sorted({r["period_end"] for r in rows if 340 < _days(r["period_start"], r["period_end"]) < 380}, reverse=True)
    if not ends or today - date.fromisoformat(ends[0]) > OLDEST:
        return None
    end = ends[0]
    before = next((e for e in ends if 340 < _days(e, end) < 380), None)
    figures: Dict[str, Dict[str, Decimal]] = {end: {}, before or "": {}}
    labels: Dict[str, str] = {}
    # Some companies add a translation of their figures into dollars
    currencies = [r["currency"] for r in rows if r["period_end"] == end and r["currency"]]
    if not currencies:
        return None
    currency = max(sorted(set(currencies)), key=currencies.count)
    for r in rows:
        if r["period_end"] in figures and r["currency"] == currency and 340 < _days(r["period_start"], r["period_end"]) < 380:
            figures[r["period_end"]].setdefault(r["tag"], Decimal(str(r["value"])))
            labels.setdefault(r["tag"], _label(r["label"], r["tag"], NO_LABELS))

    def line(tree: Any, node_id: str, above: frozenset[str]) -> Line:
        node, tag = tree.all_nodes[node_id], _tag(node_id)
        parts = tuple(line(tree, c, above | {node_id}) for c in node.children if c in tree.all_nodes and c not in above)
        return Line(
            tag, labels.get(tag, ""), figures[end].get(tag), figures[before or ""].get(tag), -1 if (node.weight or 1) < 0 else 1, parts,
        )

    revenue = max((figures[end][tag] for tag in FLOW_REVENUE if tag in figures[end]), default=Decimal(0))
    owners = [
        Line(tag, labels.get(tag, ""), figures[end].get(tag), figures[before or ""].get(tag))
        for tag in ("NetIncomeLoss", "NetIncomeLossAttributableToNoncontrollingInterest")
    ]
    # One statement can hold several trees that are not joined, such as one for the earnings per share
    tops = [
        (tree, node_id) for tree in trees
        for node_id in tree.all_nodes.keys() - {c for node in tree.all_nodes.values() for c in node.children}
    ]
    return income_flow([line(tree, node_id, frozenset()) for tree, node_id in tops], revenue, currency, end, owners)


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _tag(node_id: str) -> str:
    """The trees write us-gaap_Revenues where the figures have us-gaap:Revenues."""
    return _bare(node_id.replace("_", ":", 1))


def _read_flow(symbol: str, report: Any, table: Any) -> Optional[IncomeFlow]:
    """The revenue parts are of use without it, so whatever goes wrong here stays here."""
    try:
        rows = [
            {
                "tag": _bare(row["concept"]), "label": row["label"], "value": row["numeric_value"], "currency": str(row["currency"] or ""),
                "period_start": str(row["period_start"])[:10], "period_end": str(row["period_end"])[:10],
            }
            for row in table.to_dict("records") if not (report.contexts[row["context_ref"]].dimensions or {})
        ]
        flow = flow_of(rows, list((report.calculation_trees or {}).values()), date.today())
    except Exception as exc:
        log.warning("[INCOME FLOW] | %s | not read: %s", symbol, type(exc).__name__)
        return None
    if flow is None:
        return None
    return flow if scan_untrusted_text(" ".join(i.label for s in flow.stages for i in s.items)).is_safe else None


def read_report(symbol: str) -> YearlyReport:
    """Runs in a process of its own. Raises whatever the reader raises."""
    if not EdgarSubclient().init_identity():
        raise RuntimeError("no SEC identity")
    from edgar import Company

    company = Company(symbol.replace(".", "-"))
    list_recent_filings_only(company)
    filing = company.get_filings(form=FORMS, amendments=False).latest(1)
    report = filing.xbrl() if filing is not None else None
    if report is None:
        return YearlyReport(*NOTHING)
    table = report.facts.query().to_dataframe()
    table = table[table["numeric_value"].notna() & table["period_start"].notna() & table["period_end"].notna()]
    flow = _read_flow(symbol, report, table)
    table = table[table["concept"].astype(str).map(_bare).isin(REVENUE)]
    rows = [
        {**row, "value": row["numeric_value"], "axes": dict(report.contexts[row["context_ref"]].dimensions or {})}
        for row in table.to_dict("records")
    ]
    facts, end = facts_of(rows, date.today())
    parts = revenue_parts(facts)
    shown = (parts, end) if parts and scan_untrusted_text(" ".join(parts)).is_safe else NOTHING
    return YearlyReport(*shown, flow, max((f.amount for f in facts if not f.about), default=None))


class RevenueParts:
    """Keeps an answer for a week, because the reports come once a year. A failure is not kept."""

    def __init__(
        self, read: Callable[[str], YearlyReport] = read_report, pool: Callable[[], Any] = lambda: ProcessPoolExecutor(AT_ONCE),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._pool = pool
        self._clock = clock
        self._kept: Dict[str, Tuple[float, YearlyReport]] = {}

    def of(self, symbols: Sequence[str]) -> Dict[str, Parts]:
        """Only where the revenue comes from, which is what the contestants of the arena see."""
        return {symbol: (found.parts, found.year_end) for symbol, found in self.reports(symbols).items()}

    def reports(self, symbols: Sequence[str]) -> Dict[str, YearlyReport]:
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
