"""Reads where the revenue of a company comes from, and what becomes of it, in its latest yearly report at the SEC."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import date, timedelta
from decimal import Decimal
import logging
import re
import time
from typing import AbstractSet, Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from core.equity_analytics.income_flow import BANK_REVENUE, REVENUE as FLOW_REVENUE, TOTAL_REVENUE, IncomeFlow, Line, YearlyReport, income_flow
from core.equity_analytics.revenue_parts import RevenueFact, revenue_parts
from core.data_health import Outcome, report
from core.equity_analytics.canary_guard import scan_untrusted_text
from tools.market.financials.adapters.edgar_subclient import EdgarSubclient, list_recent_filings_only, sec_numbers

log = logging.getLogger(__name__)

FORMS = ["10-K", "20-F", "40-F"]
REVENUE = frozenset({
    "Revenues", "Revenue", "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenueFromContractsWithCustomers", "RevenuesNetOfInterestExpense",
    "RegulatedAndUnregulatedOperatingRevenue",
})
# The net profit under another name, when nothing was given up during the year
CONTINUING = "IncomeLossFromContinuingOperationsIncludingPortionAttributableToNoncontrollingInterest"
BEFORE_TAX, TAX = "ProfitLossBeforeTax", "IncomeTaxExpenseContinuingOperations"
KIND_OF_AXIS = {
    "StatementBusinessSegmentsAxis": "segment", "SegmentsAxis": "segment",
    "ProductOrServiceAxis": "product", "ProductsAndServicesAxis": "product",
    "StatementGeographicalAxis": "place", "GeographicalAreasAxis": "place",
}
MOST_ABOVE = Decimal("1.05")
SEGMENT_INTEREST = "InterestRevenueExpenseNet"  # the net interest of a bank's segments, under another name
OWN_BUSINESS = "OperatingSegmentsMember"  # on figures of the segments before sales among them are taken off
OLDEST = timedelta(days=550)  # since the end of the year reported on
LABEL_LENGTH = 60
AT_ONCE = 3  # processes; reading is computation, so threads would not help
WAIT_SECONDS = 180
OWN_NAME_ROLES = ("http://www.xbrl.org/2003/role/terseLabel", "http://www.xbrl.org/2003/role/label")
_THE_REST = re.compile(r"\bcorporate and other\b|\ball others?\b", re.IGNORECASE)
NO_LABELS = frozenset({"Total", "Other"})  # say nothing away from the lines around them
KEPT_SECONDS = 7 * 24 * 3600

Parts = Tuple[Mapping[str, Decimal], str]  # percent by name, and the end of the year
NOTHING: Parts = ({}, "")


def _bare(name: Any) -> str:
    return str(name).split(":")[-1]


def _label(raw: Any, member: str, not_a_name: AbstractSet[str], own_name: str = "") -> str:
    if member == "US":
        return "United States"  # some reports label it by its use elsewhere, such as in the taxes
    label = re.sub(r"\s*\[Member\]|\s+Segment$", "", str(raw or ""), flags=re.IGNORECASE).strip()
    # Now and then a report puts the name of the remainder on the tag of a real business
    is_of_the_rest = _THE_REST.search(label) and not re.search("Corporate|Other", member)
    if not label or str(raw) in not_a_name or is_of_the_rest:
        if own_name and not is_of_the_rest:
            return _label(own_name, member, frozenset())
        # Without a name anywhere the tag is taken apart
        label = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub(r"(Segment)?Member$", "", member))
    return " ".join(label.replace(".", "").split())[:LABEL_LENGTH]


def facts_of(rows: Sequence[Mapping[str, Any]], today: date) -> Tuple[List[RevenueFact], str]:
    """`rows` are tagged figures with their `axes`, and `names` of the members on them. Only the latest full year counts."""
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
        if axes.get("ConsolidationItemsAxis") == OWN_BUSINESS:
            del axes["ConsolidationItemsAxis"]
        about = {KIND_OF_AXIS[a]: member for a, member in axes.items() if a in KIND_OF_AXIS}
        if len(about) == len(axes):
            usable.append((about, about.get("product") or next(iter(about.values()), ""), r))
    # A label of the whole company, or one that several members share, says nothing about this one
    named: Dict[str, Set[str]] = {}
    for about, member, r in usable:
        named.setdefault(str(r["label"]), set()).add(member)
    no_name = {label for label, members in named.items() if len(members) > 1 or "" in members}
    own = {_bare(member): name for r in latest for member, name in r.get("names", {}).items()}
    shared = {name for name, times in Counter(own.values()).items() if times > 1} | no_name
    found = []
    for about, member, r in usable:
        digits = str(r.get("decimals"))
        unit = Decimal(10) ** -int(digits) if re.fullmatch(r"-\d+", digits) else Decimal(1)
        found.append(RevenueFact(about, _label(r["label"], member, no_name, "" if own.get(member) in shared else own.get(member, "")) if about else "", Decimal(str(r["value"])), unit))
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
        if tag == CONTINUING and tag in figures[end] and figures[end][tag] == figures[end].get("ProfitLoss"):
            tag = "ProfitLoss"
        parts = tuple(line(tree, c, above | {node_id}) for c in node.children if c in tree.all_nodes and c not in above)
        return Line(
            tag, labels.get(tag, ""), figures[end].get(tag), figures[before or ""].get(tag), -1 if (node.weight or 1) < 0 else 1, parts,
        )

    revenue = max((figures[end][tag] for tag in FLOW_REVENUE if tag in figures[end]), default=Decimal(0))
    own_profit = next((
        Line(tag, labels.get(tag, ""), figures[end][tag], figures[before or ""].get(tag))
        for tag in ("NetIncomeLoss", "ProfitLossAttributableToOwnersOfParent") if tag in figures[end]
    ), None)
    others = next((tag for tag in ("NetIncomeLossAttributableToNoncontrollingInterest", "ProfitLossAttributableToNoncontrollingInterests") if tag in figures[end]), None)
    if own_profit is None and others and "ProfitLoss" in figures[end]:
        years = [year["ProfitLoss"] - year[others] if {"ProfitLoss", others} <= year.keys() else None for year in (figures[end], figures[before or ""])]
        own_profit = Line("ProfitLossAttributableToOwnersOfParent", "", *years)
    # One statement can hold several trees that are not joined, such as one for the earnings per share
    tops = [
        (tree, node_id) for tree in trees
        for node_id in tree.all_nodes.keys() - {c for node in tree.all_nodes.values() for c in node.children}
    ]
    lines = [line(tree, node_id, frozenset()) for tree, node_id in tops]
    year, last = figures[end], figures[before or ""]
    if {"ProfitLoss", BEFORE_TAX, TAX} <= year.keys() and year["ProfitLoss"] == year[BEFORE_TAX] - year[TAX]:
        # Some trees end before the tax
        tax = Line(TAX, labels.get(TAX, ""), year[TAX], last.get(TAX), -1)
        lines += [Line("ProfitLoss", "", year["ProfitLoss"], last.get("ProfitLoss"), 1, (top, tax)) for top in lines if top.tag == BEFORE_TAX and top.parts]
    return income_flow(lines, revenue, currency, end, own_profit)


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


def _bank_revenue(report: Any, table: Any) -> List[RevenueFact]:
    """That of the whole company and of its segments, because many banks give only their fees the name of a revenue."""
    found: Dict[str, Dict[str, Dict[str, Decimal]]] = {}  # by last day and segment; "" is the whole company
    for row in table[table["concept"].astype(str).map(_bare).isin((*BANK_REVENUE, SEGMENT_INTEREST))].to_dict("records"):
        start, end = str(row["period_start"])[:10], str(row["period_end"])[:10]
        axes = {_bare(k): str(v) for k, v in (report.contexts[row["context_ref"]].dimensions or {}).items()}
        if _bare(axes.get("ConsolidationItemsAxis")) == OWN_BUSINESS:
            del axes["ConsolidationItemsAxis"]
        if 340 < _days(start, end) < 380 and all(KIND_OF_AXIS.get(a) == "segment" for a in axes) and len(axes) < 2:
            of_one = found.setdefault(end, {}).setdefault(next(iter(axes.values()), ""), {})
            tag = _bare(row["concept"])
            of_one[BANK_REVENUE[0] if tag == SEGMENT_INTEREST else tag] = Decimal(str(row["numeric_value"]))
    latest = {member: sum(of_one.values(), Decimal(0)) for member, of_one in found[max(found)].items() if len(of_one) == len(BANK_REVENUE)} if found else {}
    if "" not in latest:
        return []
    whole = latest.pop("")
    # What the treasury costs is often a negative segment. A small one is spread over the others, so that shares end at 100
    earned = sum((amount for amount in latest.values() if amount > 0), Decimal(0))
    scale = whole / earned if whole < earned <= whole * MOST_ABOVE else Decimal(1)
    return [RevenueFact({}, "", whole), *(
        RevenueFact({"segment": _bare(m)}, _label("", _bare(m), frozenset(), _own_name(report, m)), amount * scale) for m, amount in latest.items()
    )]


def _own_name(report: Any, member: Any) -> str:
    """What the company calls a segment, product or place, in the short form of its tables where there is one."""
    element = report.element_catalog.get(str(member).replace(":", "_"))
    labels = element.labels if element is not None else {}
    return next((str(labels[role]) for role in OWN_NAME_ROLES if labels.get(role)), "")


def _facts_that_add_up(rows: Sequence[Mapping[str, Any]], today: date) -> Tuple[List[RevenueFact], str]:
    """Sales among the segments can keep them from adding up. Many reports also give the sales to customers alone."""
    def has_segments(facts: Sequence[RevenueFact]) -> bool:
        return any(name.startswith("segment_pct.") for name in revenue_parts(facts))

    everything = facts_of(rows, today)
    if has_segments(everything[0]):
        return everything
    outside = facts_of([r for r in rows if OWN_BUSINESS not in map(_bare, r["axes"].values())], today)
    return outside if has_segments(outside[0]) else everything


def read_report(symbol: str) -> YearlyReport:
    """Runs in a process of its own. Raises whatever the reader raises."""
    if not EdgarSubclient().init_identity():
        raise RuntimeError("no SEC identity")
    from edgar import Company

    filing = None
    for number in sec_numbers(symbol):  # a new number has no yearly report at first
        company = Company(number)
        list_recent_filings_only(company)
        filing = filing or company.get_filings(form=FORMS, amendments=False).latest(1)
    report = filing.xbrl() if filing is not None else None
    if report is None:
        return YearlyReport(*NOTHING)
    table = report.facts.query().to_dataframe()
    table = table[table["numeric_value"].notna() & table["period_start"].notna() & table["period_end"].notna()]
    flow = _read_flow(symbol, report, table)
    bank_revenue = _bank_revenue(report, table)
    table = table[table["concept"].astype(str).map(_bare).isin(REVENUE)]
    rows = []
    for row in table.to_dict("records"):
        axes = dict(report.contexts[row["context_ref"]].dimensions or {})
        rows.append({**row, "value": row["numeric_value"], "axes": axes, "names": {m: _own_name(report, m) for m in axes.values()}})
    facts, end = _facts_that_add_up(rows, date.today())
    if not any(_bare(row["concept"]) in TOTAL_REVENUE | {"RevenuesNetOfInterestExpense"} and not row["axes"] for row in rows):
        facts += bank_revenue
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
