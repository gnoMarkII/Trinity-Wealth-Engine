"""SEC adapter for the stock screener: yearly accounts of every US filer, one concept at a time.

The frames API answers "this concept for all companies in this period", so about 30 requests cover a year.
A history that looks wrong is refused, and the caller reads that company elsewhere.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from decimal import Decimal
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import requests

from application.equity.screener_ports import ScreenerDataError
from core.equity_screener.models import AnnualHistory, AnnualRow
from tools._atomic_io import _atomic_write_to

log = logging.getLogger(__name__)

FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/USD/{period}.json"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
YEARS_BACK = 6  # five fiscal years, plus one because a fiscal year can be filed under the next calendar year
WORKERS = 4
ATTEMPTS = 3
MIN_INTERVAL_SECONDS = 0.13  # SEC allows 10 requests a second
END_TOLERANCE_DAYS = 10
# Fewer net-income filers than this means the answer is not the full list.
MIN_FILERS = 3000
# Most companies file a year's accounts between February and April of the next year.
ALL_FILED_FROM = (5, 1)  # month, day
LARGEST_FILER_DROP = 0.1  # accounts are not withdrawn, so a year still being filed only grows

# Each metric lists the tags companies use for it, preferred first.
YEARLY_TAGS: Dict[str, Tuple[str, ...]] = {
    "net_income": ("NetIncomeLoss",),
    "profit_with_minorities": ("ProfitLoss",),
    "net_income_common": ("NetIncomeLossAvailableToCommonStockholdersBasic",),
    "minority_profit": ("NetIncomeLossAttributableToNoncontrollingInterest",),
    "income_tax": ("IncomeTaxExpenseBenefit",),
    "operating_income": ("OperatingIncomeLoss",),
    "pretax_income": (
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ),
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "RevenuesNetOfInterestExpense",
    ),
    "interest_expense": ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"),
    "net_interest_income": ("InterestIncomeExpenseNet",),
    "noninterest_income": ("NoninterestIncome",),
    "costs_and_expenses": ("CostsAndExpenses",),
    "gross_profit": ("GrossProfit",),
    "cost": ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
    "dividends_paid": ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"),
}
BALANCE_TAGS: Dict[str, Tuple[str, ...]] = {
    "assets": ("Assets",),
    "equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
}
_ALL_TAGS = {**YEARLY_TAGS, **BALANCE_TAGS}

SMALLEST_SHARE_OF_ASSETS = {
    "net_income": Decimal("0.0001"),
    "operating_income": Decimal("0.0001"),
    "operating_cash_flow": Decimal("0.0001"),
    "gross_profit": Decimal("0.0001"),
    "revenue": Decimal("0.001"),
}
UNIT_ERROR_RATIO = 200
SAME_AMOUNT_GAP = Decimal("0.05")
PARTIAL_SALES_GAP = Decimal("0.03")
EXACT_GAP = Decimal("0.01")
LARGEST_DIVIDEND_SPREAD = 300
SMALLEST_ASSET_STEP, LARGEST_ASSET_STEP = Decimal("0.65"), Decimal("2.5")

# tag -> company id -> {period end: value}
Facts = Dict[str, Dict[int, Dict[date, Decimal]]]


def _near(series: Mapping[date, Decimal], end: date) -> Optional[Decimal]:
    if end in series:
        return series[end]
    close = [d for d in series if abs((d - end).days) <= END_TOLERANCE_DAYS]
    return series[min(close, key=lambda d: abs((d - end).days))] if close else None


def _covers_used_years(total_revenue: Sequence[Optional[Decimal]]) -> bool:
    """True when the company reports total revenue itself, so nothing has to be chosen or derived."""
    return all(total_revenue[-(YEARS_BACK - 1) :])


def _one_tag(facts: Facts, metric: str, cik: int, ends: Sequence[date]) -> List[Optional[Decimal]]:
    """Values from a single tag, because two tags can differ and switching would look like growth.

    The tag covering the most years wins, then the larger one: a partial line is smaller than the total.
    """
    options = [[_near(facts.get(tag, {}).get(cik, {}), e) for e in ends] for tag in _ALL_TAGS[metric]]
    if metric == "revenue":
        if _covers_used_years(options[0]):
            return options[0]
        return max(options, key=lambda values: (sum(bool(v) for v in values), sum(v or 0 for v in values)))
    return max(options, key=lambda values: sum(v is not None for v in values))


def _combine(
    a: Sequence[Optional[Decimal]], b: Sequence[Optional[Decimal]], sign: int = 1
) -> List[Optional[Decimal]]:
    return [None if x is None or y is None else x + sign * y for x, y in zip(a, b)]


def _known(values: Sequence[Optional[Decimal]]) -> int:
    return sum(v is not None for v in values)


def _net_income(columns: Mapping[str, Sequence[Optional[Decimal]]]) -> List[Optional[Decimal]]:
    """Shareholders' profit, replacing amounts filed in the wrong unit.

    Proxy statements repeat net income for the pay table, sometimes as 3,511 for 3,511 million, and SEC
    serves whichever document came last. Profit before tax less tax comes from the accounts themselves.
    """
    after_tax = _combine(columns["pretax_income"], columns["income_tax"], -1)
    out: List[Optional[Decimal]] = []
    for reported, whole, common, derived, minority in zip(
        columns["net_income"], columns["profit_with_minorities"], columns["net_income_common"], after_tax, columns["minority_profit"]
    ):
        reference = next((v for v in (whole, derived, common) if v is not None), None)
        wrong_unit = reported is not None and reference is not None and abs(reported) * UNIT_ERROR_RATIO < abs(reference)
        # A pay table can also show a loss without its minus sign. Profit after tax is no proof of
        # that, because it leaves out businesses being sold.
        stated = whole if whole is not None else common
        wrong_sign = (
            reported is not None
            and stated is not None
            and reported * stated < 0
            and abs(reported + stated) <= SAME_AMOUNT_GAP * abs(stated)
        )
        usable = reported is not None and not wrong_unit and not wrong_sign
        own_share = None if whole is None or minority is None else whole - minority
        if own_share is not None and (not usable or abs(reported - whole) < abs(reported - own_share)):
            out.append(own_share)
        elif usable:
            out.append(reported)
        elif common is not None:
            out.append(common)
        elif reference is not None:
            out.append(reference - (minority or 0))
        else:
            out.append(reported)
    return out


def _fill_in(columns: Dict[str, List[Optional[Decimal]]], total_revenue_known: bool) -> None:
    """Derive lines some companies leave out. All years switch together, so one series keeps one definition."""
    columns["net_income"] = _net_income(columns)
    if None not in columns["operating_income"]:
        # Some companies tag only part of their sales; costs plus operating profit gives the total.
        # It can also hold gains that are not sales, so a reported total is always preferred.
        total = _combine(columns["operating_income"], columns["costs_and_expenses"])
        sales = columns["revenue"]
        if not total_revenue_known and None not in total:
            # Costs can be partial too; a total below the known sales gives that away.
            believable = all(s is None or t >= s * (1 - PARTIAL_SALES_GAP) for t, s in zip(total, sales))
            incomplete = any(s is None or t - s > PARTIAL_SALES_GAP * abs(t) for t, s in zip(total, sales))
            if believable and incomplete:
                columns["revenue"] = total
    else:
        before_interest = _combine(columns["pretax_income"], columns["interest_expense"])
        if _known(before_interest) > _known(columns["operating_income"]):
            columns["operating_income"] = before_interest
    banking = _combine(columns["net_interest_income"], columns["noninterest_income"])
    if None not in banking:
        sales = columns["revenue"]
        # Many banks tag only their fees as sales, and some even as "Revenues".
        only_fees = any(_exceeds(b, s, PARTIAL_SALES_GAP) for b, s in zip(banking, sales)) and not any(
            _exceeds(s, b, PARTIAL_SALES_GAP) for b, s in zip(banking, sales)
        )
        if None in sales or only_fees:
            columns["revenue"] = banking


def _exceeds(a: Optional[Decimal], b: Optional[Decimal], gap: Decimal) -> bool:
    return a is not None and b is not None and a - b > gap * abs(a)


def _settle_revenue(
    columns: Dict[str, List[Optional[Decimal]]], total: Sequence[Optional[Decimal]], sales: Sequence[Optional[Decimal]]
) -> bool:
    """Decide between two revenue lines that disagree; False when the accounts do not settle it.

    Hasbro's "Revenues" also counts sales between its own units: only its sales line equals operating profit
    plus costs. Arcus reports all income under "Revenues" for some years, and only a part of it as sales.
    """
    used = slice(-(YEARS_BACK - 1), None)
    from_costs = _combine(columns["operating_income"], columns["costs_and_expenses"])[used]

    def fits(line: Sequence[Optional[Decimal]]) -> bool:
        return all(
            a is not None and b is not None and abs(a - b) <= EXACT_GAP * abs(b) for a, b in zip(line[used], from_costs)
        )

    chosen = columns["revenue"]
    if any(_exceeds(a, b, PARTIAL_SALES_GAP) for a, b in zip(total[used], chosen[used])):
        return fits(chosen)
    if any(_exceeds(a, b, PARTIAL_SALES_GAP) for a, b in zip(chosen[used], sales[used])) and fits(sales):
        columns["revenue"] = list(sales)
    return True


def _is_doubtful(columns: Mapping[str, Sequence[Optional[Decimal]]]) -> bool:
    """True when amounts look filed in the wrong unit or taken from another company's figures.

    A genuine near-zero amount or a large takeover is caught too; those are then read from another source.
    """
    for metric, smallest in SMALLEST_SHARE_OF_ASSETS.items():
        for value, assets in zip(columns[metric], columns["assets"]):
            if value is not None and assets and abs(value) < smallest * assets:
                return True
    paid = [abs(v) for v in columns["dividends_paid"] if v]
    if paid and max(paid) > LARGEST_DIVIDEND_SPREAD * min(paid):
        return True
    assets = [a for a in columns["assets"] if a]
    return any(not SMALLEST_ASSET_STEP < b / a < LARGEST_ASSET_STEP for a, b in zip(assets, assets[1:]))


def _year_ends(facts: Facts, cik: int) -> List[date]:
    by_tag = [facts.get(tag, {}).get(cik, {}) for tag in ("NetCashProvidedByUsedInOperatingActivities", "NetIncomeLoss", "ProfitLoss")]
    return sorted(max(by_tag, key=len))[-YEARS_BACK:]


def build_history(facts: Facts, cik: int) -> Optional[AnnualHistory]:
    ends = _year_ends(facts, cik)
    if not ends:
        return None
    columns = {metric: _one_tag(facts, metric, cik, ends) for metric in _ALL_TAGS}
    total_revenue = [_near(facts.get("Revenues", {}).get(cik, {}), end) for end in ends]
    _fill_in(columns, _covers_used_years(total_revenue))
    sales = [_near(facts.get("RevenueFromContractWithCustomerExcludingAssessedTax", {}).get(cik, {}), end) for end in ends]
    if not _settle_revenue(columns, total_revenue, sales) or _is_doubtful(columns):
        return None
    rows: List[AnnualRow] = []
    gross_is_derived = False
    for i, end in enumerate(ends):
        v = {metric: values[i] for metric, values in columns.items()}
        if v["assets"] is None or v["net_income"] is None:
            continue
        gross = v["gross_profit"]
        if gross is None and v["revenue"] is not None and v["cost"] is not None:
            gross = v["revenue"] - v["cost"]
            gross_is_derived = True
        rows.append(
            AnnualRow(
                fiscal_end=end,
                assets=v["assets"],
                net_income=v["net_income"],
                operating_income=v["operating_income"],
                revenue=v["revenue"],
                gross_profit=gross,
                equity=v["equity"],
                operating_cash_flow=v["operating_cash_flow"],
                capex=v["capex"],
                dividends_paid=v["dividends_paid"],
            )
        )
    return AnnualHistory(tuple(rows), "sec", "USD", gross_is_derived) if rows else None


class SecFramesAdapter:
    """Implements AnnualHistoryPort; finished years are stored once and never fetched again."""

    def __init__(
        self,
        cache_dir: Path,
        get_json: Callable[[str], Optional[Any]] | None = None,
        user_agent: Optional[str] = None,
    ) -> None:
        self._cache_dir = cache_dir
        self._get_json = get_json or self._http_get_json
        self._user_agent = user_agent
        self._pace_lock = threading.Lock()
        self._last_call = 0.0
        self._session = requests.Session()

    def fetch_histories(self, symbols: Iterable[str], as_of: date) -> Dict[str, AnnualHistory]:
        tickers = self._get_json(TICKERS_URL)
        if not tickers:
            raise ScreenerDataError("SEC ticker list is empty")
        cik_of = {row["ticker"]: int(row["cik_str"]) for row in tickers.values()}
        wanted = {s: cik_of[s] for s in symbols if s in cik_of}
        facts: Facts = {}
        for year in range(as_of.year - YEARS_BACK, as_of.year + 1):
            self._merge(facts, self._year(year, as_of), set(wanted.values()))
        return {s: h for s, cik in wanted.items() if (h := self._history(facts, cik)) is not None}

    @staticmethod
    def _history(facts: Facts, cik: int) -> Optional[AnnualHistory]:
        """Without usable yearly accounts, still the newest total assets, to check another source against."""
        history = build_history(facts, cik)
        assets = facts.get("Assets", {}).get(cik, {})
        if not assets:
            return history
        if history is None:
            history = AnnualHistory((), "sec", "USD", is_new_filer=not _year_ends(facts, cik))
        return replace(history, latest_assets=assets[max(assets)])

    @staticmethod
    def _merge(facts: Facts, year: Mapping[str, Mapping[str, Sequence[Sequence[Any]]]], ciks: Set[int]) -> None:
        for tag, companies in year.items():
            target = facts.setdefault(tag, {})
            for cik_text, values in companies.items():
                cik = int(cik_text)
                if cik in ciks:
                    series = target.setdefault(cik, {})
                    for end, value in values:
                        series[date.fromisoformat(end)] = Decimal(str(value))

    def _year(self, year: int, as_of: date) -> Dict[str, Dict[str, List[List[Any]]]]:
        path = self._cache_dir / f"{year}.json"
        stored = self._read(path)
        # A file written before a tag was added does not have it.
        if stored and set(stored["tags"]) == {tag for tags in _ALL_TAGS.values() for tag in tags}:
            fetched_on = date.fromisoformat(stored["fetched_on"])
            if fetched_on >= date(year + 2, 1, 1) or fetched_on == as_of:
                return stored["tags"]
        tags = self._fetch_year(year)
        filers = len(tags["NetIncomeLoss"])
        known = len(stored["tags"].get("NetIncomeLoss", {})) if stored else 0
        needed = MIN_FILERS if as_of >= date(year + 1, *ALL_FILED_FROM) else known * (1 - LARGEST_FILER_DROP)
        if filers < needed:
            raise ScreenerDataError(f"SEC returned only {filers} companies for {year}")
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"fetched_on": as_of.isoformat(), "tags": tags}, separators=(",", ":"))
        _atomic_write_to(path, payload)
        return tags

    @staticmethod
    def _read(path: Path) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            log.warning("Stored SEC year %s is unreadable and will be fetched again: %s", path.name, exc)
            return None

    def _fetch_year(self, year: int) -> Dict[str, Dict[str, List[List[Any]]]]:
        jobs = [(tag, f"CY{year}") for tags in YEARLY_TAGS.values() for tag in tags]
        # Fiscal years end in every quarter, so balances are needed at each quarter end.
        jobs += [(tag, f"CY{year}Q{q}I") for tags in BALANCE_TAGS.values() for tag in tags for q in (1, 2, 3, 4)]
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            answers = list(pool.map(lambda j: self._get_json(FRAMES_URL.format(concept=j[0], period=j[1])), jobs))
        out: Dict[str, Dict[str, List[List[Any]]]] = {tag: {} for tag, _ in jobs}
        for (tag, _), answer in zip(jobs, answers):
            for fact in (answer or {}).get("data", []):
                out[tag].setdefault(str(fact["cik"]), []).append([fact["end"], fact["val"]])
        return out

    def _pace(self) -> None:
        with self._pace_lock:
            wait = self._last_call + MIN_INTERVAL_SECONDS - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def _http_get_json(self, url: str) -> Optional[Any]:
        """Parsed answer, or None when SEC has nothing for that period."""
        user_agent = (self._user_agent or os.getenv("SEC_EDGAR_USER_AGENT", "")).strip()
        if "@" not in user_agent:
            raise ScreenerDataError("SEC_EDGAR_USER_AGENT is not configured")
        problem = ""
        for attempt in range(1, ATTEMPTS + 1):
            self._pace()
            try:
                response = self._session.get(url, headers={"User-Agent": user_agent}, timeout=20)
                if response.status_code == 404:
                    return None
                if response.ok:
                    return response.json()
                problem = f"HTTP {response.status_code}"
            except (requests.RequestException, ValueError) as exc:
                problem = type(exc).__name__
            time.sleep(attempt)
        raise ScreenerDataError(f"SEC request failed ({problem}): {url}")
