"""Financial Domain Normalizer: Parsing Helpers, XBRL/HTML Column Resolution, and Sub-item Derivations."""
from decimal import Decimal, ROUND_HALF_UP
import logging
import urllib.parse
from typing import Any, Callable, Literal, Optional
import pandas as pd
from tools.market.financials.domain.calculations import finite_or_none
from tools.market.financials.domain.constants import (
    BALANCE_TOTAL_KEYS,
    BANK_REVENUE_TAGS,
    EDGAR_CONCEPT_SYNONYMS,
    MISLABELLED_TAGS,
    REDEEMABLE_EQUITY_TAGS,
    SINGLE_LINE_KEYS,
    TOTAL_REVENUE_TAGS,
)
from tools.market.financials.domain.models import FinancialCellDTO

log = logging.getLogger(__name__)
_Q2 = Decimal("0.01")


def _dec_sum(*vals: Optional[float]) -> float:
    total = sum((Decimal(str(v)) for v in vals if v is not None), Decimal("0"))
    return float(total.quantize(_Q2, rounding=ROUND_HALF_UP))


def validate_sec_url(url: Optional[str]) -> Optional[str]:
    """ตรวจสอบว่า URL ของเอกสารเป็น HTTPS บน sec.gov อย่างเข้มงวด"""
    if not url:
        return None
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme == "https" and parsed.netloc in ["www.sec.gov", "sec.gov"]:
            return url
    except Exception:
        pass
    return None


def collect_distinct_authoritative_filings(
    filings_iterable: Any,
    target_distinct_count: int,
    has_statements: Optional[Callable[[Any], bool]] = None,
) -> list[Any]:
    """คัดเลือก filings โดยจัดกลุ่มตาม period_of_report และเลือกฉบับ authoritative ล่าสุด (Tie-break ด้วย accession_no)

    An amendment can hold only exhibits. With `has_statements`, such a one gives way to an older filing
    of the same period.
    """
    sorted_filings = sorted(
        filings_iterable,
        key=lambda f: (
            str(getattr(f, "filing_date", "")),
            str(getattr(f, "acceptance_datetime", "")),
            str(getattr(f, "accession_no", None) or getattr(f, "accession_number", "")),
        ),
        reverse=True,
    )

    periods_map: dict[str, Any] = {}
    replaceable: set[str] = set()
    for filing in sorted_filings:
        period_raw = getattr(filing, "period_of_report", None)
        if not period_raw:
            log.warning(
                "Skipping filing %s: missing period_of_report",
                getattr(filing, "accession_no", None) or getattr(filing, "accession_number", "N/A"),
            )
            continue
        period_str = str(period_raw)[:10]
        if period_str not in periods_map and len(periods_map) >= target_distinct_count:
            break
        if period_str not in periods_map or period_str in replaceable:
            is_amendment = str(getattr(filing, "form", "")).endswith("/A")
            if has_statements is None or not is_amendment or has_statements(filing):
                periods_map[period_str] = filing
                replaceable.discard(period_str)
            elif period_str not in periods_map:
                periods_map[period_str] = filing
                replaceable.add(period_str)
        if len(periods_map) >= target_distinct_count and not replaceable:
            break

    authoritative_list = list(periods_map.values())
    authoritative_list.sort(key=lambda f: str(getattr(f, "period_of_report", "")))
    return authoritative_list


def table_to_grid(table_elem: Any) -> list[list[str]]:
    """แปลง HTML table เป็น 2D matrix/grid ที่รองรับ rowspan และ colspan อย่างสมบูรณ์"""
    rows = table_elem.find_all("tr")
    if not rows:
        return []

    max_data_cols = 0
    for r in rows:
        cells = r.find_all(["td", "th"])
        total_span = sum(int(c.get("colspan", 1)) for c in cells)
        max_data_cols = max(max_data_cols, total_span)

    matrix: list[list[Optional[str]]] = []
    for row_idx, r in enumerate(rows):
        while row_idx >= len(matrix):
            matrix.append([])
        cells = r.find_all(["td", "th"])
        if not cells:
            continue

        row_span_sum = sum(int(c.get("colspan", 1)) for c in cells)
        col_offset = 0
        if row_idx == 0 and row_span_sum == max_data_cols - 1 and all(c.name == "th" for c in cells):
            col_offset = 1

        col_idx = col_offset
        for cell in cells:
            while col_idx < len(matrix[row_idx]) and matrix[row_idx][col_idx] is not None:
                col_idx += 1

            text = cell.get_text(" ").strip().replace("\xa0", " ")

            try:
                rowspan = int(cell.get("rowspan", 1))
            except (ValueError, TypeError):
                rowspan = 1
            try:
                colspan = int(cell.get("colspan", 1))
            except (ValueError, TypeError):
                colspan = 1

            for r_offset in range(rowspan):
                target_r = row_idx + r_offset
                while target_r >= len(matrix):
                    matrix.append([])
                for c_offset in range(colspan):
                    target_c = col_idx + c_offset
                    while target_c >= len(matrix[target_r]):
                        matrix[target_r].append(None)
                    matrix[target_r][target_c] = text
            col_idx += colspan

    grid: list[list[str]] = []
    for r in matrix:
        grid.append([c if c is not None else "" for c in r])
    return grid


def select_xbrl_column(
    columns: list[str],
    period_end_date: str,
    statement_type: Literal["income", "balance_sheet", "cash_flow"],
    is_quarterly: bool,
    fiscal_quarter: Optional[int] = None,
) -> tuple[Optional[str], Optional[int], Optional[str]]:
    """เลือกคอลัมน์ XBRL ที่ตรงกับประเภทงบการเงินและงวดเวลาอย่างเข้มงวด

    Returns:
        tuple[Optional[str], Optional[int], Optional[str]]: (target_column_name, source_duration_days, source_column_label)
    """
    matching_cols = [c for c in columns if period_end_date in c]
    if not matching_cols:
        return None, None, None

    if statement_type == "balance_sheet":
        instant_cols = [
            c for c in matching_cols
            if "3m" not in c.lower() and "6m" not in c.lower() and "9m" not in c.lower() and "12m" not in c.lower() and "ytd" not in c.lower()
        ]
        target = instant_cols[0] if instant_cols else matching_cols[0]
        return target, None, target

    if not is_quarterly:
        return matching_cols[0], 365, matching_cols[0]

    # Quarterly Duration (10-Q)
    if statement_type == "income":
        col_3m = [c for c in matching_cols if "(3m)" in c.lower() or "3 months" in c.lower() or ("3m" in c.lower() and "ytd" not in c.lower())]
        if col_3m:
            return col_3m[0], 91, col_3m[0]
        non_ytd = [c for c in matching_cols if "ytd" not in c.lower() and "6m" not in c.lower() and "9m" not in c.lower()]
        if non_ytd:
            return non_ytd[0], 91, non_ytd[0]
        return matching_cols[0], 91, matching_cols[0]

    elif statement_type == "cash_flow":
        if fiscal_quarter == 1:
            col_q1 = [c for c in matching_cols if "3m" in c.lower() or "ytd" not in c.lower()]
            if not col_q1:  # only a year-to-date total: never show it as one quarter
                return None, None, None
            return col_q1[0], 91, col_q1[0]
        elif fiscal_quarter == 2:
            col_q2 = [c for c in matching_cols if "6m" in c.lower() or "ytd" in c.lower() or "6 months" in c.lower()]
            target = col_q2[0] if col_q2 else matching_cols[0]
            return target, 182, target
        elif fiscal_quarter == 3:
            col_q3 = [c for c in matching_cols if "9m" in c.lower() or "ytd" in c.lower() or "9 months" in c.lower()]
            target = col_q3[0] if col_q3 else matching_cols[0]
            return target, 273, target
        else:
            return matching_cols[0], 91, matching_cols[0]

    return matching_cols[0], 91, matching_cols[0]


def _company_wide_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The lines of the whole company, without those for one segment, product or share class."""
    return df[~df["dimension"].fillna(False).astype(bool)] if "dimension" in df.columns else df


def _company_wide_values(df: pd.DataFrame, col_name: str) -> dict[str, tuple[float, str]]:
    """Value and full name of every standard tag, leaving out rows for one segment or product."""
    if "concept" not in df.columns or col_name not in df.columns:
        return {}
    rows = _company_wide_rows(df)
    found: dict[str, tuple[float, str]] = {}
    for concept, raw in zip(rows["concept"].astype(str), rows[col_name]):
        prefix, _, tag = concept.strip().replace(":", "_").rpartition("_")
        value = finite_or_none(raw)
        if value is not None and prefix in ("", "us-gaap"):
            found.setdefault(tag, (value, concept))
    return found


def continuing_operating_cash_flow(df: pd.DataFrame, col_name: str) -> Optional[float]:
    """Operating cash flow without discontinued operations, for the few companies that file it separately."""
    found = _company_wide_values(df, col_name).get("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")
    return found[0] if found else None


def extract_canonical_cell_from_df(df: pd.DataFrame, canonical_key: str, col_name: str) -> tuple[Optional[float], Optional[str]]:
    """ค้นหาค่าตัวเลขของ canonical key ใน DataFrame โดยอ้างอิงจาก standard_concept หรือ concept synonyms อย่างเข้มงวด"""
    if df.empty or col_name not in df.columns:
        return None, None

    synonyms = EDGAR_CONCEPT_SYNONYMS.get(canonical_key, [])

    if canonical_key in BALANCE_TOTAL_KEYS and "concept" in df.columns:
        found = _company_wide_values(df, col_name)
        return next((found[tag] for tag in synonyms if tag in found), (None, None))
    if canonical_key == "net_income":
        # The library gives the same label to profit before the share of minority owners.
        own = _company_wide_values(df, col_name).get("NetIncomeLoss")
        if own is not None:
            return own
    if canonical_key in MISLABELLED_TAGS and "concept" in df.columns:
        tags = df["concept"].astype(str).str.split("_").str[-1]
        df = df[~tags.isin(MISLABELLED_TAGS[canonical_key])]

    # 1. ค้นหาจาก standard_concept column (Exact case-insensitive match)
    if "standard_concept" in df.columns:
        names = df["standard_concept"].astype(str).str.strip().str.lower()
        for syn in synonyms:
            matches = df[names == syn.lower()]
            if not matches.empty:
                val = matches[col_name].dropna().values
                if len(val) > 0:
                    res = finite_or_none(val[0])
                    if res is not None:
                        matched_concept = str(matches["concept"].values[0]) if "concept" in matches.columns else syn
                        return res, matched_concept

    # 2. ค้นหาจาก concept column (raw tag ending with exact syn e.g. us-gaap_AssetsCurrent or AssetsCurrent)
    if "concept" in df.columns:
        rows = [(str(concept).strip(), raw) for concept, raw in zip(df["concept"], df[col_name])]
        tags = [concept.split("_")[-1].split(":")[-1].lower() for concept, _ in rows]
        for syn in synonyms:
            for tag, (concept, raw) in zip(tags, rows):
                if tag == syn.lower():
                    v = finite_or_none(raw)
                    if v is not None:
                        return v, concept

    return None, None


def total_revenue_cell(df: pd.DataFrame, col_name: str, filing_url: Optional[str] = None) -> Optional[FinancialCellDTO]:
    """Total revenue of the whole company, or None when the statement has no line that is surely the total."""
    found = _company_wide_values(df, col_name)
    for tag in TOTAL_REVENUE_TAGS:
        if tag in found:
            value, concept = found[tag]
            return FinancialCellDTO(value=value, source_type="reported", source_concept=concept, source_filing_url=filing_url)
    if all(tag in found for tag in BANK_REVENUE_TAGS):
        return FinancialCellDTO(
            value=_dec_sum(*(found[tag][0] for tag in BANK_REVENUE_TAGS)),
            source_type="derived",
            source_concept=" + ".join(found[tag][1] for tag in BANK_REVENUE_TAGS),
            source_filing_url=filing_url,
            derivation="Net Interest Income + Noninterest Income",
            formula="net_interest_income + noninterest_income",
            is_derived=True,
        )
    return None


def match_comparison_values(
    df: pd.DataFrame, amounts: dict[str, float], known_col: str, older_col: str
) -> dict[str, tuple[float, str]]:
    """Older year's value and tag of each amount, found by the line that shows the same known amount.

    Skips amounts that can be a sum of lines, and an amount when lines disagree about the older year, or when it is too small to identify a line.
    """
    rows = _company_wide_rows(df)
    lines = [
        (known, older, concept)
        for concept, raw_known, raw_older in zip(rows["concept"].astype(str), rows[known_col], rows[older_col])
        if (known := finite_or_none(raw_known)) is not None and (older := finite_or_none(raw_older)) is not None
    ]
    matched: dict[str, tuple[float, str]] = {}
    for key, amount in amounts.items():
        is_per_share = key.startswith("eps_")
        if key not in SINGLE_LINE_KEYS or amount == 0 or (abs(amount) < 1000 and not is_per_share):
            continue
        same = {
            (older if (known < 0) == (amount < 0) else -older): concept
            for known, older, concept in reversed(lines)
            if abs(known) == abs(amount) and ("pershare" in concept.lower()) == is_per_share
        }
        if len(same) == 1:
            matched[key] = next(iter(same.items()))
    return matched


def _own_total_revenue(df: pd.DataFrame, col_name: str) -> Optional[tuple[float, str]]:
    """The line a company calls its total revenue under a tag of its own, as Imperial Oil did up to 2021."""
    if "label" not in df.columns or "concept" not in df.columns:
        return None
    rows = _company_wide_rows(df)
    for concept, label, raw in zip(rows["concept"].astype(str), rows["label"].astype(str), rows[col_name]):
        value = finite_or_none(raw)
        if value is not None and label.strip().lower().startswith("total revenue"):
            return value, concept
    return None


def _redeemable_equity(
    df: pd.DataFrame, col_name: str, unexplained: Optional[float]
) -> Optional[tuple[float, str, bool]]:
    """Value and tag of the equity holders can hand back, and whether it was added up from its parts.

    BlackRock's line without a breakdown holds one of two parts. The parts are added up only when they
    are exactly what the balance sheet leaves `unexplained`.
    """
    found = _company_wide_values(df, col_name)
    tag = next((t for t in REDEEMABLE_EQUITY_TAGS if t in found), None)
    if tag is None:
        return None
    value, concept = found[tag]
    if unexplained is not None and unexplained != value and "dimension_axis" in df.columns:
        rows = df[(df["concept"].astype(str) == concept) & df["dimension"].fillna(False).astype(bool)]
        parts = {
            (str(axis), str(member)): part
            for axis, member, raw in zip(rows["dimension_axis"], rows["dimension_member"], rows[col_name])
            if (part := finite_or_none(raw)) is not None
        }
        if len(parts) > 1 and _dec_sum(*parts.values()) == unexplained:
            return unexplained, concept, True
    return value, concept, False


def resolve_sub_line_items(
    statement_type: Literal["income", "balance_sheet"],
    items: dict[str, FinancialCellDTO],
    df: Optional[pd.DataFrame] = None,
    target_col: Optional[str] = None,
    filing_url: Optional[str] = None,
) -> None:
    """ช่วยคำนวณและเติมเต็มรายการ Sub-items / Derivations เช่น SG&A, Total Debt, Total Equity, DCC"""
    if statement_type == "income":
        total = total_revenue_cell(df, target_col, filing_url) if df is not None and target_col is not None else None
        if total is not None:
            items["revenue"] = total
        elif df is not None and target_col is not None and items.get("revenue", FinancialCellDTO()).value is None:
            if own := _own_total_revenue(df, target_col):
                items["revenue"] = FinancialCellDTO(
                    value=own[0], source_type="reported", source_concept=own[1], source_filing_url=filing_url,
                )

        sm_val = items.get("sales_and_marketing", FinancialCellDTO()).value
        ga_val = items.get("general_and_administrative", FinancialCellDTO()).value
        sga_val = items.get("selling_general_admin", FinancialCellDTO()).value
        if sga_val is None and sm_val is not None and ga_val is not None:
            items["selling_general_admin"] = FinancialCellDTO(
                value=_dec_sum(sm_val, ga_val),
                source_type="derived",
                source_concept=None,
                source_filing_url=filing_url,
                derivation="S&M + G&A",
                is_derived=True,
            )

    elif statement_type == "balance_sheet":
        # 1. Deferred Contract Costs resolution
        dcc_cell = items.get("deferred_contract_costs", FinancialCellDTO())
        if (dcc_cell.value is None or dcc_cell.source_type == "unavailable") and df is not None and target_col is not None:
            dcc_curr, dcc_curr_tag = extract_canonical_cell_from_df(df, "deferred_contract_costs_current", target_col)
            dcc_noncurr, dcc_noncurr_tag = extract_canonical_cell_from_df(df, "deferred_contract_costs_noncurrent", target_col)
            if dcc_curr is not None or dcc_noncurr is not None:
                combined_dcc = _dec_sum(dcc_curr, dcc_noncurr)
                items["deferred_contract_costs"] = FinancialCellDTO(
                    value=combined_dcc,
                    source_type="derived" if (dcc_curr is not None and dcc_noncurr is not None) else "reported",
                    source_concept=f"{dcc_curr_tag or ''} + {dcc_noncurr_tag or ''}".strip(" +"),
                    source_filing_url=filing_url,
                    derivation="Deferred Contract Costs (Current) + Deferred Contract Costs (Non-Current)" if (dcc_curr is not None and dcc_noncurr is not None) else None,
                    formula="deferred_contract_costs_current + deferred_contract_costs_noncurrent" if (dcc_curr is not None and dcc_noncurr is not None) else None,
                    input_items=["deferred_contract_costs_current", "deferred_contract_costs_noncurrent"] if (dcc_curr is not None and dcc_noncurr is not None) else None,
                    is_derived=(dcc_curr is not None and dcc_noncurr is not None),
                )

        # 2. Total Debt derivation
        tot_debt = items.get("total_debt", FinancialCellDTO()).value
        st_debt = items.get("short_term_debt", FinancialCellDTO()).value
        lt_debt = items.get("long_term_debt", FinancialCellDTO()).value
        if tot_debt is None and (st_debt is not None or lt_debt is not None):
            items["total_debt"] = FinancialCellDTO(
                value=_dec_sum(st_debt, lt_debt),
                source_type="derived",
                source_concept=None,
                source_filing_url=filing_url,
                derivation="Short-Term Debt + Long-Term Debt",
                is_derived=True,
            )

        # 3. Total Equity & Non-controlling Interests resolution
        tot_eq = items.get("total_equity", FinancialCellDTO()).value
        stk_eq = items.get("stockholders_equity", FinancialCellDTO()).value
        nci_cell = items.get("noncontrolling_interests", FinancialCellDTO())
        nci = nci_cell.value if (nci_cell.source_type == "reported" and nci_cell.value is not None) else None

        if nci is None:
            items["noncontrolling_interests"] = FinancialCellDTO(
                value=0.0,
                source_type="not_applicable",
                derivation="No Non-controlling Interests disclosed",
                source_filing_url=filing_url,
                is_derived=False,
            )
            if tot_eq is None and stk_eq is not None:
                items["total_equity"] = FinancialCellDTO(
                    value=stk_eq,
                    source_type="derived",
                    source_filing_url=filing_url,
                    derivation="Total Equity = Stockholders' Equity (NCI not applicable)",
                    formula="stockholders_equity",
                    input_items=["stockholders_equity"],
                    is_derived=True,
                )
            elif stk_eq is None and tot_eq is not None:
                items["stockholders_equity"] = FinancialCellDTO(
                    value=tot_eq,
                    source_type="derived",
                    source_filing_url=filing_url,
                    derivation="Stockholders' Equity = Total Equity (NCI not applicable)",
                    formula="total_equity",
                    input_items=["total_equity"],
                    is_derived=True,
                )
        else:
            if tot_eq is None and stk_eq is not None:
                items["total_equity"] = FinancialCellDTO(
                    value=_dec_sum(stk_eq, nci),
                    source_type="derived",
                    source_filing_url=filing_url,
                    derivation="Stockholders' Equity + Non-controlling Interests",
                    formula="stockholders_equity + noncontrolling_interests",
                    input_items=["stockholders_equity", "noncontrolling_interests"],
                    is_derived=True,
                )
            elif stk_eq is None and tot_eq is not None:
                items["stockholders_equity"] = FinancialCellDTO(
                    value=round(tot_eq - nci, 2),
                    source_type="derived",
                    source_filing_url=filing_url,
                    derivation="Total Equity - Non-controlling Interests",
                    formula="total_equity - noncontrolling_interests",
                    input_items=["total_equity", "noncontrolling_interests"],
                    is_derived=True,
                )

        # 4. Total Liabilities: some companies, such as Walmart, list the parts without a total
        assets = items.get("total_assets", FinancialCellDTO()).value
        equity = items.get("total_equity", FinancialCellDTO()).value
        reported = items.get("total_liabilities", FinancialCellDTO()).value
        unexplained = (
            _dec_sum(assets, -reported, -equity) if None not in (assets, reported, equity) else None
        )
        redeemable = _redeemable_equity(df, target_col, unexplained) if df is not None and target_col is not None else None
        if redeemable is not None:
            items["redeemable_equity"] = FinancialCellDTO(
                value=redeemable[0],
                source_type="derived" if redeemable[2] else "reported",
                source_concept=redeemable[1],
                source_filing_url=filing_url,
                derivation="Sum of the redeemable interests the balance sheet lists" if redeemable[2] else None,
                is_derived=redeemable[2],
            )
        balance = None
        if assets is not None and equity is not None:
            balance = _dec_sum(assets, -equity, -(redeemable[0] if redeemable is not None else 0.0))
        if reported is not None and balance is not None and reported != balance and df is not None and "label" in df.columns:
            # Berkshire's older reports have a second "Total liabilities", under its own tag, that adds deferred taxes.
            rows = _company_wide_rows(df)
            for concept, label, raw in zip(rows["concept"].astype(str), rows["label"].astype(str), rows[target_col]):
                if label.strip().lower() == "total liabilities" and finite_or_none(raw) == balance:
                    items["total_liabilities"] = FinancialCellDTO(
                        value=balance, source_type="reported", source_concept=concept, source_filing_url=filing_url,
                    )
        elif reported is None and balance is not None:
            items["total_liabilities"] = FinancialCellDTO(
                value=balance,
                source_type="derived",
                source_filing_url=filing_url,
                derivation="Total Assets - Total Equity" + (" - Redeemable Equity" if redeemable is not None else ""),
                formula="total_assets - total_equity" + (" - redeemable_equity" if redeemable is not None else ""),
                input_items=["total_assets", "total_equity"] + (["redeemable_equity"] if redeemable is not None else []),
                is_derived=True,
            )
