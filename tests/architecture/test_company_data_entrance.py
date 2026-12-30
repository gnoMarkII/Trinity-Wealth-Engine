"""One file asks Yahoo for a company's profile and accounts; every reader takes them from `get_company_data`.

Readers that asked alone got half an answer without noticing, and two pages could show different figures for one company.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENTRANCE = "tools/market/company_data/yahoo_source.py"
TABLES = ("financials", "income_stmt", "incomestmt", "balance_sheet", "balancesheet", "cashflow", "cash_flow")
RAW_NAMES = {"info", "get_info", "ttm_income_stmt", "ttm_cashflow", *TABLES, *(f"quarterly_{table}" for table in TABLES), *(f"get_{table}" for table in TABLES)}
ALLOWED = {
    ENTRANCE,
    "tools/market/yahoo_session.py",  # read_info, which only the entrance calls
    "tools/macro/valuation.py",  # an index, not a company
    "tools/macro/derived_ratios.py",
    "tools/market/financials/adapters/thai_set_provider.py",  # the statements page keeps its own accounts
}
NO_TICKER = {"fundamentals_ccy"}  # figures at hand, changed to the currency of the price


def _asks_yahoo(source: str) -> list[int]:
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    imported = {name for node in nodes if isinstance(node, (ast.Import, ast.ImportFrom)) for name in (getattr(node, "module", ""), *(a.name for a in node.names))}
    if not imported & {"yfinance", "read_info"}:
        return []
    logged = {node.func for node in nodes if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "info"}
    return [
        node.lineno for node in nodes
        if (isinstance(node, ast.Attribute) and node.attr in RAW_NAMES and node not in logged and getattr(node.value, "id", "") not in NO_TICKER)
        or (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "getattr" and getattr(node.args[1], "value", "") in RAW_NAMES)
        or (isinstance(node, (ast.Name, ast.alias)) and "read_info" in (getattr(node, "id", ""), getattr(node, "name", "")))
    ]


def test_one_file_asks_for_company_data():
    found = {
        path.relative_to(ROOT).as_posix(): lines
        for folder in ("agents", "api", "application", "cli", "core", "tools")
        for path in (ROOT / folder).rglob("*.py")
        if (lines := _asks_yahoo(path.read_text(encoding="utf-8-sig")))
    }
    assert ENTRANCE in found
    assert not found.keys() - ALLOWED, f"Use get_company_data().get(symbol, Part...) instead: {found}"


def test_the_scan_sees_every_way_of_asking():
    source = 'import yfinance as yf\nlog.info("x")\nyf.Ticker(s).info\ntk.quarterly_cashflow\ngetattr(tk, "balance_sheet", None)\ntk.get_info()\nread_info(s)'
    assert sorted(_asks_yahoo(source)) == [3, 4, 5, 6, 7]
