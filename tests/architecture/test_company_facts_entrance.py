"""Yahoo's names for a company's value, share count, debt, cash, price ratios and revenue stay in one file.

Each reader used to decide alone what such a field meant, so one mistake had to be found several times.
Take the figure from `read_company_facts` instead of adding a name here.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENTRANCE = "tools/market/company_facts_source.py"
RAW_NAMES = {
    "sharesOutstanding", "impliedSharesOutstanding", "marketCap", "financialCurrency",
    "totalDebt", "totalCash", "totalCashPerShare", "debtToEquity",
    "ebitda", "enterpriseValue", "enterpriseToEbitda", "enterpriseToRevenue",
    "trailingEps", "forwardEps", "epsTrailingTwelveMonths", "bookValue", "priceToBook",
    "trailingPE", "forwardPE", "peRatio",
    "dividendRate", "trailingAnnualDividendRate", "trailingAnnualDividendYield",
    "Operating Revenue",  # not the total: with_total_revenue adds "Total Revenue" to the table
}
ALLOWED = {
    "tools/macro/valuation.py": {"trailingPE", "forwardPE"},  # the P/E of a whole index, not of a company
    "core/roundtable/models.py": {"ebitda"},  # a word to look for in a text
    # Whether an answer has any figure at all
    "tools/portfolio/adapters/price_yfinance_adapter.py": {
        "dividendRate", "trailingAnnualDividendRate", "trailingAnnualDividendYield",
    },
}


def _raw_names(source: str) -> list[tuple[int, str]]:
    return [
        (node.lineno, node.value)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant) and node.value in RAW_NAMES
    ]


def test_raw_company_fields_are_read_in_one_file():
    found = {
        path.relative_to(ROOT).as_posix(): names
        for folder in ("agents", "api", "application", "cli", "core", "tools")
        for path in (ROOT / folder).rglob("*.py")
        if (names := [
            (line, name) for line, name in _raw_names(path.read_text(encoding="utf-8-sig"))
            if name not in ALLOWED.get(path.relative_to(ROOT).as_posix(), ())
        ])
    }
    assert ENTRANCE in found
    assert set(found) == {ENTRANCE}, f"Use read_company_facts instead: { {k: v for k, v in found.items() if k != ENTRANCE} }"


def test_the_scan_sees_every_way_of_reading():
    source = 'a = info.get("marketCap")\nb = info["sharesOutstanding"]\nfor n in ("financialCurrency",): info.get(n)'
    assert [name for _, name in _raw_names(source)] == ["marketCap", "sharesOutstanding", "financialCurrency"]
