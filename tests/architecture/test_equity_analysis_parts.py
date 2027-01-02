"""The analysis, the value and the score of one stock stay in parts: one of them asks for data, the others only calculate."""
from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MARKET = ROOT / "tools/market"
ENTRANCES = tuple(MARKET / f"{name}.py" for name in ("equity_quant_tool", "dcf_valuation", "sector_kpi_engine", "technical"))
# A part may use the ones before it, never the ones after it.
ORDER = {
    "equity_analysis": (
        "numbers", "inputs", "basis", "scores", "statement_checks", "quality", "earning_power", "valuation", "outlook",
        "margin_items", "evidence_payloads", "possible", "assemble",
    ),
    "reverse_dcf": (
        "inputs", "rates", "base_year", "projection", "scenarios", "implied", "sensitivity", "checks", "other_values", "guards", "result",
    ),
    "forward_dcf": ("inputs", "rates", "growth", "per_share", "scenarios", "result"),
    "tactical": ("levels", "pullback", "volume", "breakout"),
    "scorecard": ("pillars", "valuation_pillar", "readiness", "conviction", "stance", "macro_link", "falsifiers"),
}
PARTS = [(package, part) for package, parts in ORDER.items() for part in parts]
CALCULATES = [place for place in PARTS if place != ("equity_analysis", "inputs")]
ASKS_OUTSIDE = (
    "yfinance", "requests", "httpx", "curl_cffi", "urllib", "sqlite3", "api", "tools.market.company_data",
    "tools.market.terminal_v2", "tools.archivist",
)
LONGEST_FUNCTION = 150


def _imports(path: Path) -> list[str]:
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert not node.level, f"{path.name}: write the import in full"
            names += [f"{node.module}.{alias.name}" for alias in node.names]
    return names


@pytest.mark.parametrize("package", ORDER)
def test_every_part_has_its_place(package):
    assert {p.stem for p in (MARKET / package).glob("*.py")} - {"__init__"} == set(ORDER[package])


@pytest.mark.parametrize("package, part", CALCULATES)
def test_a_calculating_part_asks_for_no_data(package, part):
    asked = [
        name for name in _imports(MARKET / package / f"{part}.py")
        if any(name == m or name.startswith(m + ".") for m in ASKS_OUTSIDE)
        or name.rsplit(".", 1)[-1].startswith(("fetch_", "load_", "get_terminal"))
    ]
    assert not asked, f"{part}.py asks for data itself: give {asked} to it instead"


@pytest.mark.parametrize("package, part", PARTS)
def test_a_part_uses_only_the_ones_before_it(package, part):
    inside, order = f"tools.market.{package}.", ORDER[package]
    used = {name.removeprefix(inside).split(".")[0] for name in _imports(MARKET / package / f"{part}.py") if name.startswith(inside)}
    assert used <= set(order[: order.index(part)])


@pytest.mark.parametrize("path", [*(p for package in ORDER for p in sorted((MARKET / package).glob("*.py"))), *ENTRANCES], ids=lambda p: f"{p.parent.name}-{p.stem}")
def test_no_function_grows_long_again(path):
    long = {
        node.name: node.end_lineno - node.lineno + 1
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno - node.lineno >= LONGEST_FUNCTION
    }
    assert not long, f"over {LONGEST_FUNCTION} lines: {long}"


@pytest.mark.parametrize("package, part", PARTS)
def test_what_a_part_returns_cannot_be_changed(package, part):
    module = importlib.import_module(f"tools.market.{package}.{part}")
    for name, kind in inspect.getmembers(module, inspect.isclass):
        if kind.__module__ == module.__name__:
            assert kind.__dataclass_params__.frozen, f"{part}.{name} must be a frozen dataclass"
