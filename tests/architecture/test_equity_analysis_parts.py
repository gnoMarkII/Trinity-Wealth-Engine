"""The analysis of one stock stays in parts: one of them asks for data, the others only calculate."""
from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "tools.market.equity_analysis"
FOLDER = ROOT / "tools/market/equity_analysis"
TOOL = ROOT / "tools/market/equity_quant_tool.py"
# A part may use the ones before it, never the ones after it.
ORDER = (
    "numbers", "inputs", "basis", "scores", "statement_checks", "quality", "earning_power", "valuation", "outlook",
    "margin_items", "evidence_payloads", "assemble",
)
CALCULATES = [name for name in ORDER if name != "inputs"]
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


def test_every_part_has_its_place():
    assert {p.stem for p in FOLDER.glob("*.py")} - {"__init__"} == set(ORDER)


@pytest.mark.parametrize("part", CALCULATES)
def test_a_calculating_part_asks_for_no_data(part):
    asked = [
        name for name in _imports(FOLDER / f"{part}.py")
        if any(name == m or name.startswith(m + ".") for m in ASKS_OUTSIDE)
        or name.rsplit(".", 1)[-1].startswith(("fetch_", "load_", "get_terminal"))
    ]
    assert not asked, f"{part}.py asks for data itself: move {asked} to inputs.py"


@pytest.mark.parametrize("part", ORDER)
def test_a_part_uses_only_the_ones_before_it(part):
    used = {name.removeprefix(PACKAGE + ".").split(".")[0] for name in _imports(FOLDER / f"{part}.py") if name.startswith(PACKAGE + ".")}
    assert used <= set(ORDER[: ORDER.index(part)])


@pytest.mark.parametrize("path", [*sorted(FOLDER.glob("*.py")), TOOL], ids=lambda p: p.stem)
def test_no_function_grows_long_again(path):
    long = {
        node.name: node.end_lineno - node.lineno + 1
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno - node.lineno >= LONGEST_FUNCTION
    }
    assert not long, f"over {LONGEST_FUNCTION} lines: {long}"


@pytest.mark.parametrize("part", ORDER)
def test_what_a_part_returns_cannot_be_changed(part):
    module = importlib.import_module(f"{PACKAGE}.{part}")
    for name, kind in inspect.getmembers(module, inspect.isclass):
        if kind.__module__ == module.__name__:
            assert kind.__dataclass_params__.frozen, f"{part}.{name} must be a frozen dataclass"
