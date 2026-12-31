"""Long functions that were split stay split: each part has its place, uses only the ones before it, and stays short."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LONGEST_FUNCTION = 150
# A part may use the ones before it, never the ones after it. The last names are the files that people call.
ORDER = {
    "tools/market/financials/adapters/us_filings": (
        ("records", "tables", "free_cash_flow", "annual", "quarterly", "fourth_quarter", "answer"),
        ("tools/market/financials/adapters/composite_us_provider.py", "tools/market/financials/adapters/thai_set_provider.py"),
    ),
    "tools/market/autopsy": (("models", "tables"), ("tools/market/financial_autopsy.py",)),
    "tools/market/guidance": (("notes", "quotes", "claims"), ("tools/market/guidance_engine.py",)),
    "tools/market/insiders": (("window", "sources", "tally", "conviction"), ("tools/market/ownership.py",)),
    "tools/macro/regime": (("pillars",), ("tools/macro/scoring.py",)),
}
PARTS = [(package, part) for package, (parts, _) in ORDER.items() for part in parts]
FILES = [*(f"{package}/{part}.py" for package, part in PARTS), *(path for _, entrances in ORDER.values() for path in entrances)]


def _tree(path: str) -> ast.Module:
    return ast.parse((ROOT / path).read_text(encoding="utf-8"))


def _imports(path: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert not node.level, f"{path}: write the import in full"
            names |= {node.module or "", *(f"{node.module}.{alias.name}" for alias in node.names)}
    return names


@pytest.mark.parametrize("package", ORDER)
def test_every_part_has_its_place(package):
    assert {p.stem for p in (ROOT / package).glob("*.py")} - {"__init__"} == set(ORDER[package][0])


@pytest.mark.parametrize("package, part", PARTS)
def test_a_part_uses_only_the_ones_before_it(package, part):
    parts, entrances = ORDER[package]
    inside = package.replace("/", ".") + "."
    imports = _imports(f"{package}/{part}.py")
    used = {name.removeprefix(inside).split(".")[0] for name in imports if name.startswith(inside)}
    assert used <= set(parts[: parts.index(part)])
    assert not imports & {path.removesuffix(".py").replace("/", ".") for path in entrances}, "the entrance uses the parts, not the other way round"


@pytest.mark.parametrize("path", FILES)
def test_no_function_grows_long_again(path):
    long = {
        node.name: node.end_lineno - node.lineno + 1
        for node in ast.walk(_tree(path))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno - node.lineno >= LONGEST_FUNCTION
    }
    assert not long, f"over {LONGEST_FUNCTION} lines: {long}"
