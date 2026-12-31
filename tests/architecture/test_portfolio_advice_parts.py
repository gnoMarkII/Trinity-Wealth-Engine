"""The portfolio advice stays in parts, each of which uses only the ones before it."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "core/portfolio_advisory/advice"
ENGINE = PACKAGE.parent / "engine.py"
ORDER = ("inputs", "overall_risk", "holding", "decision", "orders", "budget", "risk_summary", "cache_key")
LONGEST_FUNCTION = 120


def test_every_part_has_its_place():
    assert {p.stem for p in PACKAGE.glob("*.py")} - {"__init__"} == set(ORDER)


@pytest.mark.parametrize("part", ORDER)
def test_a_part_uses_only_the_ones_before_it(part):
    tree = ast.parse((PACKAGE / f"{part}.py").read_text(encoding="utf-8"))
    modules = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    inside = "core.portfolio_advisory.advice."
    assert "core.portfolio_advisory.engine" not in modules
    assert {m.removeprefix(inside) for m in modules if m.startswith(inside)} <= set(ORDER[: ORDER.index(part)])


@pytest.mark.parametrize("path", [ENGINE, *(PACKAGE / f"{part}.py" for part in ORDER)], ids=lambda p: p.stem)
def test_no_function_grows_long_again(path):
    long = {
        node.name: node.end_lineno - node.lineno + 1
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.end_lineno - node.lineno >= LONGEST_FUNCTION
    }
    assert not long, f"over {LONGEST_FUNCTION} lines: {long}"
