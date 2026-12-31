"""No new function over 200 lines; the ones that were longer already may only become shorter."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYERS = ("agents", "api", "application", "cli", "core", "prompts", "schemas", "scripts", "tools", "validators")
LIMIT = 200
KNOWN = Path(__file__).with_name("long_functions.json")


def _too_long() -> dict:
    found = {}
    for layer in LAYERS:
        for path in sorted((ROOT / layer).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    lines = node.end_lineno - node.lineno + 1
                    if lines > LIMIT:
                        name = f"{path.relative_to(ROOT).as_posix()}::{node.name}"
                        found[name] = max(lines, found.get(name, 0))
    return found


def test_no_function_becomes_too_long():
    known = json.loads(KNOWN.read_text(encoding="utf-8"))
    grown = {name: lines for name, lines in _too_long().items() if lines > known.get(name, LIMIT)}
    assert not grown, f"split these (at most {LIMIT} lines, or what {KNOWN.name} says): {grown}"


def test_the_list_of_long_functions_is_up_to_date():
    known, found = json.loads(KNOWN.read_text(encoding="utf-8")), _too_long()
    assert not sorted(set(known) - set(found)), f"these are short now or gone: take them out of {KNOWN.name}"
