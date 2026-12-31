"""No function over 200 lines."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYERS = ("agents", "api", "application", "cli", "core", "prompts", "schemas", "scripts", "tools", "validators")
LIMIT = 200


def test_no_function_is_too_long():
    too_long = {}
    for path in [ROOT / "main.py", *(p for layer in LAYERS for p in sorted((ROOT / layer).rglob("*.py")))]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                lines = node.end_lineno - node.lineno + 1
                if lines > LIMIT:
                    too_long[f"{path.relative_to(ROOT).as_posix()}::{node.name}"] = lines
    assert not too_long, f"split these, at most {LIMIT} lines: {too_long}"
