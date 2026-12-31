"""A key written twice in one dict: Python keeps the last value and says nothing."""
import ast
from collections import Counter

from tests.architecture.test_function_length import LAYERS, ROOT


def test_no_dict_has_the_same_key_twice():
    repeated = []
    for path in [ROOT / "main.py", *(p for layer in LAYERS for p in sorted((ROOT / layer).rglob("*.py")))]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Dict):
                keys = Counter((type(k.value), k.value) for k in node.keys if isinstance(k, ast.Constant))
                repeated += [
                    f"{path.relative_to(ROOT).as_posix()}:{node.lineno} {key!r}"
                    for (_, key), times in keys.items() if times > 1
                ]
    assert not repeated
