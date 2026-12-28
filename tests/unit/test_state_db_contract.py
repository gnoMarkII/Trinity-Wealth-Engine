"""Phase 0 Gate: Read-Only Contract Test for SQLite state_db exports.

Asserts exported signatures in state_db.
"""
import inspect
import json
from pathlib import Path
import pytest

import api.state_db as state_db

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "manifest_state_db_exports.json"


def _format_annotation(ann):
    if ann is inspect.Parameter.empty:
        return "empty"
    if hasattr(ann, "__name__"):
        return ann.__name__
    return str(ann)


def _format_default(default):
    if default is inspect.Parameter.empty:
        return "<EMPTY>"
    if default is None:
        return None
    if isinstance(default, (int, float, bool, str, list, dict)):
        return default
    return str(default)


@pytest.fixture(scope="module")
def golden_manifest():
    assert MANIFEST_PATH.exists(), f"Missing baseline manifest: {MANIFEST_PATH}"
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_state_db_functions_exported(golden_manifest):
    expected_functions = golden_manifest["functions"]

    for fn_name, expected_info in expected_functions.items():
        assert hasattr(state_db, fn_name), f"Missing exported function '{fn_name}' in api.state_db"
        fn = getattr(state_db, fn_name)
        assert callable(fn), f"Exported symbol '{fn_name}' is not callable"

        sig = inspect.signature(fn)
        expected_params = expected_info["parameters"]
        actual_params = [
            {
                "name": p_name,
                "kind": str(param.kind),
                "default": _format_default(param.default),
                "annotation": _format_annotation(param.annotation),
            }
            for p_name, param in sig.parameters.items()
        ]

        # Check parameter count and names
        actual_param_names = [p["name"] for p in actual_params]
        expected_param_names = [p["name"] for p in expected_params]
        assert (
            actual_param_names == expected_param_names
        ), f"Parameter names mismatch on '{fn_name}': Expected {expected_param_names}, got {actual_param_names}"

        # Check kinds and defaults
        for act_p, exp_p in zip(actual_params, expected_params):
            assert (
                act_p["name"] == exp_p["name"]
            ), f"Param order mismatch in {fn_name}: {act_p['name']} vs {exp_p['name']}"
            assert (
                act_p["kind"] == exp_p["kind"]
            ), f"Param kind mismatch in {fn_name}.{act_p['name']}: {act_p['kind']} vs {exp_p['kind']}"
