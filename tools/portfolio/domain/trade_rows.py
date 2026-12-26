"""One spelling per ledger field.

Ledger rows are keyed by the CSV header ("Cost_THB"). Readers also want the lowercase name, so
rows are handed out with both. Only the header-case value is ever edited: a lowercase copy that
gets saved goes stale at the next edit, so copies are dropped on save and rebuilt on read.
"""
from decimal import Decimal
from typing import Any, Dict, Mapping


def units_text(units: Any) -> str:
    """Units as a row stores them: every digit kept ("4098.446771"), no trailing zeros or exponent."""
    return format(Decimal(str(units)).normalize(), "f")


def without_lowercase_copies(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The row as it is stored: a lowercase key is kept only when no header-case twin exists."""
    twins = {k.lower() for k in row if k != k.lower()}
    return {k: v for k, v in row.items() if k != k.lower() or k not in twins}


def with_lowercase_copies(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The row as readers get it: every field under both names, the header-case value winning."""
    stored = without_lowercase_copies(row)
    return {**{k.lower(): v for k, v in stored.items()}, **stored}
