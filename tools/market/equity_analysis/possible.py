"""Figures that cannot be true are taken out here, once, so that the page and every AI read the same.

What was fetched stays in the evidence as it came.
"""
from __future__ import annotations

from typing import Any, List

from pydantic import BaseModel, ValidationError

from core.equity_analytics.ai_figures import is_needed, is_possible

_GONE = object()


def take_out_impossible(result: BaseModel) -> List[str]:
    """Empties them in place and returns their flags. A part that cannot be without its figure goes as a whole."""
    names: List[str] = []
    _clean(result, "", names)
    return [f"impossible_figure:{name}" for name in dict.fromkeys(names)]


def _clean(found: Any, name: str, names: List[str]) -> Any:
    if isinstance(found, BaseModel):
        for field in type(found).model_fields:
            before = getattr(found, field)
            after = _clean(before, field, names) if is_needed(field) else before
            if after is before:
                continue
            if not _may_hold(found, field, None if after is _GONE else after):
                return _GONE
            setattr(found, field, None if after is _GONE else after)
        return found
    if isinstance(found, dict):
        for key, value in list(found.items()):
            after = _clean(value, str(key), names) if is_needed(str(key)) else value
            if after is _GONE:
                if isinstance(value, BaseModel):
                    del found[key]
                else:
                    found[key] = None
        return found
    if isinstance(found, list):
        kept = [after for value in found if (after := _clean(value, name, names)) is not _GONE]
        return found if len(kept) == len(found) else kept
    if is_possible(name, found):
        return found
    names.append(name)
    return _GONE


def _may_hold(model: BaseModel, field: str, value: Any) -> bool:
    try:
        type(model).__pydantic_validator__.validate_assignment(model.model_copy(), field, value)
    except ValidationError:
        return False
    return True
