"""A checked analysis for the readers that print hundreds of its figures: NotebookLM and the round table.

It reads like the saved report, section by section, but asking for a name that the section does not have raises instead
of answering "no value". Readers of a few figures take the ``AnalysisView`` instead.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, get_args

from pydantic import BaseModel

from schemas.micro_quant_schemas import QuantSignals


def _model_of(annotation: Any) -> Optional[type[BaseModel]]:
    for shape in (annotation, *get_args(annotation)):
        if isinstance(shape, type) and issubclass(shape, BaseModel):
            return shape
    return None


def _plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return Fields(type(value), value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return [_plain(item) for item in value] if isinstance(value, list) else value


class Fields(dict):
    """The figures of one section; empty, and still strict about names, when the analysis has no such section."""

    def __init__(self, shape: type[BaseModel], section: Optional[BaseModel] = None) -> None:
        super().__init__({name: _plain(getattr(section, name)) for name in shape.model_fields} if section else {})
        self._shape = shape

    def _check(self, name: str) -> None:
        if name not in self._shape.model_fields:
            raise KeyError(f"{self._shape.__name__} has no {name!r}")

    def __getitem__(self, name: str) -> Any:
        self._check(name)
        return super().__getitem__(name)

    def get(self, name: str, default: Any = None) -> Any:
        """The default also stands for a figure that is known to be missing, so that no text says "None"."""
        self._check(name)
        value = super().get(name)
        return default if value is None else value

    def section(self, name: str) -> "Fields":
        self._check(name)
        shape = _model_of(self._shape.model_fields[name].annotation)
        assert shape is not None, f"{name!r} is not a section"
        return super().get(name) or Fields(shape)


def fields_of(signals: Optional[QuantSignals]) -> Fields:
    return Fields(QuantSignals, signals)


def fields_of_detail(detail: Optional[Mapping[str, Any]]) -> Fields:
    """The figures in what the equity query gives for a stock; empty for a stock without an analysis."""
    raw = (detail or {}).get("quant_signals")
    return fields_of(QuantSignals.model_validate(raw) if raw else None)
