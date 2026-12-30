"""Made-up analyses for tests, in the shape the program really saves.

A test names only the figures it is about; whatever else the saved shape requires is filled in. A name that a real
analysis does not have fails the test instead of being read as "no value".
"""
from __future__ import annotations

from typing import Any, Literal, Mapping, Union, get_args, get_origin

from pydantic import BaseModel

from core.equity_analytics.analysis_view import AnalysisView, view_of
from schemas.micro_quant_schemas import MicroQuantOutput, QuantSignals
from tools.market.analysis_reader import read_report

_REQUIRED = {str: "-", float: 0.0, int: 0, bool: False}
_WHEN = "2026-12-01T00:00:00+00:00"


def _anything(shape: Any) -> Any:
    if isinstance(shape, type) and issubclass(shape, BaseModel):
        return _filled(shape, {})
    return get_args(shape)[0] if get_origin(shape) is Literal else _REQUIRED.get(shape, [])


def _filled(shape: Any, value: Any) -> Any:
    if get_origin(shape) in (Union, type(int | None)):
        shape = next(arg for arg in get_args(shape) if arg is not type(None))
    if isinstance(value, Mapping) and get_origin(shape) is dict:
        return {key: _filled(get_args(shape)[1], item) for key, item in value.items()}
    if isinstance(value, (list, tuple)) and get_origin(shape) is list:
        return [_filled(get_args(shape)[0], item) for item in value]
    if not (isinstance(value, Mapping) and isinstance(shape, type) and issubclass(shape, BaseModel)):
        return value
    fields = shape.model_fields
    unknown = set(value) - set(fields)
    assert not unknown, f"{shape.__name__} has no {sorted(unknown)}"
    missing = {n: _anything(f.annotation) for n, f in fields.items() if f.is_required() and n not in value}
    return {**missing, **{name: _filled(fields[name].annotation, item) for name, item in value.items()}}


def raw_signals(ticker: str = "ACME", market: str = "US", **figures: Any) -> dict[str, Any]:
    return _filled(QuantSignals, {"ticker": ticker, "market": market, "evaluated_at": _WHEN, **figures})


def signals(ticker: str = "ACME", market: str = "US", **figures: Any) -> QuantSignals:
    return QuantSignals.model_validate(raw_signals(ticker, market, **figures))


def view(ticker: str = "ACME", market: str = "US", **figures: Any) -> AnalysisView:
    """What a reader gets that has only the figures of today, without a saved report."""
    return view_of(signals(ticker, market, **figures))


def raw_report(
    ticker: str = "ACME", market: str = "US", analysis_date: str = "2026-12-01", quant_signals: Mapping[str, Any] | None = None,
    **parts: Any,
) -> dict[str, Any]:
    return _filled(MicroQuantOutput, {
        "ticker": ticker, "market": market, "analysis_date": analysis_date,
        "quant_signals": raw_signals(**{"ticker": ticker, "market": market, **(quant_signals or {})}),
        "sentiment_context": {"evaluated_at": _WHEN}, **parts,
    })


def report(ticker: str = "ACME", market: str = "US", **parts: Any) -> AnalysisView:
    """What the readers of saved reports get."""
    return read_report(raw_report(ticker, market, **parts))


def views(saved: Mapping[str, Mapping[str, Any]]) -> dict[str, AnalysisView]:
    """The store of saved reports: symbol -> parts of its report."""
    found = {}
    for symbol, parts in saved.items():
        market = "TH" if symbol.endswith(".BK") else "US"
        found[symbol] = report(**{"ticker": symbol, "market": market, **parts})
    return found
