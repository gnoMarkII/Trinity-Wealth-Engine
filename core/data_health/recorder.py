"""Lets any code that reads a source say how it went. Nothing is kept until a sink is set, as in tests.

A reason is an error class or HTTP status only: messages can carry addresses, API keys or e-mail accounts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import wraps
from inspect import signature
import logging
from typing import Any, Callable, Optional, TypeVar
from urllib.error import HTTPError

from core.data_health.datasets import DATASETS, dataset_of_cache_key, missing_is_an_answer
from core.data_health.state import Outcome, Report

log = logging.getLogger(__name__)
MAX_REASON = 130  # characters
F = TypeVar("F", bound=Callable[..., Any])

_sink: Optional[Callable[[Report], None]] = None


def set_sink(sink: Optional[Callable[[Report], None]]) -> None:
    global _sink
    _sink = sink


def reason_of(exc: BaseException) -> str:
    """The HTTP status when there is one, else the class of the error that started it."""
    for _ in range(5):
        for holder in (getattr(exc, "response", None), exc):
            status = holder.code if isinstance(holder, HTTPError) else getattr(holder, "status_code", None)
            if isinstance(status, int):
                return f"HTTP {status}"
        if exc.__cause__ is None:
            break
        exc = exc.__cause__
    return type(exc).__name__


def report(dataset: str, outcome: Outcome, item: str = "", reason: str = "") -> None:
    """Never raises: reading the data matters more than noting how it went."""
    if _sink is None:
        return
    try:
        about = DATASETS[dataset]
        if outcome is Outcome.EMPTY and about.may_be_empty:
            return
        _sink(Report(dataset, outcome, datetime.now(timezone.utc), str(item).strip().upper()[:60], reason[:MAX_REASON]))
    except Exception as exc:
        log.warning("[DATA_HEALTH] | %s not noted | %s", dataset, type(exc).__name__)


def report_cached(key: str, outcome: Outcome, reason: str = "") -> None:
    """For the shared cache, whose keys start with the source: `fred:csv:DGS10`."""
    found = dataset_of_cache_key(key)
    if found is not None:
        report(found[0], outcome, found[1], reason)


def _is_empty(result: Any) -> bool:
    if result is None or getattr(result, "empty", False) is True:
        return True
    if isinstance(result, dict):
        result = tuple(result.values())  # Yahoo answers an unknown symbol with fields that hold nothing
    if isinstance(result, (list, tuple)):
        return all(_is_empty(value) for value in result)
    return isinstance(result, (str, bytes, set, frozenset)) and not result


class check:  # noqa: N801 - reads as a statement
    """`with check("equity.news", "AAPL") as c:` notes a failure and lets it through; otherwise the answer is good."""

    def __init__(self, dataset: str, item: str = "") -> None:
        self._dataset, self._item = dataset, item
        self._outcome, self._reason = Outcome.OK, ""

    def got(self, result: Any) -> Any:
        """Hand over what was read, so an empty answer is not taken for a good one."""
        self._outcome = Outcome.EMPTY if _is_empty(result) else Outcome.OK
        return result

    def failed(self, reason: str) -> None:
        self._outcome, self._reason = Outcome.FAILED, reason

    def __enter__(self) -> "check":
        return self

    def __exit__(self, exc_type: Any, exc: Optional[BaseException], tb: Any) -> None:
        if exc is not None:
            if not isinstance(exc, Exception):
                return
            self.failed(reason_of(exc))
            if self._reason == "HTTP 404" and self._item and missing_is_an_answer(self._dataset):
                self._outcome = Outcome.EMPTY  # the source works but has nothing under this name
        report(self._dataset, self._outcome, self._item, self._reason)


def watched(dataset: str, item: Optional[str] = None) -> Callable[[F], F]:
    """Note every call of a function that reads a source. `item` names the argument holding the symbol or series."""

    def wrap(function: F) -> F:
        position = list(signature(function).parameters).index(item) if item else -1

        @wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            name = ""
            if item:
                name = kwargs[item] if item in kwargs else args[position] if position < len(args) else ""
            with check(dataset, name if isinstance(name, str) else "") as c:
                return c.got(function(*args, **kwargs))

        return call  # type: ignore[return-value]

    return wrap
