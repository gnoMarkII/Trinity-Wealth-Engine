"""Work out a stock analysis again without the network, from the answers the outside gave the first time.

Used to prove that moving code around changes no figure: two live runs never agree, because prices and exchange rates
move between them. The outside functions are swapped wherever a module holds them, so a caller may move to another file.
This module writes nothing; ``replay_equity_calculation.py`` keeps the recordings. It looks through the loaded modules, which
code of the application may not do, so it stays here.
"""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import hashlib
import importlib
import inspect
import json
import pickle
import sys
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple
import zlib

from pydantic import BaseModel

OUTSIDE: Tuple[str, ...] = (
    "tools.market.asset_resolver:resolve_asset",
    "tools.market.financial_autopsy:get_financial_autopsy",
    "tools.market.quant_engine:_get_price_history",
    "tools.market.latest_price:get_latest_price",
    "tools.market.fx_quote:fetch_fx_close",
    "tools.market.peer_valuation:fetch_peer_metrics",
    "tools.market.earnings_momentum:fetch_earnings_revision_data",
    "tools.market.ownership:compute_smart_money_flags",
    "tools.market.ownership:compute_canonical_insider_conviction",
    "tools.market.pit_fundamentals_ledger:compute_pit_multiple_bands",
    "tools.market.guidance_engine:extract_verified_earnings_guidance",
    "tools.market.adapters.transcript_vault_adapter:read_promise_ledger_if_present",
    "tools.market.equity_rules_engine:load_latest_macro_regime_context",
    "tools.macro.evaluation:load_latest_macro_observables",
)
COMPANY_DATA = "tools.market.company_data.bootstrap:get_company_data"
# These have to be there before the clock is stopped, also those that an analysis imports on its way.
IMPORTED_FIRST = (
    "tools.market.equity_quant_tool", "tools.market.evidence_manifest_builder", "tools.market.evidence_store",
    "core.promise_check.scoring",
)
OUR_PACKAGES = ("agents", "api", "application", "core", "schemas", "tools", "validators")
CHANGES_EVERY_RUN = frozenset({"analysis_run_id", "run_id"})


class NotRecorded(LookupError):
    """The calculation asked the outside something it did not ask when the recording was made."""


@dataclass
class Recording:
    ticker: str
    market: str
    at: datetime
    answers: Dict[str, bytes] = field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None

    def to_bytes(self) -> bytes:
        # Without this class itself: a recording has to open after a file has moved.
        return zlib.compress(pickle.dumps(vars(self)))

    @classmethod
    def from_bytes(cls, kept: bytes) -> Recording:
        return cls(**pickle.loads(zlib.decompress(kept)))


Ask = Callable[[str, Callable[..., Any], tuple, dict], Any]
_ask: ContextVar[Optional[Ask]] = ContextVar("ask_the_outside", default=None)


def _key(name: str, function: Callable[..., Any], args: tuple, kwargs: dict) -> str:
    bound = inspect.signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    words = repr([(k, v) for k, v in bound.arguments.items() if k != "history_getter"])
    return f"{name}|{words if len(words) < 200 else hashlib.sha256(words.encode()).hexdigest()}"


def _ask_the_outside(_name: str, function: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    return function(*args, **kwargs)


def recorder(answers: Dict[str, bytes], source: Ask = _ask_the_outside) -> Ask:
    """Pass every question on and keep the answer, also when it is an error."""
    def ask(name: str, function: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
        key = _key(name, function, args, kwargs)
        # What the outside function asks on its own is part of its answer.
        token = _ask.set(None)
        try:
            kept: Tuple[bool, Any] = (True, source(name, function, args, kwargs))
        except Exception as exc:
            kept = (False, f"{type(exc).__name__}: {exc}")
        finally:
            _ask.reset(token)
        answers[key] = pickle.dumps(kept)
        return _unpack(answers[key])
    return ask


def player(answers: Mapping[str, bytes]) -> Ask:
    def ask(name: str, function: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
        key = _key(name, function, args, kwargs)
        if key not in answers:
            raise NotRecorded(key)
        return _unpack(answers[key])
    return ask


def _unpack(kept: bytes) -> Any:
    fine, answer = pickle.loads(kept)
    if not fine:
        raise RuntimeError(answer)
    return _with_new_fields(answer)


def _with_new_fields(answer: Any) -> Any:
    """A model that was kept before one of its fields existed gets the value the field has when nothing is known."""
    if isinstance(answer, BaseModel):
        for name, about in type(answer).model_fields.items():
            if name not in vars(answer):
                vars(answer)[name] = about.get_default(call_default_factory=True)
            _with_new_fields(vars(answer)[name])
    return answer


def _find(path: str) -> Callable[..., Any]:
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def _swapped(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        ask = _ask.get()
        return function(*args, **kwargs) if ask is None else ask(name, function, args, kwargs)
    return call


def _swapped_company_data(function: Callable[[], Any]) -> Callable[[], Any]:
    def call() -> Any:
        ask, service = _ask.get(), function()
        if ask is None:
            return service

        class Store:
            @staticmethod
            def get(symbol: str, part: Any) -> Any:
                return ask("company_data", service.get, (symbol, part), {})
        return Store()
    return call


def _stopped_clock(at: datetime) -> Dict[type, type]:
    class Same(type):
        def __instancecheck__(cls, thing: Any) -> bool:
            return isinstance(thing, cls.__mro__[1])

    class StoppedDatetime(datetime, metaclass=Same):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return at.astimezone(tz) if tz else at.astimezone().replace(tzinfo=None)

    class StoppedDate(date, metaclass=Same):
        @classmethod
        def today(cls) -> date:
            return at.astimezone().date()

    return {datetime: StoppedDatetime, date: StoppedDate}


@contextlib.contextmanager
def outside_swapped(at: datetime) -> Iterator[None]:
    """Stop the clock and put every outside function of this process behind the question of who is asking."""
    for name in IMPORTED_FIRST:
        importlib.import_module(name)
    instead: List[Tuple[Any, Any]] = [(f := _find(path), _swapped(path.split(":")[1], f)) for path in OUTSIDE]
    data = _find(COMPANY_DATA)
    instead += [(data, _swapped_company_data(data)), *_stopped_clock(at).items()]
    by_id = {id(old): new for old, new in instead}
    changed: List[Tuple[Any, str, Any]] = []
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] not in OUR_PACKAGES or module is None:
            continue
        for attribute, value in list(vars(module).items()):
            if id(value) in by_id:
                changed.append((module, attribute, value))
                setattr(module, attribute, by_id[id(value)])
    try:
        yield
    finally:
        for module, attribute, value in changed:
            setattr(module, attribute, value)


def calculate(ticker: str, market: str, ask: Ask) -> Dict[str, Any]:
    """One analysis with the outside answered by ``ask``. Only inside ``outside_swapped``."""
    from tools.market.equity_quant_tool import compute_equity_quant_signals

    token = _ask.set(ask)
    try:
        return json.loads(compute_equity_quant_signals.func(ticker, market))
    finally:
        _ask.reset(token)


def record(ticker: str, market: str, at: datetime) -> Recording:
    made = Recording(ticker, market, at.astimezone(timezone.utc))
    made.result = calculate(ticker, market, recorder(made.answers))
    return made


def replay(kept: Recording) -> Dict[str, Any]:
    return calculate(kept.ticker, kept.market, player(kept.answers))


def differences(before: Any, after: Any, where: str = "") -> List[str]:
    """Every place where two results are not the same, down to the last digit and the order of a list."""
    if isinstance(before, dict) and isinstance(after, dict):
        found: List[str] = []
        for name in [*before, *(n for n in after if n not in before)]:
            if name in CHANGES_EVERY_RUN:
                continue
            if name not in before or name not in after:
                found.append(f"{where}/{name}: only {'before' if name in before else 'after'}")
            else:
                found += differences(before[name], after[name], f"{where}/{name}")
        return found
    if isinstance(before, list) and isinstance(after, list) and len(before) == len(after):
        return [line for i, (a, b) in enumerate(zip(before, after)) for line in differences(a, b, f"{where}/{i}")]
    return [] if type(before) is type(after) and before == after else [f"{where}: {str(before)[:80]} -> {str(after)[:80]}"]
