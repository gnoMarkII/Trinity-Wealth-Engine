"""Asks the language model on behalf of an AI contestant."""
from __future__ import annotations

from decimal import Decimal
import json
import logging
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Type

from pydantic import BaseModel, Field

from application.arena.ports import AiAnswer, AiSetup, AiUnavailableError
from core.llm_factory import classify_llm_exception, detect_provider, get_llm
from core.model_registry import get_model_name
from core.prompt_harness import get_harness
from core.security import redact_for_egress

log = logging.getLogger(__name__)

SPENDING = {"google": " ที่ https://aistudio.google.com/spend"}  # by provider: where the user sees the limit

SCHOOLS = ("value", "growth", "quality", "macro")


class _Shortlist(BaseModel):
    symbols: List[str] = Field(description="Tickers, best first")


class _Cite(BaseModel):
    name: str = Field(description="Name of the value")
    value: float = Field(description="Its number, copied exactly")


class _Note(BaseModel):
    symbol: str
    for_: str = Field(alias="for")
    against: str
    news: str
    view: Literal["want", "maybe", "reject"]
    moat: Literal["wide", "narrow", "none", "unclear"]
    moat_from: List[Literal["brand", "switching", "network", "cost", "licence"]]
    moat_why: str
    moat_cites: List[_Cite]


class _Open(BaseModel):
    symbol: str
    topic: Literal["valuation", "statements", "estimates", "insiders", "peers"]


class _Notes(BaseModel):
    notes: List[_Note]
    open: List[_Open]


class _Pick(BaseModel):
    symbol: str
    weight_pct: float
    reason: str
    cites: List[_Cite]


class _Draft(BaseModel):
    picks: List[_Pick]
    favourite: str
    tease: str


class _Comment(BaseModel):
    symbol: str
    stance: Literal["for", "against"]
    text: str
    cites: List[_Cite]


class _Comments(BaseModel):
    comments: List[_Comment]


class _Change(BaseModel):
    symbol: str
    school: str
    why: str


class _Reply(BaseModel):
    symbol: str
    school: str = Field(description="Who made the objection")
    text: str
    cites: List[_Cite]
    convinced: bool


class _Final(BaseModel):
    replies: List[_Reply] = Field(description="One to each of must_answer")
    keep_draft: bool
    picks: List[_Pick]
    favourite: str
    changes: List[_Change]


class _Adjusted(BaseModel):
    symbol: str
    to_weight_pct: float = Field(description="New weight of the whole position; 0 sells all of it")
    why: str
    cites: List[_Cite]


class _Touched(BaseModel):
    symbol: str
    effect: Literal["worse", "better", "none"]
    how: str


class _Event(BaseModel):
    touched: List[_Touched]  # first, so that it is thought about before anything is decided
    changes: List[_Adjusted] = Field(description="Empty when nothing is changed")
    why: str


TASKS: Dict[str, Type[BaseModel]] = {
    "shortlist": _Shortlist, "notes": _Notes, "draft": _Draft, "comment": _Comments, "final": _Final,
    "event": _Event,
}


REDO = "Give the whole answer again with every point put right."
REDO_OF = {
    "shortlist": "The stocks you named that are in the table are kept. Answer with additional ones only: go through the open "
    "sectors one by one and take what suits your school best there from the table.",
}


def _as_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=_plain)


def _plain(value: Any) -> Any:
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral() else float(value)
    raise TypeError(type(value).__name__)


def _advice(code: str, model: str) -> str:
    if code == "LLM_RATE_LIMITED":
        return f"โควตาหรือเพดานงบของ AI เต็ม ตรวจได้{SPENDING.get(detect_provider(model), 'ที่หน้าบัญชีของผู้ให้บริการ')}"
    if code in {"LLM_MISSING_KEY", "LLM_AUTH_FAILED"}:
        return "API key ของ AI ใช้ไม่ได้ ตรวจใน .env"
    return ""


class LlmContestants:
    def setup(self) -> AiSetup:
        harness = get_harness("arena")
        names = [f"{name}.md" for name in ("common", *SCHOOLS, *TASKS)]
        return AiSetup(get_model_name("arena"), {name: harness.get_skill_text(name, strict=False) for name in names})

    def ask(
        self, setup: AiSetup, school: str, task: str, data: Mapping[str, Any], rejected: Optional[AiAnswer] = None
    ) -> Tuple[Mapping[str, Any], Optional[str]]:
        system = "\n\n".join(setup.prompts[f"{name}.md"] for name in ("common", school, task))
        messages: List[Tuple[str, str]] = [("system", system), ("human", self._outgoing(data))]
        if rejected is not None:
            messages += [
                ("ai", self._outgoing(rejected.content)),
                ("human", self._outgoing({
                    "your_answer_was_not_accepted_because": list(rejected.problems),
                    "do": REDO_OF.get(task, REDO),
                })),
            ]
        # No fallback: another model in the middle of a season would be another contestant.
        try:
            llm = get_llm(detect_provider(setup.model), setup.model, temperature=0.0, task="arena")
            reply = llm.with_structured_output(TASKS[task], include_raw=True).invoke(messages)
        except Exception as exc:
            code, _ = classify_llm_exception(exc)
            raise AiUnavailableError(code, _advice(code, setup.model)) from exc
        model = (getattr(reply["raw"], "response_metadata", None) or {}).get("model_name")
        parsed = reply["parsed"]
        if parsed is None:
            log.warning("[ARENA AI] | %s %s | answer could not be read", school, task)
            return {}, model
        return parsed.model_dump(by_alias=True), model

    @staticmethod
    def _outgoing(data: Any) -> str:
        """JSON, in which the filter leaves every number as it is."""
        text, changed = redact_for_egress(_as_json(data))
        if changed:
            log.warning("[ARENA AI] | something private was taken out of the data")
        return text
