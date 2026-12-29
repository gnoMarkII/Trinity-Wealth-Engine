"""Counts what a chat model uses. Apart from the rest because LangChain is slow to import."""
from typing import Any, Optional

from langchain_core.callbacks import BaseCallbackHandler

from core.ai_usage.recorder import note_use


def _usages(response: Any) -> list[dict[str, Any]]:
    messages = [getattr(answer, "message", None) for answers in getattr(response, "generations", ()) for answer in answers]
    return [usage for message in messages if (usage := getattr(message, "usage_metadata", None))]


class NoteModelUse(BaseCallbackHandler):
    """Sees each answer of one model, also of a fallback model and of an answer that could not be read."""

    def __init__(self, model_name: str, task: str) -> None:
        self._model, self._task = model_name, task

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self._note(_usages(response))

    def on_llm_error(self, error: BaseException, *, response: Optional[Any] = None, **kwargs: Any) -> None:
        if usages := _usages(response):  # broke off while answering
            self._note(usages)

    def _note(self, usages: list[dict[str, Any]]) -> None:
        if not usages:
            note_use(self._model, self._task, None, None)
            return
        details = [usage.get("input_token_details") or {} for usage in usages]
        note_use(
            self._model, self._task,
            sum(usage.get("input_tokens") or 0 for usage in usages),
            sum(usage.get("output_tokens") or 0 for usage in usages),
            sum(detail.get("cache_read") or 0 for detail in details),
            sum(detail.get("audio") or 0 for detail in details),
        )
