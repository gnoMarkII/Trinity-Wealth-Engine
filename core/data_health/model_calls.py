"""Notes how a chat model answers. Apart from the rest because LangChain is slow to import."""
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from core.data_health.recorder import reason_of, report
from core.data_health.state import Outcome


class NoteModelHealth(BaseCallbackHandler):
    """Sees each answer of one model, also when a fallback model hides its failure."""

    def __init__(self, model_name: str) -> None:
        self._model = model_name

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        report("ai.models", Outcome.OK, self._model)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        report("ai.models", Outcome.FAILED, self._model, reason_of(error))
