"""Writes one line per AI answer to data/ai_usage/<month>.jsonl, from any program without setting it up.

A trial script is often what costs the most, so nothing has to be turned on. Never raises: the answer
matters more than counting it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Optional

from filelock import FileLock

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
BANGKOK = timezone(timedelta(hours=7))
REAL, TRIAL = "real", "trial"
KIND_ENV = "AI_USAGE_KIND"
LOCK_SECONDS = 5.0
# Outside data/: a lock file comes and goes, and one that vanishes while it is copied fails the backup.
LOCK = Path(tempfile.gettempdir()) / "invest_agents_ai_usage.lock"
# Anything else that asks the AI is a trial.
APP_PROGRAMS = {
    "main.py", "cli/run_news_funnel.py", "scripts/refresh_search_index.py", "scripts/refresh_sector_rotation.py",
    "scripts/run_arena.py", "scripts/run_backend.py", "scripts/run_daily_macro_strategy.py",
}


@dataclass(frozen=True)
class Use:
    at: datetime
    kind: str
    task: str
    model: str
    tokens_in: Optional[int]  # with those read from the cache; None when the answer did not say
    tokens_out: Optional[int]  # with those spent on thinking
    cached: int = 0
    audio_in: int = 0

    @property
    def month(self) -> str:
        return self.at.astimezone(BANGKOK).strftime("%Y-%m")

    @property
    def day(self) -> str:
        return self.at.astimezone(BANGKOK).date().isoformat()


def kind_of(program: str) -> str:
    path = Path(program).resolve()
    if path.parent.name == "uvicorn" or path.stem == "uvicorn":
        return REAL
    return REAL if path.is_relative_to(ROOT) and path.relative_to(ROOT).as_posix() in APP_PROGRAMS else TRIAL


# Kept in the environment so that a script started by a trial, such as the economy report, counts as that trial.
os.environ.setdefault(KIND_ENV, kind_of(sys.argv[0] if sys.argv else ""))


def usage_dir() -> Path:
    return Path(os.getenv("AI_USAGE_DIR") or ROOT / "data" / "ai_usage")


def _count(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def note_use(model: str, task: str, tokens_in: Any, tokens_out: Any, cached: Any = 0, audio_in: Any = 0) -> None:
    try:
        use = Use(
            datetime.now(timezone.utc), TRIAL if os.getenv(KIND_ENV) == TRIAL else REAL, task, model.strip().removeprefix("models/"),
            _count(tokens_in), _count(tokens_out), _count(cached) or 0, _count(audio_in) or 0,
        )
        folder = usage_dir()
        folder.mkdir(parents=True, exist_ok=True)
        line = json.dumps({**asdict(use), "at": use.at.isoformat(timespec="seconds")}, ensure_ascii=False)
        # Windows does not append safely by itself when two programs write at once.
        with FileLock(LOCK, timeout=LOCK_SECONDS):
            with open(folder / f"{use.month}.jsonl", "a", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
    except Exception as exc:
        log.warning("[AI_USAGE] | %s not counted | %s", task, type(exc).__name__)


def note_google_answer(response: Any, model: str, task: str) -> None:
    """For the places that ask Google directly instead of through `get_llm`."""
    usage = getattr(response, "usage_metadata", None)
    count = lambda name: _count(getattr(usage, name, None))  # noqa: E731
    answered = count("candidates_token_count")
    details = getattr(usage, "prompt_tokens_details", None)
    audio = sum(
        _count(getattr(part, "token_count", None)) or 0
        for part in (details if isinstance(details, (list, tuple)) else ())
        if getattr(getattr(part, "modality", None), "value", "") == "AUDIO"
    )
    note_use(
        model, task, count("prompt_token_count"),
        None if answered is None else answered + (count("thoughts_token_count") or 0),
        count("cached_content_token_count"), audio,
    )
