from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
import json
import subprocess
import sys
from types import SimpleNamespace

from google.genai import types
from pydantic import BaseModel
import pytest

from core import llm_factory
from core.ai_usage import recorder
from core.ai_usage.prices import cost_of
from core.ai_usage.recorder import REAL, ROOT, TRIAL, Use, kind_of, note_google_answer, note_use
from core.ai_usage.summary import add_up
from core.ai_usage.tasks import LABELS, OTHER, task_of_env
from core.model_registry import REGISTRY
from scripts.show_ai_costs import as_text
from tools.archivist.scheduled_backup import SKIPPED_DATA
from tools.telemetry.ai_costs import AiCostLog

LITE = "gemini-3.5-flash-lite"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_USAGE_DIR", str(tmp_path / "usage"))
    return tmp_path / "usage"


def written(folder):
    return [json.loads(line) for path in sorted(folder.glob("*.jsonl")) for line in path.read_text("utf-8").splitlines()]


def use(tokens_in=1_000_000, tokens_out=0, model=LITE, at="2026-12-30T05:00:00+00:00", **more):
    return Use(datetime.fromisoformat(at), more.pop("kind", REAL), more.pop("task", "arena"), model, tokens_in, tokens_out, **more)


@pytest.mark.parametrize("a_use, dollars", [
    (use(), "0.30"),
    (use(0, 1_000_000), "2.50"),
    (use(1_000_000, 0, cached=400_000), "0.192"),
    (use(1_000_000, 0, "gemini-3.1-flash-lite", audio_in=500_000), "0.375"),
    (use(200_000, 1_000, "gemini-3.1-pro-preview"), "0.412"),
    (use(200_001, 0, "gemini-3.1-pro-preview"), "0.800004"),
    (use(0, 1_000_000, "gemini-3.8-flash", "2026-12-31T23:59:59+00:00"), "3.75"),
    (use(0, 1_000_000, "gemini-3.8-flash", "2027-01-01T00:00:00+00:00"), "7.50"),
    (use(1_000, 1_000, "openai/gpt-oss-120b:free"), "0"),
])
def test_an_answer_costs_what_the_price_list_says(a_use, dollars):
    assert cost_of(a_use) == Decimal(dollars)


@pytest.mark.parametrize("a_use", [use(model="new-model"), use(None, 5), use(5, None)])
def test_an_unknown_price_or_count_is_not_taken_for_free(a_use):
    assert cost_of(a_use) is None
    total = add_up("2026-12", [a_use]).total
    assert (total.cost, total.calls, total.unpriced_calls) == (0, 1, 1)


def test_a_month_is_added_up_by_job_model_and_thai_day():
    costs = add_up("2026-12", [
        use(task="economist"), use(task="allocator", at="2026-12-30T17:30:00+00:00"),
        use(0, 1_000_000, kind=TRIAL), use(task="made-up", model="new-model"),
    ])
    assert (costs.total.real, costs.total.trial, costs.total.cost) == (Decimal("0.60"), Decimal("2.50"), Decimal("3.10"))
    assert [(t.name, t.calls) for t in costs.by_task] == [(LABELS["arena"], 1), (LABELS["economist"], 2), (LABELS[OTHER], 1)]
    assert [t.name for t in costs.by_model] == [LITE, "new-model"]
    assert [(t.name, t.calls) for t in costs.by_day] == [("2026-12-30", 3), ("2026-12-31", 1)]


def test_what_is_noted_can_be_read_back_and_a_broken_line_is_counted(folder):
    note_use(f"models/{LITE}", "arena", 1000, 200, 100)
    month = AiCostLog().months()[0]
    with open(folder / f"{month}.jsonl", "a", encoding="utf-8") as stream:
        stream.write('{"at": "2026-12-\n[]\n{"at": "2026-12-30T05:00:00", "kind": 1}\n')
    costs = AiCostLog().read(month)
    assert (costs.total.calls, costs.total.tokens_in, costs.unreadable_lines) == (1, 1000, 3)
    assert costs.by_model[0].name == LITE
    assert set(written_first(folder)) == {"at", "kind", "task", "model", "tokens_in", "tokens_out", "cached", "audio_in"}
    text = as_text(costs)
    assert LABELS["arena"] in text and "อ่านบันทึกไม่ได้ 3 บรรทัด" in text


def written_first(folder):
    return json.loads(next(folder.glob("*.jsonl")).read_text("utf-8").splitlines()[0])


def test_a_month_without_notes_is_empty_and_a_wrong_month_is_refused(folder):
    assert AiCostLog().read("2020-01").total.calls == 0
    with pytest.raises(ValueError):
        AiCostLog().read("../secrets")


def test_the_month_follows_thai_time():
    last_evening = Use(datetime(2026, 12, 31, 17, 30, tzinfo=timezone.utc), REAL, "arena", LITE, 1, 1)
    assert (last_evening.month, last_evening.day) == ("2027-01", "2027-01-01")


def test_not_being_able_to_write_does_not_stop_the_answer(tmp_path, monkeypatch, caplog):
    (tmp_path / "file").write_text("in the way")
    monkeypatch.setenv("AI_USAGE_DIR", str(tmp_path / "file"))
    note_use(LITE, "arena", 1, 1)
    assert "arena not counted" in caplog.text


@pytest.mark.parametrize("program, kind", [
    (ROOT / "scripts" / "run_backend.py", REAL),
    (ROOT / "scripts" / "run_daily_macro_strategy.py", REAL),
    (ROOT / ".venv" / "Lib" / "site-packages" / "uvicorn" / "__main__.py", REAL),
    (ROOT / "scripts" / "check_arena_ai.py", TRIAL),
    (ROOT / "scratch" / "run_backend.py", TRIAL),
    ("C:/elsewhere/try.py", TRIAL),
    ("", TRIAL),
])
def test_only_programs_of_the_app_are_real_use(program, kind):
    assert kind_of(str(program)) == kind


def test_programs_writing_at_once_and_started_by_a_trial(folder):
    code = "from core.ai_usage.recorder import note_use\nfor n in range(40): note_use('m', 'arena', n, 1)"
    running = [subprocess.Popen([sys.executable, "-c", code], cwd=ROOT) for _ in range(3)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: note_use("m", "arena", n, 1), range(40)))
    assert [p.wait(60) for p in running] == [0, 0, 0]
    assert [path.suffix for path in folder.iterdir()] == [".jsonl"]  # nothing that could vanish during a backup
    lines = written(folder)
    assert len(lines) == 160
    assert {line["kind"] for line in lines} == {TRIAL}


def test_every_model_slot_has_a_name_people_know():
    assert set(REGISTRY) - {"fallback"} <= set(LABELS)
    assert task_of_env("ARENA_MODEL") == "arena"
    assert task_of_env("NOT_A_SLOT") == OTHER


def google_says(text="ok", thoughts=7, usage=True):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]), finish_reason="STOP")],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100, candidates_token_count=20, thoughts_token_count=thoughts,
            total_token_count=120 + (thoughts or 0), cached_content_token_count=30,
        ) if usage else None,
    )


@pytest.fixture
def google(monkeypatch, folder):
    """The real chat model with only the call to Google replaced."""
    from google.genai.models import Models

    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    answers = SimpleNamespace(next=google_says())

    def generate(self, **kwargs):
        if isinstance(answers.next, Exception):
            raise answers.next
        return answers.next

    def stream(self, **kwargs):
        first = google_says("o", None)
        first.usage_metadata.candidates_token_count, first.usage_metadata.total_token_count = 5, 105
        yield first
        yield google_says("k")

    monkeypatch.setattr(Models, "generate_content", generate)
    monkeypatch.setattr(Models, "generate_content_stream", stream)
    return answers


class Reply(BaseModel):
    word: str


def test_each_way_of_asking_is_counted_once_with_thinking(google, folder):
    llm = llm_factory.get_llm("google", LITE, task="arena")
    llm.invoke("hi")
    llm.batch(["a", "b"])
    "".join(chunk.content for chunk in llm.stream("hi"))
    google.next = google_says("not json")
    assert llm.with_structured_output(Reply, include_raw=True).invoke("hi")["parsed"] is None
    lines = written(folder)
    assert len(lines) == 5
    assert {(x["model"], x["task"], x["tokens_in"], x["tokens_out"], x["cached"]) for x in lines} == {(LITE, "arena", 100, 27, 30)}


def test_the_text_is_never_kept(google, folder):
    google.next = google_says("the secret answer")
    llm_factory.get_llm("google", LITE, task="arena").invoke("the secret question")
    assert "secret" not in next(folder.glob("*.jsonl")).read_text("utf-8")


def test_an_answer_without_counts_is_noted_as_unknown_and_a_failure_is_not(google, folder):
    llm = llm_factory.get_llm("google", LITE, task="arena")
    google.next = google_says(usage=False)
    llm.invoke("hi")
    google.next = ValueError("refused")
    with pytest.raises(Exception):
        llm.invoke("hi")
    assert [(x["tokens_in"], x["tokens_out"]) for x in written(folder)] == [(None, None)]


def test_the_job_follows_the_slot_of_the_model(google, folder):
    llm_factory.get_chat_model("EQUITY_SYNTHESIZER_MODEL").invoke("hi")
    google.next = google_says('{"word": "x"}')
    llm_factory.invoke_structured_llm(Reply, "NEWS_FUNNEL_TRIAGE_MODEL", ["hi"], provider="google")
    llm_factory.invoke_structured_llm(Reply, "NEWS_FUNNEL_TRIAGE_MODEL", ["hi"], provider="google", task="news_digest")
    assert [x["task"] for x in written(folder)] == ["equity_synthesizer", "news_triage", "news_digest"]


def test_a_fallback_model_is_counted_under_its_own_name(google, folder, monkeypatch):
    monkeypatch.setattr(llm_factory, "FALLBACK_MODEL", "gemini-3.1-flash-lite")
    llm = llm_factory.get_llm("google", LITE, use_fallback=True, task="manager")
    from google.genai.models import Models

    def only_the_second(self, *, model, **kwargs):
        if LITE in model:
            raise ValueError("refused")
        return google_says()

    monkeypatch.setattr(Models, "generate_content", only_the_second)
    llm.invoke("hi")
    assert [(x["model"], x["task"]) for x in written(folder)] == [("gemini-3.1-flash-lite", "manager")]


def test_direct_answers_of_google_are_counted_with_their_sound(folder):
    answer = google_says()
    answer.usage_metadata.prompt_tokens_details = [
        types.ModalityTokenCount(modality="AUDIO", token_count=60), types.ModalityTokenCount(modality="TEXT", token_count=40),
    ]
    note_google_answer(answer, LITE, "extractor")
    note_google_answer(SimpleNamespace(), LITE, "extractor")
    first, second = written(folder)
    assert (first["tokens_in"], first["tokens_out"], first["cached"], first["audio_in"]) == (100, 27, 30, 60)
    assert (second["tokens_in"], second["tokens_out"]) == (None, None)


def test_the_tests_never_write_where_the_app_does():
    assert not recorder.usage_dir().resolve().is_relative_to(ROOT)


def test_the_weekly_backup_holds_the_notes(monkeypatch):
    monkeypatch.delenv("AI_USAGE_DIR")
    folder = recorder.usage_dir().relative_to(ROOT / "data")
    assert folder.parts[0] not in SKIPPED_DATA
