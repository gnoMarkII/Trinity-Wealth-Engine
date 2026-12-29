"""Every place that asks an AI must say for which job, so the monthly costs miss nothing."""
import ast
from pathlib import Path

from core.ai_usage.tasks import LABELS

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ("agents", "api", "application", "cli", "core", "schemas", "scripts", "tools", "validators")
FACTORY = "core/llm_factory.py"
MODEL_CLASSES = {"ChatGoogleGenerativeAI", "ChatAnthropic", "ChatOpenAI", "GoogleGenerativeAIEmbeddings", "init_chat_model"}


def _name(call: ast.Call) -> str:
    return getattr(call.func, "attr", getattr(call.func, "id", ""))


def _problems(path: str, tree: ast.AST) -> list[str]:
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    counted = any(_name(call) == "note_google_answer" for call in calls)
    found = []
    for call in calls:
        name, tasks = _name(call), [k.value for k in call.keywords if k.arg == "task"]
        if name == "get_llm" and not tasks:
            found.append(f"{path}:{call.lineno} get_llm without task")
        if name in {"get_llm", "invoke_structured_llm", "_get_cached_llm"}:
            found += [
                f"{path}:{call.lineno} unknown task {task.value!r}"
                for task in tasks if isinstance(task, ast.Constant) and task.value not in LABELS
            ]
        if name in {"generate_content", "generate_content_stream", "embed_content"} and not counted:
            found.append(f"{path}:{call.lineno} asks Google without note_google_answer")
        if name in MODEL_CLASSES and path != FACTORY:
            found.append(f"{path}:{call.lineno} builds a model outside {FACTORY}")
    return found


def test_every_ai_call_names_its_job():
    problems, seen = [], 0
    for folder in FOLDERS:
        for file in (ROOT / folder).rglob("*.py"):
            source = file.read_text(encoding="utf-8-sig")
            if "llm" in source or "generate_content" in source or "Chat" in source or "Embeddings" in source:
                tree = ast.parse(source)
                seen += sum(isinstance(n, ast.Call) and _name(n) == "get_llm" for n in ast.walk(tree))
                problems += _problems(file.relative_to(ROOT).as_posix(), tree)
    assert seen > 10
    assert not problems, "\n".join(problems)


def test_a_call_without_a_job_is_found():
    assert _problems("x.py", ast.parse("get_llm('google', 'm')"))
    assert _problems("x.py", ast.parse("get_llm('google', 'm', task='nonsense')"))
    assert _problems("x.py", ast.parse("client.models.generate_content(model='m')"))
    assert not _problems("x.py", ast.parse("get_llm('google', 'm', task='arena')"))
