"""Every API route has a caller on the web pages, or stands here with the reason it is kept."""
import re
from functools import lru_cache
from pathlib import Path

from api.main import app

WEB = Path(__file__).resolve().parents[2] / "web" / "src"

KEPT_WITHOUT_A_WEB_CALLER = {
    "GET /health": "tells a monitoring program that the server is up",
    "GET /api/thesis/catalyst-exceptions": "the list that the review route next to it answers",
    "GET /api/health/components": "read by hand when something is down",
    "GET /api/debug/models": "read by hand to see which AI models are set",
    "POST /api/knowledge/writes": "for programs that write notes through the one safe entrance",
    "GET /api/knowledge/writes/{command_id}": "the answer to a write above",
    "POST /api/investor/essence/sessions/{session_id}/clarification": "the interview's spare step",
    "POST /api/manager/sandbox/skills/{skill_name}/pin": "looking after saved skills by hand",
    "POST /api/manager/sandbox/skills/{skill_name}/restore": "looking after saved skills by hand",
    "POST /api/portfolio/pvd/notebooklm/exports/{export_id}/retry": "sends a failed export again",
}


@lru_cache(maxsize=1)
def _web_text() -> str:
    files = [
        p for p in WEB.rglob("*.ts*")
        if "generated" not in p.name and ".test." not in p.name and "__tests__" not in p.parts and "test" not in p.parts
    ]
    text = "\n".join(p.read_text(encoding="utf-8") for p in files)
    inner = re.compile(r"\$\{[^{}]*\}")
    while inner.search(text):
        text = inner.sub("{}", text)
    return text


def _is_called(path: str) -> bool:
    shape = re.sub(r"\{[^}]*\}", "{}", path)
    return any(
        re.search(re.escape(form) + r"(?![\w/-])", _web_text()) for form in (shape, shape.removeprefix("/api"))
    )


def _routes() -> dict[str, str]:
    return {
        f"{method.upper()} {path}": path
        for path, methods in app.openapi()["paths"].items()
        for method in methods
    }


def test_every_route_is_called_or_kept_for_a_reason():
    unused = {name for name, path in _routes().items() if not _is_called(path)}
    assert unused - set(KEPT_WITHOUT_A_WEB_CALLER) == set(), "remove the route, or write down why it stays"


def test_no_exception_is_left_over():
    routes = _routes()
    left_over = {name for name in KEPT_WITHOUT_A_WEB_CALLER if name not in routes or _is_called(routes[name])}
    assert left_over == set()
