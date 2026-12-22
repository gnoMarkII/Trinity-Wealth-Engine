"""Backend startup must not load heavy AI libraries that only some requests need."""
import json
import subprocess
import sys
from pathlib import Path

HEAVY_MODULES = (
    "torch", "transformers", "sentence_transformers", "chromadb",
    "langchain_openai", "langchain_anthropic", "langchain_google_genai",
)


def test_importing_the_api_does_not_load_heavy_ai_libraries():
    # A fresh process is required: other tests in this session may load them.
    code = (
        "import json, sys, api.main; "
        f"print('LOADED=' + json.dumps([m for m in {HEAVY_MODULES!r} if m in sys.modules]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    loaded = next(line for line in result.stdout.splitlines() if line.startswith("LOADED="))
    assert json.loads(loaded.removeprefix("LOADED=")) == []
