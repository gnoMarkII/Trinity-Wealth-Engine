"""Every file that reads an outside source must say how it went, so the data status page misses nothing."""
import ast
from pathlib import Path
import re

from core.data_health.datasets import CACHE_KEYS, DATASETS, PAGES, dataset_of_cache_key

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ("agents", "api", "application", "cli", "core", "schemas", "tools")
CACHED_ADAPTERS = "tools/market/terminal_v2/adapters/"

# Reaching any of these means the file can read the network.
NETWORK = {
    "aiohttp", "anthropic", "curl_cffi", "ddgs", "duckduckgo_search", "edgar", "feedparser", "fredapi",
    "google.genai", "google.generativeai", "http.client", "httpx", "imaplib", "langchain_google_genai", "newspaper",
    "openai", "playwright", "poplib", "requests", "tavily", "tools.market.yahoo_session", "trafilatura",
    "urllib.request", "urllib3", "websocket", "websockets", "yfinance", "youtube_transcript_api", "yt_dlp",
}

# Files that reach the network and say nothing themselves, with the reason.
REPORTED_ELSEWHERE = {
    "tools/market/bis_bulk_file.py": "tools/macro/adapters/bis_th_cpi_adapter.py",
    "core/llm_factory.py": "core/data_health/model_calls.py",
    "tools/macro/adapters/economic_calendar_adapter.py": "application/macro/economic_calendar_service.py",
    "tools/market/adapters/sec_frames_adapter.py": "application/equity/screener_service.py",
    "tools/market/adapters/yahoo_screener_adapter.py": "application/equity/screener_service.py",
    "tools/market/financials/adapters/thai_set_provider.py": "tools/market/financials/service.py",
    "api/dependencies.py": "tools/market/adapters/equity_research.py",
}
NOT_A_SOURCE = {
    "core/discord_notifier.py": "sends a message, reads nothing",
    "tools/content/earnings_call/adapters/llm_adapter.py": "only names the errors of the model client",
    "tools/knowledge/core.py": "only names the errors of the model client",
    "tools/macro/evaluation.py": "imports left from a split; calls nothing",
    "tools/macro/parsers.py": "imports left from a split; calls nothing",
    "tools/market/adapters/promise_extractor_adapter.py": "only names the errors of the model client",
    "tools/market/consensus.py": "imports left from a split; calls nothing",
    "tools/market/news.py": "imports left from a split; calls nothing",
    "tools/market/company_facts_source.py": "asks through tools/market/core.py, which reports",
    "tools/market/yahoo_session.py": "makes the session that the readers use",
}


MENTIONS = re.compile("|".join([r"core\.data_health", *(re.escape(lib.split(".")[-1]) for lib in sorted(NETWORK))]))


def _files():
    """Only files that mention a network library or the recorder: parsing the rest would find nothing."""
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*.py")):
            source = path.read_text(encoding="utf-8-sig")
            if MENTIONS.search(source):
                yield path.relative_to(ROOT).as_posix(), ast.parse(source)


TREES = dict(_files())


def _reaches_network(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        if any(name == lib or name.startswith(lib + ".") for name in names for lib in NETWORK):
            return True
    return False


def _reported(tree: ast.AST) -> set[str]:
    """The datasets a file names in `check(...)`, `watched(...)` or `report(...)`."""
    return {
        part.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"check", "watched", "report"}
        and node.args
        for part in ast.walk(node.args[0])
        if isinstance(part, ast.Constant) and isinstance(part.value, str)
    }


READERS = {name for name, tree in TREES.items() if _reaches_network(tree)}


def test_every_file_that_reads_the_network_says_how_it_went():
    silent = {
        name for name in READERS
        if not _reported(TREES[name])
        and not name.startswith(CACHED_ADAPTERS)
        and name not in REPORTED_ELSEWHERE
        and name not in NOT_A_SOURCE
    }
    assert not silent, (
        f"{sorted(silent)} read an outside source without reporting it. Add the source to "
        "core/data_health/datasets.py and wrap the call in core.data_health.check, or name the file here."
    )


def test_exceptions_are_still_needed_and_true():
    listed = set(REPORTED_ELSEWHERE) | set(NOT_A_SOURCE)
    assert listed <= READERS, f"no longer read the network: {sorted(listed - READERS)}"
    assert all(_reported(TREES[other]) for other in REPORTED_ELSEWHERE.values())


def test_files_said_to_call_nothing_call_nothing():
    for name, why in NOT_A_SOURCE.items():
        if "calls nothing" in why:
            used = {node.id for node in ast.walk(TREES[name]) if isinstance(node, ast.Name)}
            assert not used & {"yf", "Fred", "requests"}, name


def test_adapters_behind_the_shared_cache_use_registered_keys():
    for name in sorted(n for n in READERS if n.startswith(CACHED_ADAPTERS)):
        strings = {n.value for n in ast.walk(TREES[name]) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        known = [text for text in strings if dataset_of_cache_key(text.rstrip(":"))]
        assert known or _reported(TREES[name]), f"{name} has no cache key in CACHE_KEYS"


def test_every_key_given_to_the_shared_cache_is_registered():
    for name, tree in TREES.items():
        if not name.startswith(CACHED_ADAPTERS):
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "cache_key" for t in node.targets)):
                continue
            strings = [n.value for n in ast.walk(node.value) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
            assert strings and dataset_of_cache_key(strings[0].rstrip(":")), f"{name}:{node.lineno} {strings[:1]}"


def test_registry_and_reports_agree():
    reported = set().union(*(_reported(tree) for tree in TREES.values()))
    assert reported <= set(DATASETS), f"not registered: {sorted(reported - set(DATASETS))}"
    connected = reported | {dataset for dataset, _ in CACHE_KEYS.values()}
    never = {name for name, dataset in DATASETS.items() if dataset.checked and name not in connected}
    assert not never, f"registered as checked but nothing reports them: {sorted(never)}"


def test_every_page_has_sources():
    used = {page for dataset in DATASETS.values() for page in dataset.pages}
    assert used == set(PAGES)
