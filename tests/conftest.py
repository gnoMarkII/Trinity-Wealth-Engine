"""Pytest fixtures shared across the suite."""
import os
import sys
from pathlib import Path

# Disable LangSmith tracing globally during tests to avoid Rate Limit Errors
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["APP_SECRET_KEY"] = "test-secret-key-123456789"
os.environ["WEBUI_PASSWORD"] = "test-password"
os.environ["SESSION_SECRET_KEY"] = "test-secret-key-123456789-with-enough-entropy"

import hashlib
import tempfile

_GLOBAL_TEST_TEMP = Path(tempfile.gettempdir()) / "invest_agents_global_test_env"
_GLOBAL_TEST_TEMP.mkdir(parents=True, exist_ok=True)

os.environ["OBSIDIAN_VAULT_PATH"] = str(_GLOBAL_TEST_TEMP / "vault")
os.environ["WEBUI_STATE_DB_PATH"] = str(_GLOBAL_TEST_TEMP / "webui_state.sqlite")
os.environ["CHECKPOINT_DB_PATH"] = str(_GLOBAL_TEST_TEMP / "checkpoints.sqlite")
os.environ["NEWS_FUNNEL_STORE_PATH"] = str(_GLOBAL_TEST_TEMP / "news_funnel_state.json")
os.environ["FINNOMENA_CACHE_DIR"] = str(_GLOBAL_TEST_TEMP / "finnomena_cache")
os.environ["TELEMETRY_EVENTS_PATH"] = str(_GLOBAL_TEST_TEMP / "probe_events.jsonl")
os.environ["AI_USAGE_DIR"] = str(_GLOBAL_TEST_TEMP / "ai_usage")
os.environ["COMPANY_DATA_DB_PATH"] = ":memory:"  # a new, empty one for every connection
os.environ["AUDIT_STATE_DIR"] = str(_GLOBAL_TEST_TEMP / "audit_state")
# Errors that tests provoke must not look like real failures in logs/system.log.
os.environ["SYSTEM_LOG_DIR"] = str(_GLOBAL_TEST_TEMP / "logs")
# Never start production background workers/schedulers during tests.  The
# application lifespan still constructs queue objects for dependency shape
# compatibility, but no task is started and no durable work is re-enqueued.
os.environ["ENABLE_BACKGROUND_WORKERS"] = "false"
# Keep the in-process job queues alive for API tests that assert dispatch and
# SSE completion; the Earnings Call outbox worker remains disabled above.
os.environ["ENABLE_JOB_WORKERS"] = "true"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["ARENA_ENABLED"] = "false"
# Refresh-on-use Thai hard data sync must never hit the network or real store in tests.
os.environ["THAI_AUTO_SYNC_ENABLED"] = "false"

# ทำให้ทุก test resolve absolute imports ได้ (agents/, tools/, core/, schemas/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


import pytest  # noqa: E402


# Files written by out-of-process jobs (Windows Task "InvestAgents_NewsFunnel_Fetch" runs
# hourly). Tests cannot write them: enforce_vault_isolation redirects NEWS_FUNNEL_STORE_PATH
# to a temp file, so a change here during a run is the scheduler, not test leakage.
_EXTERNALLY_WRITTEN = {str(Path("data/news_funnel_state.json").resolve())}


def _snapshot_protected_dirs():
    """บันทึก snapshot ของ memories/ และ data/ เพื่อป้องกัน test leakage"""
    snapshot = {}
    for d_name in ("memories", "data", "review"):
        # Resolving the folder once instead of each of its ~28,000 files saves most of the time.
        for folder, subfolders, files in os.walk(Path(d_name).resolve()):
            # ai_usage grows whenever a scheduled program asks an AI; tests write theirs to AI_USAGE_DIR.
            subfolders[:] = [s for s in subfolders if s not in (".obsidian", "cache", "ai_usage")]
            for name in files:
                if name.endswith(".lock"):  # empty; filelock leaves it behind on Linux, also after only reading
                    continue
                path = os.path.join(folder, name)
                if path in _EXTERNALLY_WRITTEN:
                    continue
                try:
                    stat = os.stat(path)
                except OSError:
                    continue
                snapshot[path] = f"size:{stat.st_size}-mtime:{stat.st_mtime_ns}"
    return snapshot


@pytest.fixture(scope="session", autouse=True)
def enforce_vault_isolation():
    """Safety check: ensure tests do not modify production vault or data files"""
    # Some API modules are imported while pytest collects tests, before
    # function-scoped fixtures run. Pin both the environment and the already
    # imported store module so collection order cannot redirect writes to the
    # repository's production JSON file.
    safe_news_store = _GLOBAL_TEST_TEMP / "news_funnel_state.json"
    os.environ["NEWS_FUNNEL_STORE_PATH"] = str(safe_news_store)
    try:
        from tools.macro import news_funnel_store

        news_funnel_store.DEFAULT_STORE_PATH = str(safe_news_store)
    except Exception:
        pass

    initial_snapshot = _snapshot_protected_dirs()

    yield

    final_snapshot = _snapshot_protected_dirs()

    diffs = []
    # Check modified or deleted
    for path, h in initial_snapshot.items():
        if path not in final_snapshot:
            diffs.append(f"DELETED: {path}")
        elif final_snapshot[path] != h:
            diffs.append(f"MODIFIED: {path}")

    # Check newly created
    for path in final_snapshot:
        if path not in initial_snapshot:
            diffs.append(f"CREATED: {path}")

    assert not diffs, "Production vault or data directory was modified during test run! Changes:\n" + "\n".join(diffs)

@pytest.fixture
def tmp_vault(tmp_path, monkeypatch):
    """แยก Vault per test — set OBSIDIAN_VAULT_PATH ให้ชี้ tmp_path"""
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(tmp_path))
    yield tmp_path

@pytest.fixture
def equity_tmp_vault(tmp_path, monkeypatch):
    """แยก Vault per test สำหรับ Equity (Monkeypatch ตัวแปร VAULT_PATH ให้ครบทุก archivist submodule)"""
    import tools.archivist.core as core
    import tools.archivist.writer as writer
    import tools.archivist.indexer as indexer
    import tools.archivist.search as search
    import tools.archivist.linter as linter
    import tools.archivist.parser as parser

    vpath = tmp_path.resolve()
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(vpath))
    for mod in [core, writer, indexer, search, linter, parser]:
        monkeypatch.setattr(mod, "VAULT_PATH", vpath, raising=False)

    yield tmp_path


@pytest.fixture(autouse=True)
def _no_company_data_of_an_earlier_test():
    bootstrap = sys.modules.get("tools.market.company_data.bootstrap")
    if bootstrap is not None:
        bootstrap.get_company_data.cache_clear()


@pytest.fixture(autouse=True)
def _pin_portfolio_vault_baseline(monkeypatch):
    """Safety net (defense-in-depth): ก่อน**ทุก**test ไม่ว่าจะ opt-in portfolio isolation หรือไม่
    บังคับให้ tools.portfolio.* module ที่ live อยู่ใน sys.modules ตอนนี้ (เผื่อค้างจาก test อื่น
    ในเซสชันเดียวกัน) ชี้ VAULT_PATH ไปที่ safe global test path เสมอ — กัน test ที่ไม่ได้ตั้งใจ
    แตะ portfolio (เช่น test_auth.py, test_equity.py ที่ใช้ authed_client เฉยๆ) หลุดไปอ้างอิง module
    reference ค้างจาก test isolated ก่อนหน้า ซึ่งเป็น root cause ของ vault leak ที่เจอตอนรัน full suite
    (pytest instantiates autouse fixtures ก่อน fixture ที่ระบุชื่อตรงๆ ในสโคปเดียวกันเสมอ — ดังนั้น
    isolated_portfolio/isolated_mutation_portfolio/isolated_calendar_portfolio ที่ test เรียกใช้เองจะ
    รันทับ baseline นี้ทีหลังเสมอ ไม่ชนกัน)"""
    safe_vault = _GLOBAL_TEST_TEMP / "vault"
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(safe_vault))
    monkeypatch.setenv("NEWS_FUNNEL_STORE_PATH", str(_GLOBAL_TEST_TEMP / "news_funnel_state.json"))
    arch_core_mod = sys.modules.get("tools.archivist.core")
    if arch_core_mod is not None:
        monkeypatch.setattr(arch_core_mod, "VAULT_PATH", safe_vault, raising=False)

    mod_key_by_name = {
        "tools.portfolio.constants": "constants",
        "tools.portfolio.core": "core",
        "tools.portfolio.trading": "trading",
        "tools.portfolio.watchlist": "watchlist",
        "tools.portfolio.goals": "goals",
        "tools.portfolio.journal": "journal",
        "tools.portfolio.prices": "prices",
        "tools.portfolio.performance": "perf",
        "tools.portfolio.dividends": "dividends",
        "tools.portfolio.ledger_replay": "ledger_replay",
        "tools.portfolio.adapters.markdown.paths": "md_paths",
    }
    live_mods = {}
    portfolios_dir = safe_vault / "20_Portfolio_Management/Current_Holdings/Portfolios"
    default_dir = portfolios_dir / "default"
    goals_path = safe_vault / "20_Portfolio_Management/Goals/Goals.md"
    goals_items_dir = safe_vault / "20_Portfolio_Management/Goals/Items"
    watchlist_path = safe_vault / "20_Portfolio_Management/Watchlist/Watchlist.md"
    watchlist_items_dir = safe_vault / "20_Portfolio_Management/Watchlist/Items"
    journal_path = safe_vault / "20_Portfolio_Management/Trading_Journal.md"
    journal_dir = safe_vault / "20_Portfolio_Management/Journal"

    for mod_name, key in mod_key_by_name.items():
        mod = sys.modules.get(mod_name)
        if mod is not None:
            monkeypatch.setattr(mod, "VAULT_PATH", safe_vault, raising=False)
            monkeypatch.setattr(mod, "PORTFOLIOS_DIR", portfolios_dir, raising=False)
            monkeypatch.setattr(mod, "PORTFOLIO_PATH", default_dir / "Portfolio_Holdings.md", raising=False)
            monkeypatch.setattr(mod, "HOLDINGS_DIR", default_dir / "Holdings", raising=False)
            monkeypatch.setattr(mod, "TRADES_LOG_PATH", default_dir / "Trades_Log.csv", raising=False)
            monkeypatch.setattr(mod, "GOALS_PATH", goals_path, raising=False)
            monkeypatch.setattr(mod, "GOALS_ITEMS_DIR", goals_items_dir, raising=False)
            monkeypatch.setattr(mod, "WATCHLIST_PATH", watchlist_path, raising=False)
            monkeypatch.setattr(mod, "WATCHLIST_ITEMS_DIR", watchlist_items_dir, raising=False)
            monkeypatch.setattr(mod, "JOURNAL_PATH", journal_path, raising=False)
            monkeypatch.setattr(mod, "JOURNAL_DIR", journal_dir, raising=False)
            live_mods[key] = mod

    yield


@pytest.fixture(autouse=True)
def _bind_test_knowledge_note_writer():
    """Bind the application note port for legacy-shaped test calls.

    Tests may still call function-shaped producers without threading a port
    argument.  The provider keeps those calls isolated in a temp runtime;
    production code has no equivalent implicit provider.
    """
    from application.knowledge.write_context import bind_note_writer_provider, reset_note_writer_provider
    from tools.archivist.composition import build_knowledge_note_writer
    from tools.archivist.vault_paths import VaultPaths

    production_vault = (_PROJECT_ROOT / "memories").resolve()

    def provider(vault_root: Path):
        root = Path(vault_root).resolve()
        if root == production_vault:
            raise RuntimeError("tests may not bind a write port for the production Vault")
        return build_knowledge_note_writer(
            vault_paths=VaultPaths(root),
            runtime_base=root.parent / "r9-test-runtime",
        )

    token = bind_note_writer_provider(provider)
    try:
        yield
    finally:
        reset_note_writer_provider(token)


_replaced_portfolio_modules = {}  # what the running test set aside, by name


def _take_portfolio_modules():
    names = [n for n in sys.modules if n == "tools.portfolio" or n.startswith(("tools.portfolio.", "tools.portfolio_tools"))]
    return {name: sys.modules.pop(name) for name in names}


@pytest.fixture(autouse=True)
def _put_portfolio_modules_back():
    """Test files hold on to the modules they imported while pytest collected them. If a test left its fresh copies
    behind, patching by dotted name in a later test would reach the copies and not what that test calls."""
    yield
    if not _replaced_portfolio_modules:
        return
    _take_portfolio_modules()
    sys.modules.update(_replaced_portfolio_modules)
    for name, module in _replaced_portfolio_modules.items():
        parent, _, child = name.rpartition(".")
        setattr(sys.modules[parent], child, module)
    _replaced_portfolio_modules.clear()


def _reset_portfolio_modules(tmp_vault, monkeypatch):
    """Reimport all tools.portfolio.* submodules for this test only, and patch vault paths."""
    from types import SimpleNamespace

    taken = _take_portfolio_modules()
    if not _replaced_portfolio_modules:
        _replaced_portfolio_modules.update(taken)

    vpath = Path(tmp_vault).resolve()
    monkeypatch.setenv("OBSIDIAN_VAULT_PATH", str(vpath))

    import tools.archivist.core as arch_core
    monkeypatch.setattr(arch_core, "VAULT_PATH", vpath, raising=False)

    import tools.portfolio.constants as constants
    import tools.portfolio.core as core
    import tools.portfolio.trading as trading
    import tools.portfolio.watchlist as watchlist
    import tools.portfolio.goals as goals
    import tools.portfolio.journal as journal
    import tools.portfolio.prices as prices
    import tools.portfolio.performance as perf
    import tools.portfolio.dividends as dividends
    import tools.portfolio.ledger_replay as ledger_replay
    import tools.portfolio.adapters.markdown.paths as md_paths
    from tools.portfolio import set_default_service_for_testing
    set_default_service_for_testing(None)

    all_mods = [
        constants, core, trading, watchlist, goals, journal, prices, perf, dividends, ledger_replay, md_paths
    ]

    portfolios_dir = vpath / "20_Portfolio_Management/Current_Holdings/Portfolios"
    default_dir = portfolios_dir / "default"
    goals_path = vpath / "20_Portfolio_Management/Goals/Goals.md"
    goals_items_dir = vpath / "20_Portfolio_Management/Goals/Items"
    watchlist_path = vpath / "20_Portfolio_Management/Watchlist/Watchlist.md"
    watchlist_items_dir = vpath / "20_Portfolio_Management/Watchlist/Items"
    journal_path = vpath / "20_Portfolio_Management/Trading_Journal.md"
    journal_dir = vpath / "20_Portfolio_Management/Journal"

    for mod in all_mods:
        monkeypatch.setattr(mod, "VAULT_PATH", vpath, raising=False)
        monkeypatch.setattr(mod, "PORTFOLIOS_DIR", portfolios_dir, raising=False)
        monkeypatch.setattr(mod, "PORTFOLIO_PATH", default_dir / "Portfolio_Holdings.md", raising=False)
        monkeypatch.setattr(mod, "HOLDINGS_DIR", default_dir / "Holdings", raising=False)
        monkeypatch.setattr(mod, "TRADES_LOG_PATH", default_dir / "Trades_Log.csv", raising=False)
        monkeypatch.setattr(mod, "GOALS_PATH", goals_path, raising=False)
        monkeypatch.setattr(mod, "GOALS_ITEMS_DIR", goals_items_dir, raising=False)
        monkeypatch.setattr(mod, "WATCHLIST_PATH", watchlist_path, raising=False)
        monkeypatch.setattr(mod, "WATCHLIST_ITEMS_DIR", watchlist_items_dir, raising=False)
        monkeypatch.setattr(mod, "JOURNAL_PATH", journal_path, raising=False)
        monkeypatch.setattr(mod, "JOURNAL_DIR", journal_dir, raising=False)
    import tools.portfolio as tp
    monkeypatch.setattr(tp, "_service_instance", None, raising=False)

    from filelock import FileLock
    goals_lock = FileLock(str(goals_path) + ".lock", timeout=15)
    monkeypatch.setattr(goals, "_goals_lock", goals_lock, raising=False)

    watchlist_lock = FileLock(str(watchlist_path) + ".lock", timeout=15)
    monkeypatch.setattr(watchlist, "_watchlist_lock", watchlist_lock, raising=False)

    journal_lock = FileLock(str(journal_path) + ".lock", timeout=15)
    monkeypatch.setattr(journal, "_journal_lock", journal_lock, raising=False)

    return SimpleNamespace(
        constants=constants,
        core=core,
        trading=trading,
        watchlist=watchlist,
        goals=goals,
        journal=journal,
        prices=prices,
        perf=perf,
        dividends=dividends,
        ledger_replay=ledger_replay,
    )


@pytest.fixture
def in_2026(monkeypatch):
    """The portfolio services take 30 December 2026 as today, so trades dated 2026 stay this year's.

    Name it after the portfolio fixture, which loads the modules anew.
    """
    import tools.portfolio.services.cash_flow_service  # noqa: F401
    import tools.portfolio.services.ledger_service  # noqa: F401
    import tools.portfolio.services.portfolio_state_service  # noqa: F401
    import tools.portfolio.services.trading_service  # noqa: F401

    for name, module in list(sys.modules.items()):
        if name.startswith("tools.portfolio") and hasattr(module, "_now_iso"):
            monkeypatch.setattr(module, "_now_iso", lambda: "2026-12-30T12:00:00")


@pytest.fixture
def isolated_portfolio(tmp_vault, monkeypatch):
    """โหลด portfolio submodules fresh ทุกครั้ง"""
    from types import SimpleNamespace
    mods = _reset_portfolio_modules(tmp_vault, monkeypatch)
    core = mods.core
    trading = mods.trading
    watchlist = mods.watchlist
    goals = mods.goals
    journal = mods.journal
    prices = mods.prices
    perf = mods.perf
    dividends = mods.dividends
    constants = mods.constants
    ledger_replay = mods.ledger_replay

    pt = SimpleNamespace()
    pt.Holding = core.Holding
    pt.PortfolioState = core.PortfolioState
    pt._recalc_holding = core._recalc_holding
    pt._recalc_all = core._recalc_all
    pt._load_or_init = core._load_or_init
    pt._find_holding = core._find_holding
    pt._save = core._save
    pt.compute_allocation_breakdown = core.compute_allocation_breakdown
    pt.get_portfolio_state = core.get_portfolio_state

    pt._compute_total_cost = trading._compute_total_cost
    pt._record_income_locked = trading._record_income_locked
    pt._execute_trade_locked = trading._execute_trade_locked
    pt._manage_cash_flow_locked = trading._manage_cash_flow_locked
    pt._update_fx_rate_locked = trading._update_fx_rate_locked
    pt._edit_holding_locked = trading._edit_holding_locked
    pt.record_income = trading.record_income
    pt.structured_execute_trade = trading.structured_execute_trade
    pt.sync_dividends_from_history = dividends.sync_dividends_from_history
    pt.fetch_fx_rate = prices.fetch_fx_rate
    pt.trading = trading
    pt.prices = prices
    pt.dividends = dividends
    pt.core = core
    pt.ledger_replay = ledger_replay
    pt.edit_transaction = ledger_replay.edit_transaction
    pt.delete_transaction = ledger_replay.delete_transaction
    pt.execute_trade = trading.execute_trade
    pt.manage_cash_flow = trading.manage_cash_flow
    pt.update_fx_rate = trading.update_fx_rate
    pt.edit_holding = trading.edit_holding
    pt.batch_import_holdings = trading.batch_import_holdings

    pt.sync_market_prices = prices.sync_market_prices
    pt._refresh_prices = prices._refresh_prices

    pt.add_to_watchlist = watchlist.add_to_watchlist
    pt.remove_from_watchlist = watchlist.remove_from_watchlist
    pt.read_watchlist = watchlist.read_watchlist

    pt.record_performance_snapshot = perf.record_performance_snapshot
    pt.read_performance_history = perf.read_performance_history

    pt.append_trading_journal = journal.append_trading_journal
    pt.read_trading_journal = journal.read_trading_journal

    pt.set_goal = goals.set_goal
    pt.remove_goal = goals.remove_goal
    pt.get_goals_progress = goals.get_goals_progress
    pt.GOALS_PATH = goals.GOALS_PATH
    pt.GOALS_ITEMS_DIR = goals.GOALS_ITEMS_DIR

    from tools.portfolio.models import AllocationTarget
    pt.AllocationTarget = AllocationTarget
    pt.get_structured_portfolio_state = core.get_structured_portfolio_state
    pt.get_structured_bucket_allocation = core.get_structured_bucket_allocation
    pt._recalc_fundamentals_derived = core._recalc_fundamentals_derived
    pt._fetch_fundamentals = prices._fetch_fundamentals
    pt.get_structured_watchlist = watchlist.get_structured_watchlist
    pt.get_structured_performance_history = perf.get_structured_performance_history
    pt.get_structured_journal = journal.get_structured_journal
    pt.get_structured_goals = goals.get_structured_goals

    return pt


@pytest.fixture
def isolated_archivist(tmp_vault, monkeypatch):
    import importlib
    import unittest.mock
    from types import SimpleNamespace
    
    # Use existing modules


    import tools.archivist.core as core
    import tools.archivist.writer as writer
    import tools.archivist.indexer as indexer
    import tools.archivist.search as search
    import tools.archivist.linter as linter
    import tools.archivist.parser as parser
    
    for mod in [core, writer, indexer, search, linter, parser]:
        monkeypatch.setattr(mod, "VAULT_PATH", tmp_vault.resolve())

    monkeypatch.setattr(search, "CHROMA_PATH", tmp_vault.resolve() / ".chroma_index")
    monkeypatch.setattr(search, "_CHROMA_MTIME_FILE", tmp_vault.resolve() / ".chroma_mtime")
    
    at = SimpleNamespace()
    at.init_vault_structure = core.init_vault_structure
    at.read_file = core.read_file
    at.save_memory = writer.save_memory
    at.write_raw_markdown = writer.write_raw_markdown
    at.update_master_index = indexer.update_master_index
    at.search_all_memories = search.search_all_memories
    at.search_memories_with_evidence = search.search_memories_with_evidence
    at.search_graph_context = search.search_graph_context
    at.lint_structural_health = linter.lint_structural_health
    at.lint_semantic_conflict = linter.lint_semantic_conflict
    
    monkeypatch.setattr(search, "get_embeddings", unittest.mock.MagicMock())
    
    return at


@pytest.fixture(autouse=True)
def _no_real_llm_keys(monkeypatch):
    """ป้องกันการเรียก network / API จริงระหว่างรัน unit tests ทั้ง suite

    ครอบคลุม DISCORD_WEBHOOK_URL ด้วย — ไม่ใช่แค่ LLM keys: api/main.py เรียก load_dotenv()
    ตอน import โดยไม่มีเงื่อนไข และหลาย test fixture (เช่น tests/api/conftest.py::client) import
    api.main เข้ามา ทำให้ค่าจริงจาก .env รั่วเข้า os.environ ได้ตลอด process หลังจากนั้น ถ้าไม่ clear
    ตรงนี้ test ของ News Funnel synthesis / article ingest ที่ไม่ได้ mock Discord เอง (เพราะไม่ได้
    ตั้งใจทดสอบ Discord) จะยิง webhook จริงโดยไม่ตั้งใจ — เจอเป็น incident จริงจาก live test run
    """
    for k in (
        "GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY",
        "DISCORD_WEBHOOK_URL", "DISCORD_TAG_ID_ULTRA", "DISCORD_TAG_ID_HIGH", "DISCORD_TAG_ID_WARNING",
        "NOTEBOOKLM_AUTH_DIR",
    ):
        monkeypatch.delenv(k, raising=False)
