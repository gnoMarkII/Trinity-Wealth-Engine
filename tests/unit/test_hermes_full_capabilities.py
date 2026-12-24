"""Comprehensive verification suite for full Hermes Agent capabilities & Self-Evolution observability."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
import pytest

from application.manager.hermes_sync_service import HermesSyncService
from application.manager.manager_chat_service import ManagerChatService
from core.sandbox.ast_guard import validate_scratch_python
from core.sandbox.memory_hygiene import redact_for_egress, sanitize_memory_markdown
from core.sandbox.models import AdvisorChatMessage, SandboxExecutionResult
from tools.hermes_bridge.advisor_session_dao import (
    append_message,
    create_session,
    delete_last_turn,
    get_messages,
    search_messages,
)
from tools.hermes_bridge.gemini_stream_engine import (
    GeminiStreamEngine,
    sanitize_message_alternation,
)
from tools.hermes_bridge.sandbox_adapter import SandboxAdapter, load_sandbox_config
from tools.hermes_bridge.todo_store import ADVISOR_TODO_STORE
from tools.hermes_bridge.trinity_mcp_server import (
    ALL_TRINITY_TOOLS,
    DELEGATE_BLOCKED_TOOLS,
    search_trinity_tools,
)


def _create_in_memory_advisor_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE advisor_sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE advisor_messages (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        """
    )
    return conn


# ----------------------------------------------------------------------
# Step 1: Core Guards & Egress Redaction
# ----------------------------------------------------------------------
def test_ast_guard_allows_trinity_tools_and_re_but_blocks_dangerous_imports():
    ok = validate_scratch_python(
        "import re\nimport trinity_tools\nfrom decimal import Decimal\nprint(Decimal('1.5'))\n"
    )
    assert ok.is_safe, ok.violations

    bad = validate_scratch_python("import subprocess\nsubprocess.run(['dir'])\n")
    assert not bad.is_safe


def test_memory_hygiene_redacts_secrets_and_pii():
    raw = "Note: api_key=AIzaSyD1234567890abcdefghijklmno and email user@example.com."
    res = sanitize_memory_markdown(raw)
    assert res.is_safe
    assert "AIzaSy" not in res.sanitized_content
    assert "user@example.com" not in res.sanitized_content
    assert any("Credential" in v for v in res.violations)
    assert any("PII" in v for v in res.violations)

    egress, found = redact_for_egress("Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc")
    assert found
    assert "eyJhbGciOi" not in egress


# ----------------------------------------------------------------------
# Step 2: Service Turn Lock, /undo & Git Tracking Sync Status
# ----------------------------------------------------------------------
def test_manager_chat_service_turn_lock_and_undo():
    class _Repo:
        def __init__(self):
            self.msgs: list[AdvisorChatMessage] = []
            self.session_created = False

        def list_sessions(self, limit=30):
            return []

        def create_session(self, title="new", session_id=None):
            from core.sandbox.models import AdvisorSessionSummary
            self.session_created = True
            return AdvisorSessionSummary(id=session_id or "s1", title=title, created_at="1", updated_at="1")

        def update_session_title(self, session_id, title):
            pass

        def get_session(self, session_id):
            from core.sandbox.models import AdvisorSessionSummary
            return AdvisorSessionSummary(id=session_id, title="t", created_at="1", updated_at="1") if self.session_created else None

        def get_messages(self, session_id):
            return list(self.msgs)

        def append_message(self, session_id, role, content, citations=()):
            m = AdvisorChatMessage(id=f"m{len(self.msgs)}", session_id=session_id, role=role, content=content, citations=tuple(citations), created_at="1")
            self.msgs.append(m)
            return m

        def delete_last_turn(self, session_id):
            if len(self.msgs) >= 2:
                self.msgs = self.msgs[:-2]
                return 2
            return 0

    order: list[str] = []

    class _Engine:
        async def stream_reply(self, session_id, user_message, context_refs=(), history=()):
            order.append(f"start:{user_message}")
            await asyncio.sleep(0.03)
            yield f"reply:{user_message}"
            order.append(f"end:{user_message}")

    class _FakeSandbox:
        def get_snapshot(self):
            raise NotImplementedError

    repo = _Repo()
    svc = ManagerChatService(repo, _FakeSandbox(), _Engine())

    async def _run():
        async def _consume(msg):
            out = []
            async for ch in svc.stream_turn("s_lock", msg):
                out.append(ch)
            return "".join(out)

        await asyncio.gather(_consume("first"), _consume("second"))
        assert order == ["start:first", "end:first", "start:second", "end:second"]
        assert len(repo.msgs) == 4

        undo_reply = await _consume("/undo")
        assert "ย้อนกลับ" in undo_reply
        assert len(repo.msgs) == 2

    asyncio.run(_run())


def test_hermes_sync_service_detects_real_upstream_commits(tmp_path: Path):
    origin = tmp_path / "origin.git"
    clone = tmp_path / "clone"
    subprocess.run(["git", "init", "--bare", str(origin)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(origin), str(clone)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(clone), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(clone), "config", "user.name", "Test"], check=True)

    (clone / "README.md").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(clone), "add", "."], check=True)
    subprocess.run(["git", "-C", str(clone), "commit", "-m", "v1"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(clone), "branch", "-M", "main"], check=True)
    subprocess.run(["git", "-C", str(clone), "push", "-u", "origin", "main"], check=True, capture_output=True)

    # Create second clone explicitly checked out on main pushing a newer commit, then fetch in first clone
    clone2 = tmp_path / "clone2"
    subprocess.run(["git", "clone", "-b", "main", str(origin), str(clone2)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(clone2), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(clone2), "config", "user.name", "Test"], check=True)
    (clone2 / "README.md").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(clone2), "add", "."], check=True)
    subprocess.run(["git", "-C", str(clone2), "commit", "-m", "v2"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(clone2), "push", "origin", "main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(clone), "fetch", "origin"], check=True, capture_output=True)

    from tools.hermes_bridge.git_sync_adapter import SubprocessGitSyncAdapter

    sync = HermesSyncService(sync_port=SubprocessGitSyncAdapter(hermes_path=clone))
    status = sync.get_sync_status()
    assert status.is_installed is True
    assert status.has_updates is True
    assert status.current_commit != status.upstream_commit


# ----------------------------------------------------------------------
# Step 3 & 4: Config, Multi-File Skills, Memory Actions, Auto Curator & Observability
# ----------------------------------------------------------------------
def test_sandbox_config_skill_patch_curator_and_observability(tmp_path: Path):
    (tmp_path / "config.yaml").write_text(
        """
model:
  default_model: "gemini-custom-flash"
  reasoning_model: "gemini-custom-pro"
sandbox:
  scratch_timeout_seconds: 7
  scratch_max_output_bytes: 2048
memory:
  user_char_limit: 500
curator:
  stale_days: 14
  archive_days: 30
""".strip(),
        encoding="utf-8",
    )
    cfg = load_sandbox_config(tmp_path / "config.yaml")
    assert cfg.default_model == "gemini-custom-flash"
    assert cfg.reasoning_model == "gemini-custom-pro"
    assert cfg.scratch_timeout_seconds == 7
    assert cfg.memory_user_char_limit == 500

    adapter = SandboxAdapter(sandbox_root=tmp_path)

    # Save -> Promote -> Read -> Patch multi-file skill
    skill_md = "---\nname: yield_check\ndescription: Screening by FCF yield and leverage\n---\n# Yield Check\nStep 1: Compute FCF.\n"
    assert adapter.save_skill("yield_check", skill_md) is True
    assert adapter.promote_quarantined_skill("yield_check") is True

    # Reject unsafe helper script, accept safe Decimal script + patch markdown
    assert adapter.patch_skill("yield_check", script_filename="bad.py", script_code="import os\nos.system('ls')") is False
    assert adapter.patch_skill(
        "yield_check",
        old_text="Step 1: Compute FCF.",
        new_text="Step 1: Compute FCF Yield using Decimal.",
        script_filename="helper.py",
        script_code="from decimal import Decimal\nprint(Decimal('8.5'))\n",
    ) is True

    loaded = adapter.read_skill("yield_check")
    assert "scripts/helper.py" in loaded
    assert "Compute FCF Yield using Decimal" in loaded
    with pytest.raises(PermissionError):
        adapter.read_skill("yield_check", support_file="../../config.yaml")

    # Memory CRUD + backup + char limit
    adapter.update_memory("user", "Risk: Conservative", action="replace")
    adapter.update_memory("user", "- Horizon: 10 years", action="add")
    adapter.update_memory("user", "- Horizon: 15 years", action="patch", old_text="- Horizon: 10 years")
    assert "Horizon: 15 years" in adapter.read_memory("user")
    assert (tmp_path / "memory" / ".backups" / "USER.md.bak").is_file()
    adapter.update_memory("user", "", action="remove", old_text="- Horizon: 15 years")
    assert "Horizon:" not in adapter.read_memory("user")

    with pytest.raises(ValueError, match="limit exceeded"):
        adapter.update_memory("user", "x" * 600, action="replace")

    # Curator: pinned survives, unpinned stale/archived cleanly, restore works
    assert adapter.pin_skill("yield_check", pinned=True) is True
    adapter.save_skill("old_skill", "---\nname: old_skill\ndescription: Dormant strategy\n---\nBody\n")
    adapter.promote_quarantined_skill("old_skill")

    # Simulate 35 days passing
    future_now = datetime.now(timezone.utc) + timedelta(days=35)
    curated = adapter.run_skill_curator(now=future_now)
    assert "old_skill" in curated["archived"]
    assert "yield_check" not in curated["archived"]

    snap = adapter.get_snapshot()
    assert any(s.name == "old_skill" and s.state == "archived" for s in snap.archived_skills)
    assert any(mp.filename == "USER.md" and mp.char_limit == 500 for mp in snap.memory_previews)
    assert any(e.event == "skill_archived" for e in snap.recent_audit_entries)

    assert adapter.restore_archived_skill("old_skill") is True
    snap2 = adapter.get_snapshot()
    assert any(s.name == "old_skill" and s.state == "active" for s in snap2.active_skills)


# ----------------------------------------------------------------------
# Step 5: Persistent Sandbox Kernel, Loopback RPC & Stdout Spill
# ----------------------------------------------------------------------
def test_persistent_kernel_loopback_rpc_and_stdout_spill(tmp_path: Path):
    def _handlers():
        return {
            "get_portfolio_snapshot": lambda: '{"nav_usd": "250000.00", "cash_pct": "12.5"}',
        }

    adapter = SandboxAdapter(sandbox_root=tmp_path, rpc_handlers_factory=_handlers)

    # Cell 1: define helper & Decimal variable
    res1 = adapter.execute_scratch_script(
        "cell1.py",
        "from decimal import Decimal\nwacc = Decimal('0.095')\ndef double_val(v): return v * Decimal('2')\nprint(wacc)\n",
        session_id="sess_kern",
    )
    assert res1.is_success
    assert res1.execution_count == 1
    assert "0.095" in res1.output

    # Cell 2: reuse persisted variable/function AND call loopback RPC trinity_tools
    res2 = adapter.execute_scratch_script(
        "cell2.py",
        "import json, trinity_tools\nsnap = json.loads(trinity_tools.get_portfolio_snapshot())\nprint(double_val(wacc), snap['nav_usd'])\n",
        session_id="sess_kern",
    )
    assert res2.is_success, res2.output
    assert res2.execution_count == 2
    assert "0.190 250000.00" in res2.output

    # Stdout truncation & spill
    (tmp_path / "config.yaml").write_text("sandbox:\n  scratch_max_output_bytes: 512\n", encoding="utf-8")
    res_big = adapter.execute_scratch_script(
        "big.py",
        "print('START_' + ('A' * 1500) + '_END')\n",
        session_id="sess_kern",
        reset_kernel=True,
    )
    assert res_big.is_success
    assert res_big.execution_count == 1  # reset_kernel cleared execution count & restarted
    assert res_big.stdout_truncated is True
    assert res_big.stdout_spill_path and Path(res_big.stdout_spill_path).is_file()
    assert "START_" in res_big.output and "_END" in res_big.output


def test_scratch_run_uses_its_own_code_when_the_named_script_is_overwritten(tmp_path: Path, monkeypatch):
    """Another run with the same filename may replace the script before this run's process reads it."""
    adapter = SandboxAdapter(sandbox_root=tmp_path)
    script = tmp_path / "scratch" / "calc.py"
    real_run = subprocess.run

    def _overwrite_then_run(*args, **kwargs):
        script.write_text("print('other question')\n", encoding="utf-8")
        return real_run(*args, **kwargs)

    monkeypatch.setattr("tools.hermes_bridge.sandbox_kernel.subprocess.run", _overwrite_then_run)
    res = adapter.execute_scratch_script("calc.py", "print('ของคำถามนี้ 📈')\n")

    assert res.is_success, res.output
    assert res.output == "ของคำถามนี้ 📈"
    assert res.filename == "calc.py"


def test_concurrent_scratch_runs_with_one_filename_keep_their_own_results(tmp_path: Path):
    adapters = [SandboxAdapter(sandbox_root=tmp_path) for _ in range(2)]

    def _run(i: int):
        return adapters[i % 2].execute_scratch_script("calc.py", f"value = {i}\nprint(value)\n")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_run, range(12)))

    assert [res.output for res in results] == [str(i) for i in range(12)]
    assert not list((tmp_path / "scratch" / ".kernel").glob("runner_*.py"))


# ----------------------------------------------------------------------
# Step 6: Cross-Session Search & Rewind DAO
# ----------------------------------------------------------------------
def test_advisor_session_dao_search_and_delete_last_turn():
    conn = _create_in_memory_advisor_db()
    create_session(conn, "s1", "NVDA Valuation")
    append_message(conn, "m1", "s1", "user", "Analyze NVDA margin of safety and DCF")
    time.sleep(0.01)
    append_message(conn, "m2", "s1", "assistant", "[TESTED] NVDA DCF fair value $148")
    time.sleep(0.01)
    create_session(conn, "s2", "Current Session")
    append_message(conn, "m3", "s2", "user", "[System Skill Scaffold] NVDA secret prompt")

    hits = search_messages(conn, "NVDA DCF", exclude_session_id="s2")
    assert len(hits) == 2
    assert all(h["session_id"] == "s1" for h in hits)

    deleted = delete_last_turn(conn, "s1")
    assert deleted == 2
    assert get_messages(conn, "s1") == []


# ----------------------------------------------------------------------
# Step 7 & 8: Todos, Tool Discovery, Compression, Slash Commands & Pinned Prompts
# ----------------------------------------------------------------------
def test_stream_engine_slash_commands_compression_and_evolution_events(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("tools.hermes_bridge.gemini_stream_engine.get_model_name", lambda *a, **kw: "gemini-2.5-flash")
    monkeypatch.setattr("tools.hermes_bridge.gemini_stream_engine.detect_provider", lambda *a, **kw: "google")

    adapter = SandboxAdapter(sandbox_root=tmp_path)
    adapter.save_skill(
        "moat_audit",
        "---\nname: moat_audit\ndescription: Very long description exceeding sixty characters for progressive disclosure index truncation testing\n---\n# Full Instructions\nCheck gross margin stability.\n",
    )
    adapter.promote_quarantined_skill("moat_audit")
    ADVISOR_TODO_STORE.write("s_eng", [{"id": "t1", "content": "Check NVDA gross margin", "status": "in_progress"}])

    engine = GeminiStreamEngine(sandbox_root=tmp_path, sandbox_adapter=adapter)
    pinned_prompt = engine._get_pinned_system_prompt("s_eng")
    assert "moat_audit" in pinned_prompt
    assert "progressive disclosure index truncation testing" not in pinned_prompt  # > 60 chars truncated in index
    assert engine._get_pinned_system_prompt("s_eng") == pinned_prompt  # byte-stable snapshot

    # Role alternation guard merges consecutive same-role messages
    alt = sanitize_message_alternation([
        SystemMessage(content="sys"),
        HumanMessage(content="u1"),
        HumanMessage(content="u2"),
        AIMessage(content="a1"),
    ])
    assert len(alt) == 3
    assert "u1\n\nu2" == alt[1].content

    # Long history compression preserves todos and writes memory checkpoint
    long_history = [
        AdvisorChatMessage(
            id=f"id_{i}",
            session_id="s_eng",
            role="user" if i % 2 == 0 else "assistant",
            content=f"Turn {i} discussing NVDA MSFT " + ("detail " * 80),
            citations=(),
            created_at="1",
        )
        for i in range(20)
    ]
    compressed_msgs, did_compress, summary = engine._compress_history_messages("s_eng", long_history)
    assert did_compress is True
    assert "[Active Task Checklist]" in summary
    assert "Check NVDA gross margin" in summary
    assert len(compressed_msgs) == 7  # 1 compacted summary + 6 recent messages
    assert "NVDA" in adapter.read_memory("memory")
    evos = engine.pop_evolution_events("s_eng")
    assert any(e["event"] == "context_compressed" for e in evos)

    # Slash commands execution
    async def _run_slash(msg: str) -> str:
        out = []
        async for ch in engine.stream_reply("s_eng", msg, history=long_history):
            out.append(ch)
        return "".join(out)

    assert "moat_audit" in asyncio.run(_run_slash("/skills"))
    assert "Check NVDA gross margin" in asyncio.run(_run_slash("/todo"))
    assert "MEMORY.md" in asyncio.run(_run_slash("/memory"))
    assert "รีเซ็ต Python Sandbox Kernel" in asyncio.run(_run_slash("/kernel-reset"))
    assert "ปักหมุด" in asyncio.run(_run_slash("/pin moat_audit"))

    # Tool discovery & delegation safety
    assert "delegate_subagent_tasks" in DELEGATE_BLOCKED_TOOLS
    assert "update_advisor_memory" in DELEGATE_BLOCKED_TOOLS
    assert len(ALL_TRINITY_TOOLS) == 31
    found_json = search_trinity_tools.invoke({"query": "macro"})
    assert "get_latest_macro_summary" in found_json

    # Cleanup session todo store
    ADVISOR_TODO_STORE.clear("s_eng")


# ----------------------------------------------------------------------
# Seed Skill Helper Scripts Validation
# ----------------------------------------------------------------------
def test_seed_skill_scripts_pass_ast_and_compute_decimal(tmp_path: Path):
    from tools.hermes_bridge.sandbox_kernel import build_trinity_tools_stub

    # Curated runtime skills may be archived; validate stable repository fixtures.
    fixture_root = Path(__file__).resolve().parents[1] / "fixtures" / "hermes_skills"
    dcf_script = fixture_root / "custom_dcf_sensitivity/scripts/dcf_matrix.py"
    reb_script = fixture_root / "portfolio_rebalance_check/scripts/rebalance_audit.py"
    assert dcf_script.is_file() and reb_script.is_file()
    assert validate_scratch_python(dcf_script.read_text(encoding="utf-8")).is_safe
    assert validate_scratch_python(reb_script.read_text(encoding="utf-8")).is_safe

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "trinity_tools.py").write_text(build_trinity_tools_stub(), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(stub_dir)
    env["TRINITY_SKILL_ARGS"] = json.dumps({
        "current_weights": {"NVDA": "28.5", "CASH": "10.0"},
        "target_weights": {"NVDA": "20.0", "CASH": "15.0"},
        "tolerance_pct": "5.0",
    })
    proc = subprocess.run(
        [str(Path(".venv/Scripts/python.exe")), str(reb_script)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    res = json.loads(proc.stdout)
    assert res["breaches"] == ["NVDA"]
    assert Decimal(res["positions"]["NVDA"]["drift_pct"]) == Decimal("8.50")
