"""Session-persistent Python sandbox kernel, loopback RPC bridge, and stdout spill manager."""
from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import socketserver
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional

from core.sandbox.ast_guard import validate_scratch_python
from core.sandbox.models import SandboxExecutionResult


_SAFE_ENV_KEYS = ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP", "HOME")


def _encode_kernel_value(val: Any) -> Any:
    """Serialize Python values (including Decimal) into JSON-safe envelopes."""
    if isinstance(val, Decimal):
        return {"__type__": "decimal", "value": str(val)}
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    if isinstance(val, list):
        encoded = [_encode_kernel_value(item) for item in val[:500]]
        return encoded
    if isinstance(val, tuple):
        return {"__type__": "tuple", "items": [_encode_kernel_value(item) for item in val[:500]]}
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in list(val.items())[:500]:
            if isinstance(k, str):
                out[k] = _encode_kernel_value(v)
        return out
    raise TypeError(f"Unsupported kernel variable type: {type(val).__name__}")


def _decode_kernel_variables_source() -> str:
    """Python snippet embedded in the subprocess runner to restore persisted variables."""
    return '''
def _trinity_decode_val(obj):
    if isinstance(obj, dict):
        t = obj.get("__type__")
        if t == "decimal":
            from decimal import Decimal
            return Decimal(str(obj["value"]))
        if t == "tuple":
            return tuple(_trinity_decode_val(x) for x in obj.get("items", []))
        return {k: _trinity_decode_val(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_trinity_decode_val(x) for x in obj]
    return obj

def _trinity_encode_val(obj, _depth=0):
    from decimal import Decimal
    if _depth > 6:
        raise TypeError("depth limit")
    if isinstance(obj, Decimal):
        return {"__type__": "decimal", "value": str(obj)}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, list):
        return [_trinity_encode_val(x, _depth + 1) for x in obj[:500]]
    if isinstance(obj, tuple):
        return {"__type__": "tuple", "items": [_trinity_encode_val(x, _depth + 1) for x in obj[:500]]}
    if isinstance(obj, dict):
        out = {}
        for k, v in list(obj.items())[:500]:
            if isinstance(k, str):
                out[k] = _trinity_encode_val(v, _depth + 1)
        return out
    raise TypeError("unserializable")
'''


def _extract_reusable_definitions(code: str) -> list[str]:
    """Extract safe import, function, and class definitions for persistence across kernel cells."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    blocks: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            segment = ast.get_source_segment(code, node)
            if segment:
                blocks.append(segment)
    return blocks


def truncate_and_spill_stdout(
    output: str,
    max_bytes: int,
    spill_dir: Path,
    *,
    ensure_dir: Callable[[Path], None],
    write_file: Callable[[Path, str], None],
) -> tuple[str, bool, Optional[str]]:
    """Apply 40% head / 60% tail truncation and spill full stdout to disk when exceeded."""
    encoded = output.encode("utf-8", errors="replace")
    if max_bytes <= 0 or len(encoded) <= max_bytes:
        return output, False, None

    ensure_dir(spill_dir)
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    spill_file = spill_dir / f"stdout-{stamp}-{digest}.txt"
    write_file(spill_file, output)

    # Reserve ~180 bytes for banner metadata
    budget = max(256, max_bytes - 180)
    head_budget = int(budget * 0.4)
    tail_budget = budget - head_budget

    head_str = encoded[:head_budget].decode("utf-8", errors="ignore")
    tail_str = encoded[-tail_budget:].decode("utf-8", errors="ignore") if tail_budget > 0 else ""
    omitted = len(encoded) - len(head_str.encode("utf-8")) - len(tail_str.encode("utf-8"))
    banner = (
        f"\n\n... [TRUNCATED {omitted} bytes (40% head / 60% tail); "
        f"full output saved to {spill_file.as_posix()}] ...\n\n"
    )
    return f"{head_str}{banner}{tail_str}", True, spill_file.as_posix()


class _LoopbackTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class TrinityLoopbackRpcServer:
    """In-process ephemeral localhost RPC server exposing read-only domain tools to sandbox scripts."""

    def __init__(self, handlers: dict[str, Callable[..., Any]], expected_token: str) -> None:
        self._handlers = handlers
        self._expected_token = expected_token
        self._server: Optional[_LoopbackTCPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0

    def __enter__(self) -> "TrinityLoopbackRpcServer":
        parent = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                raw = self.rfile.readline(262144)
                if not raw:
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._reply({"ok": False, "error": f"Invalid JSON request: {exc}"})
                    return

                req_token = str(req.get("token", ""))
                if not hmac.compare_digest(req_token, parent._expected_token):
                    self._reply({"ok": False, "error": "Unauthorized RPC token"})
                    return

                method = str(req.get("method", ""))
                fn = parent._handlers.get(method)
                if fn is None:
                    self._reply({"ok": False, "error": f"Unknown RPC method: {method}"})
                    return

                kwargs = req.get("kwargs") or {}
                if not isinstance(kwargs, dict):
                    self._reply({"ok": False, "error": "kwargs must be an object"})
                    return

                try:
                    result = fn(**kwargs)
                    self._reply({"ok": True, "result": result})
                except Exception as exc:
                    self._reply({"ok": False, "error": str(exc)})

            def _reply(self, payload: dict[str, Any]) -> None:
                data = (json.dumps(payload, ensure_ascii=False, default=str) + "\n").encode("utf-8")
                self.wfile.write(data)

        self._server = _LoopbackTCPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
            self._thread = None


def build_trinity_tools_stub() -> str:
    """Generate the read-only trinity_tools.py client module exposed inside the scratch kernel."""
    return '''"""Read-only bridge from Trinity sandbox scripts to host domain tools over loopback RPC."""
from __future__ import annotations

import json
import os
import socket


def _rpc_call(method: str, **kwargs):
    port = int(os.environ.get("TRINITY_RPC_PORT", "0"))
    token = os.environ.get("TRINITY_RPC_TOKEN", "")
    if port <= 0 or not token:
        raise RuntimeError("Trinity RPC bridge is not configured in this sandbox session.")
    payload = json.dumps({"token": token, "method": method, "kwargs": kwargs}, ensure_ascii=False) + "\\n"
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(payload.encode("utf-8"))
        chunks = []
        while True:
            buf = sock.recv(65536)
            if not buf:
                break
            chunks.append(buf)
            if b"\\n" in buf:
                break
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise RuntimeError(f"Empty response from Trinity RPC method '{method}'")
    resp = json.loads(raw)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "Unknown RPC error"))
    return resp.get("result")


def list_methods() -> list[str]:
    """List read-only domain RPC methods available inside this sandbox kernel."""
    return _rpc_call("list_methods")


def get_portfolio_snapshot():
    """Fetch current portfolio holdings, NAV, and allocation breakdown."""
    return _rpc_call("get_portfolio_snapshot")


def get_portfolio_analytics():
    """Fetch portfolio return, HHI diversification, beta, and volatility metrics."""
    return _rpc_call("get_portfolio_analytics")


def get_equity_report(ticker: str):
    """Fetch the latest stored Equity Research report for a ticker."""
    return _rpc_call("get_equity_report", ticker=ticker)


def get_market_data_snapshot(ticker: str):
    """Fetch current market price, valuation ratios, and financial statements for a ticker."""
    return _rpc_call("get_market_data_snapshot", ticker=ticker)


def get_macro_snapshot():
    """Fetch macro indicators, DXY, Treasury yields, and global sentiment."""
    return _rpc_call("get_macro_snapshot")


def get_kanban_and_routines():
    """Fetch active Kanban research cards and monitored thesis routines."""
    return _rpc_call("get_kanban_and_routines")


def run_skill_script(skill_name: str, script_name: str, **kwargs):
    """Execute an approved script from an active skill's scripts/ directory and return stdout/JSON."""
    return _rpc_call(
        "run_skill_script",
        skill_name=skill_name,
        script_name=script_name,
        kwargs_json=json.dumps(kwargs, ensure_ascii=False, default=str),
    )


def get_skill_args() -> dict:
    """Read parsed JSON arguments passed into a skill helper script."""
    raw = os.environ.get("TRINITY_SKILL_ARGS", "{}") or "{}"
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}
'''


@dataclass
class _SessionKernelState:
    session_id: str
    execution_count: int = 0
    variables: dict[str, Any] = field(default_factory=dict)
    definitions: list[str] = field(default_factory=list)


class SessionKernelManager:
    """Manages session-scoped persistent Python execution states (LRU capped at 8 sessions)."""

    MAX_KERNELS = 8

    def __init__(
        self,
        sandbox_root: Path,
        rpc_handlers_factory: Optional[Callable[[], dict[str, Callable[..., Any]]]] = None,
        *,
        ensure_dir: Callable[[Path], None],
        write_file: Callable[[Path, str], None],
        unlink_file: Callable[[Path], None],
    ) -> None:
        self._sandbox_root = Path(sandbox_root).resolve()
        self._rpc_handlers_factory = rpc_handlers_factory
        self._ensure_dir = ensure_dir
        self._write_file = write_file
        self._unlink_file = unlink_file
        self._kernels: OrderedDict[str, _SessionKernelState] = OrderedDict()
        self._lock = threading.Lock()

    def _get_or_create(self, session_id: str, reset: bool = False) -> _SessionKernelState:
        with self._lock:
            if reset and session_id in self._kernels:
                del self._kernels[session_id]
            state = self._kernels.get(session_id)
            if state is None:
                state = _SessionKernelState(session_id=session_id)
                self._kernels[session_id] = state
                while len(self._kernels) > self.MAX_KERNELS:
                    self._kernels.popitem(last=False)
            else:
                self._kernels.move_to_end(session_id)
            return state

    def reset_kernel(self, session_id: str) -> None:
        with self._lock:
            self._kernels.pop(session_id, None)

    def get_execution_count(self, session_id: str) -> int:
        with self._lock:
            state = self._kernels.get(session_id)
            return state.execution_count if state else 0

    def _build_rpc_handlers(self) -> dict[str, Callable[..., Any]]:
        handlers: dict[str, Callable[..., Any]] = {}
        if self._rpc_handlers_factory is not None:
            handlers.update(self._rpc_handlers_factory() or {})
        handlers["run_skill_script"] = self._rpc_run_skill_script
        available = sorted(handlers.keys())
        handlers["list_methods"] = lambda: available
        return handlers

    def _rpc_run_skill_script(self, skill_name: str, script_name: str, kwargs_json: str = "{}") -> str:
        safe_skill = "".join(ch for ch in skill_name if ch.isalnum() or ch in ("_", "-")).strip()
        safe_script = Path(script_name).name
        if not safe_skill or not safe_script.endswith(".py"):
            raise ValueError("Invalid skill or script name")
        script_path = self._sandbox_root / "skills" / safe_skill / "scripts" / safe_script
        if not script_path.is_file():
            raise FileNotFoundError(f"Skill script not found: {safe_skill}/scripts/{safe_script}")
        code = script_path.read_text(encoding="utf-8")
        ast_res = validate_scratch_python(code)
        if not ast_res.is_safe:
            raise PermissionError(f"Skill script failed AST guard: {', '.join(ast_res.violations)}")
        try:
            args_dict = json.loads(kwargs_json) if kwargs_json else {}
        except json.JSONDecodeError:
            args_dict = {}
        kernel_dir = (self._sandbox_root / "scratch" / ".kernel").resolve()
        self._ensure_dir(kernel_dir)
        self._write_file(kernel_dir / "trinity_tools.py", build_trinity_tools_stub())

        env = {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONPATH"] = str(kernel_dir)
        env["TRINITY_SKILL_ARGS"] = json.dumps(args_dict, ensure_ascii=False)
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(script_path.parent),
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
        )
        combined = proc.stdout or ""
        if proc.stderr:
            combined = f"{combined}\n[stderr]:\n{proc.stderr}" if combined else proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(f"Skill script exited with code {proc.returncode}: {combined.strip()}")
        return combined.strip()

    def execute(
        self,
        filename: str,
        code: str,
        session_id: str = "default",
        reset_kernel: bool = False,
        timeout_seconds: int = 10,
        max_output_bytes: int = 65536,
    ) -> SandboxExecutionResult:
        """Validate AST and execute script inside a session-persistent sandbox kernel."""
        ast_result = validate_scratch_python(code)
        if not ast_result.is_safe:
            return SandboxExecutionResult(
                filename=filename,
                is_success=False,
                output=f"AST Security Violation: {'; '.join(ast_result.violations)}",
                exit_code=1,
                duration_seconds=0.0,
                violations=ast_result.violations,
                execution_count=self.get_execution_count(session_id),
            )

        scratch_dir = (self._sandbox_root / "scratch").resolve()
        kernel_dir = (scratch_dir / ".kernel").resolve()
        spill_dir = (scratch_dir / "spill").resolve()
        self._ensure_dir(scratch_dir)
        self._ensure_dir(kernel_dir)

        safe_name = Path(filename).name
        if not safe_name.endswith(".py"):
            safe_name = f"{safe_name}.py"
        script_path = scratch_dir / safe_name
        self._write_file(script_path, code)

        # Ensure trinity_tools.py client stub is up to date inside kernel_dir
        stub_path = kernel_dir / "trinity_tools.py"
        self._write_file(stub_path, build_trinity_tools_stub())

        state = self._get_or_create(session_id or "default", reset=reset_kernel)
        run_id = secrets.token_hex(8)
        state_in_path = kernel_dir / f"state_{run_id}.json"
        runner_path = kernel_dir / f"runner_{run_id}.py"

        with self._lock:
            state.execution_count += 1
            current_exec_count = state.execution_count
            payload = {
                "variables": state.variables,
                "definitions": state.definitions[-40:],
            }
        self._write_file(state_in_path, json.dumps(payload, ensure_ascii=False))

        # The runner carries the code itself: another run may overwrite the shared script file before it starts.
        runner_source = (
            "import json, os, sys, traceback\n"
            "from pathlib import Path\n"
            + _decode_kernel_variables_source()
            + f"""
_KERNEL_DIR = {json.dumps(str(kernel_dir))}
_SCRIPT_PATH = {json.dumps(str(script_path))}
_STATE_PATH = {json.dumps(str(state_in_path))}
if _KERNEL_DIR not in sys.path:
    sys.path.insert(0, _KERNEL_DIR)

with open(_STATE_PATH, "r", encoding="utf-8") as _f:
    _prior = json.load(_f)

_ns = {{"__name__": "__main__", "__file__": _SCRIPT_PATH}}
for _k, _v in _prior.get("variables", {{}}).items():
    _ns[_k] = _trinity_decode_val(_v)
for _def_src in _prior.get("definitions", []):
    try:
        exec(compile(_def_src, "<kernel_history>", "exec"), _ns, _ns)
    except Exception:
        pass

_code = {code!r}
_exit_code = 0
try:
    exec(compile(_code, _SCRIPT_PATH, "exec"), _ns, _ns)
except SystemExit as _se:
    _exit_code = int(_se.code) if isinstance(_se.code, int) else 0
except Exception:
    traceback.print_exc()
    _exit_code = 1

if _exit_code == 0:
    _saved = {{}}
    for _k, _v in _ns.items():
        if _k.startswith("_") or callable(_v) or type(_v).__name__ == "module":
            continue
        try:
            _saved[_k] = _trinity_encode_val(_v)
        except Exception:
            pass
    try:
        Path(_STATE_PATH).write_text(json.dumps({{"variables": _saved}}, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

sys.exit(_exit_code)
"""
        )
        self._write_file(runner_path, runner_source)

        rpc_token = secrets.token_hex(16)
        handlers = self._build_rpc_handlers()

        start = time.monotonic()
        output = ""
        exit_code = 1
        try:
            with TrinityLoopbackRpcServer(handlers=handlers, expected_token=rpc_token) as rpc_srv:
                env = {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}
                env["PYTHONIOENCODING"] = "utf-8"
                env["PYTHONUTF8"] = "1"
                env["TRINITY_RPC_PORT"] = str(rpc_srv.port)
                env["TRINITY_RPC_TOKEN"] = rpc_token
                proc = subprocess.run(
                    [sys.executable, str(runner_path)],
                    cwd=str(scratch_dir),
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_seconds,
                    env=env,
                )
                exit_code = proc.returncode
                combined = proc.stdout or ""
                if proc.stderr:
                    combined = f"{combined}\n[stderr]:\n{proc.stderr}" if combined else proc.stderr
                output = combined.strip() or "(no stdout)"
        except subprocess.TimeoutExpired:
            exit_code = 124
            output = f"Execution timed out after {timeout_seconds} seconds."
        except Exception as exc:
            exit_code = 1
            output = f"Execution error: {exc}"
        finally:
            if exit_code == 0 and state_in_path.exists():
                try:
                    updated_payload = json.loads(state_in_path.read_text(encoding="utf-8"))
                    new_vars = updated_payload.get("variables")
                    new_defs = _extract_reusable_definitions(code)
                    with self._lock:
                        if isinstance(new_vars, dict):
                            state.variables = new_vars
                        if new_defs:
                            state.definitions.extend(new_defs)
                            state.definitions = state.definitions[-40:]
                except Exception:
                    pass
            for tmp_file in (runner_path, state_in_path):
                try:
                    self._unlink_file(tmp_file)
                except Exception:
                    pass

        duration = round(time.monotonic() - start, 3)
        truncated_output, was_truncated, spill_path = truncate_and_spill_stdout(
            output,
            max_bytes=max_output_bytes,
            spill_dir=spill_dir,
            ensure_dir=self._ensure_dir,
            write_file=self._write_file,
        )

        return SandboxExecutionResult(
            filename=safe_name,
            is_success=(exit_code == 0),
            output=truncated_output,
            exit_code=exit_code,
            duration_seconds=duration,
            violations=(),
            execution_count=current_exec_count,
            stdout_truncated=was_truncated,
            stdout_spill_path=spill_path,
        )
