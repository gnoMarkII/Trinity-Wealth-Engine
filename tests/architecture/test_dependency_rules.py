"""Phase 0 Gate: Architecture AST Dependency Rules & Layer Invariants.

Asserts layer boundaries and dependency directions using AST parsing:
- Domain isolation (no framework/adapter/api/sqlite/yfinance/langchain imports)
- Application isolation (no concrete adapter imports)
- Lower layer isolation (tools/agents/application must not import api.* unless tracked)
- Raw DAO isolation (no commit/rollback calls)
- No unallowed sys.modules service locator lookups in production code
- All exceptions are strictly tracked in allowlists with owners, removal phases, and removal conditions
"""
import ast
import os
import re
from pathlib import Path
import subprocess
import pytest

from tests.architecture.allowlists import ARCHITECTURE_ALLOWLIST, is_allowed

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _get_imports(file_path: Path) -> list[tuple[int, str]]:
    """Parse python file and extract all imported module names (resolving relative imports) with line numbers."""
    with open(file_path, "r", encoding="utf-8-sig") as f:
        content = f.read()

    tree = ast.parse(content, filename=str(file_path))
    rel_no_ext = file_path.resolve().relative_to(PROJECT_ROOT).with_suffix("")
    pkg_parts = list(rel_no_ext.parts[:-1])
    imports: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                trim = max(0, len(pkg_parts) - (node.level - 1))
                base = pkg_parts[:trim]
                if node.module:
                    mod_path = ".".join(base + node.module.split("."))
                    imports.append((node.lineno, mod_path))
                    for alias in node.names:
                        if alias.name != "*":
                            imports.append((node.lineno, f"{mod_path}.{alias.name}"))
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            imports.append((node.lineno, ".".join(base + [alias.name])))
            elif node.module:
                imports.append((node.lineno, node.module))
                for alias in node.names:
                    if alias.name != "*":
                        imports.append((node.lineno, f"{node.module}.{alias.name}"))
    return imports


def _is_injected_port_or_in_memory_receiver(expr: ast.AST) -> bool:
    """Return True if attribute receiver is an injected port (self._*) or stdlib wave module."""
    if isinstance(expr, ast.Name) and expr.id == "wave":
        return True
    if (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "self"
        and expr.attr.startswith("_")
    ):
        return True
    return False


def _find_direct_filesystem_io(file_path: Path) -> list[tuple[int, str]]:
    """Detect direct filesystem I/O calls (excluding calls through injected self._* ports)."""
    forbidden_builtins = {"open"}
    forbidden_path_methods = {"open", "read_text", "write_text", "write_bytes", "mkdir", "unlink"}
    forbidden_os_methods = {"remove", "unlink", "makedirs", "mkdir", "replace"}

    with open(file_path, "r", encoding="utf-8-sig") as f:
        tree = ast.parse(f.read(), filename=str(file_path))

    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in forbidden_builtins:
            hits.append((node.lineno, f"{func.id}()"))
        elif isinstance(func, ast.Attribute):
            if (
                isinstance(func.value, ast.Name)
                and func.value.id == "os"
                and func.attr in forbidden_os_methods
            ):
                hits.append((node.lineno, f"os.{func.attr}()"))
            elif func.attr in forbidden_path_methods and not _is_injected_port_or_in_memory_receiver(func.value):
                hits.append((node.lineno, f".{func.attr}()"))
    return hits


def _find_sys_modules_lookups(file_path: Path) -> list[tuple[int, str]]:
    """Detect AST nodes accessing sys.modules."""
    with open(file_path, "r", encoding="utf-8-sig") as f:
        content = f.read()

    tree = ast.parse(content, filename=str(file_path))
    lookups = []

    for node in ast.walk(tree):
        # Match sys.modules.get("...") or sys.modules[...]
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                if isinstance(node.func.value, ast.Attribute) and isinstance(node.func.value.value, ast.Name):
                    if node.func.value.value.id == "sys" and node.func.value.attr == "modules":
                        arg_str = ""
                        if node.args and isinstance(node.args[0], ast.Constant):
                            arg_str = str(node.args[0].value)
                        lookups.append((node.lineno, arg_str))
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name):
                if node.value.value.id == "sys" and node.value.attr == "modules":
                    arg_str = ""
                    if isinstance(node.slice, ast.Constant):
                        arg_str = str(node.slice.value)
                    lookups.append((node.lineno, arg_str))
    return lookups


def test_domain_layer_isolation():
    """Domain layers must not import infrastructure, frameworks, adapters, HTTP/LLM SDKs, or perform disk I/O."""
    pure_core_dirs = [
        PROJECT_ROOT / "core" / "investor_essence",
        PROJECT_ROOT / "core" / "portfolio",
        PROJECT_ROOT / "core" / "portfolio_advisory",
        PROJECT_ROOT / "core" / "opportunity_finder",
        PROJECT_ROOT / "core" / "promise_check",
        PROJECT_ROOT / "core" / "equity_analytics",
        PROJECT_ROOT / "core" / "equity_screener",
        PROJECT_ROOT / "core" / "event_study",
        PROJECT_ROOT / "core" / "sandbox",
        PROJECT_ROOT / "core" / "news_digest",
        PROJECT_ROOT / "core" / "roundtable",
        PROJECT_ROOT / "core" / "macro",
        PROJECT_ROOT / "core" / "resilience",
        PROJECT_ROOT / "core" / "arena",
        PROJECT_ROOT / "core" / "thesis",
    ]
    domain_dirs = [
        *pure_core_dirs,
        PROJECT_ROOT / "tools" / "portfolio" / "domain",
        PROJECT_ROOT / "tools" / "market" / "financials" / "domain",
        PROJECT_ROOT / "tools" / "market" / "ohlcv" / "domain",
        PROJECT_ROOT / "tools" / "market" / "terminal_v2" / "domain",
        PROJECT_ROOT / "tools" / "macro" / "sector_rotation" / "domain",
    ]

    forbidden_patterns = [
        "fastapi",
        "sqlite3",
        "yfinance",
        "langchain",
        "langchain_core",
        "langgraph",
        "langsmith",
        "requests",
        "httpx",
        "aiohttp",
        "urllib.request",
        "google.genai",
        "openai",
        "anthropic",
        "curl_cffi",
        "sentence_transformers",
        "api",
        "application",
        "tools.portfolio.adapters",
        "tools.market.financials.adapters",
        "tools.market.ohlcv.adapters",
        "tools.market.terminal_v2.adapters",
    ]

    pure_core_set = set(pure_core_dirs)
    violations = []
    for domain_dir in domain_dirs:
        if not domain_dir.is_dir():
            continue
        is_pure_core = domain_dir in pure_core_set
        for root, _, files in os.walk(domain_dir):
            for file in files:
                if file.endswith(".py"):
                    file_path = Path(root) / file
                    rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
                    for lineno, imported in _get_imports(file_path):
                        for forbidden in forbidden_patterns:
                            if imported == forbidden or imported.startswith(forbidden + "."):
                                if not is_allowed(rel_path, imported, "forbidden_domain_import"):
                                    violations.append(f"{rel_path}:{lineno} imports '{imported}' (forbidden in domain)")
                        if is_pure_core and (imported == "pydantic" or imported.startswith("pydantic.")):
                            if not is_allowed(rel_path, imported, "forbidden_domain_import"):
                                violations.append(f"{rel_path}:{lineno} imports '{imported}' (forbidden in pure core domain)")
                    if is_pure_core:
                        for lineno, call_name in _find_direct_filesystem_io(file_path):
                            violations.append(f"{rel_path}:{lineno} performs direct filesystem I/O '{call_name}'")

    assert not violations, "Domain layer violations found:\n" + "\n".join(violations)


def test_portfolio_services_do_not_import_adapters():
    """Application services must not import concrete adapters, HTTP/LLM SDKs, or legacy modules."""
    services_dir = PROJECT_ROOT / "tools" / "portfolio" / "services"
    assert services_dir.is_dir(), "Missing portfolio services directory"

    forbidden_sdks = ("requests", "httpx", "aiohttp", "urllib.request", "google.genai", "openai", "anthropic")
    violations = []
    for root, _, files in os.walk(services_dir):
        for file in files:
            if file.endswith(".py"):
                file_path = Path(root) / file
                rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
                for lineno, imported in _get_imports(file_path):
                    if "tools.portfolio.adapters" in imported:
                        if not is_allowed(rel_path, imported, "adapter_in_application_service"):
                            violations.append(f"{rel_path}:{lineno} imports adapter '{imported}'")
                    if imported == "tools.portfolio.journal" or imported.startswith("tools.portfolio.journal."):
                        if not is_allowed(rel_path, imported, "forbidden_service_import"):
                            violations.append(f"{rel_path}:{lineno} imports legacy module '{imported}'")
                    for sdk in forbidden_sdks:
                        if imported == sdk or imported.startswith(sdk + "."):
                            if not is_allowed(rel_path, imported, "forbidden_service_import"):
                                violations.append(f"{rel_path}:{lineno} imports HTTP/LLM SDK '{imported}'")

    assert not violations, "Portfolio services importing concrete adapters or SDKs:\n" + "\n".join(violations)


def test_application_and_portfolio_services_do_not_perform_direct_filesystem_io():
    """Application services and portfolio services must delegate disk I/O to injected ports/adapters."""
    check_dirs = [
        PROJECT_ROOT / "application",
        PROJECT_ROOT / "tools" / "portfolio" / "services",
    ]
    violations = []
    for base_dir in check_dirs:
        if not base_dir.is_dir():
            continue
        for file_path in sorted(base_dir.rglob("*.py")):
            if "__pycache__" in file_path.parts:
                continue
            rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
            for lineno, call_name in _find_direct_filesystem_io(file_path):
                violations.append(f"{rel_path}:{lineno} calls direct filesystem I/O '{call_name}'")
    assert not violations, "Application / portfolio services performing direct filesystem I/O:\n" + "\n".join(violations)


def test_application_and_router_layers_do_not_import_infrastructure():
    """Application code depends on ports; inbound routers never reach DB/providers."""
    application_dirs = [PROJECT_ROOT / "application"]
    application_dirs.extend(
        [
            PROJECT_ROOT / "tools" / "market" / "ohlcv" / "application",
            PROJECT_ROOT / "tools" / "market" / "financials" / "application",
            PROJECT_ROOT / "tools" / "market" / "terminal_v2" / "application",
        ]
    )
    application_files = [
        PROJECT_ROOT / "tools" / "market" / "financials" / "service.py",
        # The legacy OHLCV facade may delegate to its bootstrap factory, but
        # must not import or construct concrete adapters itself.
        PROJECT_ROOT / "tools" / "market" / "ohlcv" / "service.py",
    ]
    application_forbidden = (
        "api.db",
        "api.state_db",
        "sqlite3",
        "yfinance",
        "fastapi",
        "requests",
        "httpx",
        "aiohttp",
        "urllib.request",
        "google.genai",
        "openai",
        "anthropic",
        "tools.portfolio.adapters",
        "tools.market.adapters",
        "tools.macro.adapters",
        "tools.investor_essence.adapters",
        "tools.content.notebooklm.adapter",
    )

    def _is_forbidden_app_import(imported: str) -> bool:
        if ".adapters." in imported or imported.endswith(".adapters"):
            return True
        return any(imported == pattern or imported.startswith(pattern + ".") for pattern in application_forbidden)

    violations = []
    for base_dir in application_dirs:
        if not base_dir.is_dir():
            continue
        for root, _, files in os.walk(base_dir):
            for file in files:
                if not file.endswith(".py"):
                    continue
                path = Path(root) / file
                rel = path.relative_to(PROJECT_ROOT).as_posix()
                for lineno, imported in _get_imports(path):
                    if _is_forbidden_app_import(imported):
                        if not is_allowed(rel, imported, "infrastructure_import"):
                            violations.append(f"{rel}:{lineno} imports '{imported}'")
    for path in application_files:
        if not path.is_file():
            continue
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        for lineno, imported in _get_imports(path):
            if _is_forbidden_app_import(imported):
                if not is_allowed(rel, imported, "infrastructure_import"):
                    violations.append(f"{rel}:{lineno} imports '{imported}'")
    assert not violations, "Application layer infrastructure imports found:\n" + "\n".join(violations)

    router_forbidden = (
        "api.db",
        "api.state_db",
        "api.compatibility",
        "api.news_funnel_cards",
        "sqlite3",
        "yfinance",
        "sys",
        "tools.archivist",
        "tools.market.asset_resolver",
        "tools.market.calendar",
        "tools.market.earnings",
    )
    for root, _, files in os.walk(PROJECT_ROOT / "api" / "routers"):
        for file in files:
            if not file.endswith(".py"):
                continue
            path = Path(root) / file
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            for lineno, imported in _get_imports(path):
                if any(imported == pattern or imported.startswith(pattern + ".") for pattern in router_forbidden):
                    if not is_allowed(rel, imported, "router_infrastructure_import"):
                        violations.append(f"{rel}:{lineno} imports '{imported}'")
    assert not violations, "Router infrastructure imports found:\n" + "\n".join(violations)


def test_routers_are_http_only_and_do_not_perform_filesystem_io():
    """Routers parse/map requests; files and providers belong to adapters."""
    forbidden_calls = {"open", "read_text", "write_text", "glob", "rglob", "iterdir", "mkdir", "unlink"}
    violations = []
    for root, _, files in os.walk(PROJECT_ROOT / "api" / "routers"):
        for file in files:
            if not file.endswith(".py"):
                continue
            path = Path(root) / file
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            with open(path, "r", encoding="utf-8-sig") as handle:
                tree = ast.parse(handle.read(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Name) and func.id in forbidden_calls:
                        violations.append(f"{rel}:{node.lineno} calls filesystem function '{func.id}()'")
                    elif isinstance(func, ast.Attribute) and func.attr in forbidden_calls:
                        violations.append(f"{rel}:{node.lineno} calls filesystem method '{func.attr}()'")
    assert not violations, "Routers performing filesystem I/O:\n" + "\n".join(violations)


def test_background_workers_use_compatibility_adapter_not_state_db_directly():
    """Worker entry points must depend on an outbound adapter boundary."""
    worker_files = [
        PROJECT_ROOT / "api" / "jobs.py",
        PROJECT_ROOT / "api" / "notebooklm_worker.py",
        PROJECT_ROOT / "api" / "news_funnel_cards.py",
    ]
    workers_dir = PROJECT_ROOT / "api" / "workers"
    if workers_dir.is_dir():
        worker_files.extend(sorted(workers_dir.glob("*.py")))
    violations = []
    for path in worker_files:
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        for lineno, imported in _get_imports(path):
            if imported == "api.state_db" or imported.startswith("api.state_db."):
                violations.append(f"{rel}:{lineno} imports '{imported}' directly")
    assert not violations, "Background workers importing state_db directly:\n" + "\n".join(violations)


def test_job_entrypoint_has_one_workflow_owner():
    """The API queue must delegate graph execution to the agent driver only once."""
    path = PROJECT_ROOT / "api" / "jobs.py"
    source = path.read_text(encoding="utf-8-sig")
    assert "_legacy_default_run_fn" not in source
    imports = _get_imports(path)
    forbidden = [
        imported
        for _, imported in imports
        if imported == "langgraph"
        or imported.startswith("langgraph.")
            or imported in {
            "agents.news_youtube_flow",
            "agents.news_funnel_flow",
        }
    ]
    assert not forbidden, "api/jobs.py still owns graph execution: " + ", ".join(forbidden)


def test_insider_sync_pipeline_has_provider_boundary():
    """The pipeline only reads what its adapter fetched."""
    pipeline = (PROJECT_ROOT / "tools" / "market" / "sec_form4_pipeline.py").read_text(
        encoding="utf-8-sig"
    )
    provider = (PROJECT_ROOT / "tools" / "market" / "adapters" / "insider_provider.py").read_text(
        encoding="utf-8-sig"
    )
    assert "import yfinance" not in pipeline
    assert "import yfinance" in provider
    assert "insider_provider" not in pipeline


def test_composition_root_does_not_import_route_facades():
    """Concrete wiring must not depend backwards on inbound route modules."""
    paths = [PROJECT_ROOT / "api" / "dependencies.py", *(PROJECT_ROOT / "api" / "composition").glob("*.py")]
    forbidden = [
        imported
        for path in paths
        for _, imported in _get_imports(path)
        if imported.startswith("api.routes_") or imported == "api.news_funnel_cards"
    ]
    assert not forbidden, "Composition root imports inbound compatibility modules: " + ", ".join(forbidden)


def test_main_uses_canonical_routers_only():
    """The production app must not assemble itself through route facades."""
    path = PROJECT_ROOT / "api" / "main.py"
    imports = _get_imports(path)
    forbidden = [
        imported
        for _, imported in imports
        if imported.startswith("api.routes_")
    ]
    assert not forbidden, "api/main.py imports compatibility route facades: " + ", ".join(forbidden)


def test_canonical_router_packages_do_not_import_compatibility_modules():
    """Canonical router package initializers must stay free of legacy seams."""
    package_files = (
        PROJECT_ROOT / "api" / "routers" / "portfolio" / "__init__.py",
        PROJECT_ROOT / "api" / "routers" / "equity" / "__init__.py",
    )
    violations = []
    for path in package_files:
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        for lineno, imported in _get_imports(path):
            if imported.startswith("api.compatibility") or imported.startswith("api.routes_"):
                violations.append(f"{rel}:{lineno} imports '{imported}'")
    assert not violations, "Canonical router packages import compatibility modules:\n" + "\n".join(violations)


def test_legacy_state_adapter_has_explicit_operations():
    """Compatibility bridges must not become untyped service locators."""
    source = (PROJECT_ROOT / "api" / "db" / "legacy_adapter.py").read_text(encoding="utf-8-sig")
    assert "def __getattr__" not in source


def test_lower_layers_do_not_import_api():
    """Tools, Agents, and Application must not import API layer unless tracked in allowlist."""
    check_dirs = [
        PROJECT_ROOT / "tools",
        PROJECT_ROOT / "agents",
        PROJECT_ROOT / "application",
    ]

    violations = []
    for base_dir in check_dirs:
        for root, _, files in os.walk(base_dir):
            for file in files:
                if file.endswith(".py"):
                    file_path = Path(root) / file
                    rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
                    for lineno, imported in _get_imports(file_path):
                        if imported == "api" or imported.startswith("api."):
                            if not is_allowed(rel_path, imported, "lower_layer_imports_api"):
                                violations.append(
                                    f"{rel_path}:{lineno} imports '{imported}' (lower layer -> api violation)"
                                )

    assert not violations, "Lower layer importing API layer:\n" + "\n".join(violations)


def test_dao_no_commit_or_rollback():
    """Raw DAO files in api/db/repositories must not call .commit(), .rollback(), or SQL COMMIT/ROLLBACK."""
    repo_dir = PROJECT_ROOT / "api" / "db" / "repositories"
    assert repo_dir.is_dir(), "Missing repositories directory"

    violations = []
    for file_path in sorted(repo_dir.rglob("*.py")):
        if "__pycache__" in file_path.parts:
            continue
        rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
        with open(file_path, "r", encoding="utf-8-sig") as f:
            content = f.read()
        tree = ast.parse(content, filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("commit", "rollback"):
                    violations.append(f"{rel_path}:{node.lineno} calls forbidden method '{node.func.attr}()' on connection")
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "executescript":
                    sql_arg = node.args[0] if node.args else None
                    if isinstance(sql_arg, ast.Constant) and isinstance(sql_arg.value, str):
                        upper_sql = sql_arg.value.upper()
                        if "COMMIT" in upper_sql or "ROLLBACK" in upper_sql:
                            violations.append(f"{rel_path}:{node.lineno} executescript() contains COMMIT/ROLLBACK")

    assert not violations, "Raw DAOs calling transaction methods directly:\n" + "\n".join(violations)


def test_raw_daos_do_not_construct_connections():
    """Raw SQL repositories must receive a connection from their caller (never call sqlite3.connect or api.db.connection)."""
    repo_dir = PROJECT_ROOT / "api" / "db" / "repositories"
    violations = []
    for file_path in sorted(repo_dir.rglob("*.py")):
        if "__pycache__" in file_path.parts:
            continue
        rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
        for lineno, imported in _get_imports(file_path):
            if imported == "api.db.connection" or imported.startswith("api.db.connection."):
                violations.append(f"{rel_path}:{lineno} imports connection factory '{imported}'")
        with open(file_path, "r", encoding="utf-8-sig") as f:
            tree = ast.parse(f.read(), filename=str(file_path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "sqlite3"
                and node.func.attr == "connect"
            ):
                violations.append(f"{rel_path}:{node.lineno} constructs raw sqlite3.connect() directly")

    assert not violations, "Raw DAOs importing or constructing connections:\n" + "\n".join(violations)


def test_db_uow_exposes_typed_workflow_boundary_without_dynamic_dao_proxy():
    """The UoW must expose a concrete workflow adapter, not a dynamic DAO service locator."""
    path = PROJECT_ROOT / "api" / "db" / "uow.py"
    source = path.read_text(encoding="utf-8-sig")
    assert "class _ConnectionBoundDao" not in source
    assert "def __getattr__" not in source
    assert "def earnings_call_workflow" in source
    assert "SqliteEarningsCallWorkflowAdapter" in source


def test_insider_sync_adapter_receives_provider_from_composition_root():
    """SQLite infrastructure must not instantiate the yfinance provider itself."""
    adapter_paths = sorted((PROJECT_ROOT / "api" / "db" / "adapters").glob("*.py"))
    assert any("class SqliteInsiderSyncAdapter" in path.read_text(encoding="utf-8-sig") for path in adapter_paths)
    forbidden = [
        imported
        for path in adapter_paths
        for _, imported in _get_imports(path)
        if imported == "tools.market.adapters.insider_provider"
        or imported.startswith("tools.market.adapters.insider_provider.")
    ]
    assert not forbidden, "SQLite adapter constructs a concrete insider provider: " + ", ".join(forbidden)

    assert not any("YFinanceInsiderHistoryAdapter" in path.read_text(encoding="utf-8-sig") for path in adapter_paths)


def test_sqlite_adapters_are_imported_from_their_package():
    """One way in: what a test puts in the package's place counts for everybody."""
    package = PROJECT_ROOT / "api" / "db" / "adapters"
    around = [
        path.relative_to(PROJECT_ROOT).as_posix()
        for layer in ("agents", "api", "application", "core", "schemas", "scripts", "tools", "validators")
        for path in (PROJECT_ROOT / layer).rglob("*.py")
        if path.parent != package
        and any(module.startswith("api.db.adapters.") for module in re.findall(r"(?:from|import) +([\w.]+)", path.read_text(encoding="utf-8-sig")))
    ]
    assert not around, "import it from api.db.adapters instead"


def test_no_unallowed_sys_modules_in_production():
    """Production code must not use sys.modules as a dynamic service locator unless tracked in allowlist."""
    check_dirs = [
        PROJECT_ROOT / "tools",
        PROJECT_ROOT / "agents",
        PROJECT_ROOT / "application",
        PROJECT_ROOT / "core",
        PROJECT_ROOT / "api",
    ]

    violations = []
    for base_dir in check_dirs:
        for root, _, files in os.walk(base_dir):
            for file in files:
                if file.endswith(".py"):
                    file_path = Path(root) / file
                    rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
                    lookups = _find_sys_modules_lookups(file_path)
                    for lineno, target_mod in lookups:
                        if not is_allowed(rel_path, target_mod, "sys_modules_lookup"):
                            violations.append(
                                f"{rel_path}:{lineno} uses sys.modules lookup for '{target_mod}'"
                            )

    assert not violations, "Unallowed sys.modules lookups in production code:\n" + "\n".join(violations)


def test_allowlist_entries_are_valid():
    """All allowlist entries must point to existing, actively matched violations (zero stale entries)."""
    stale = []
    for entry in ARCHITECTURE_ALLOWLIST:
        file_path = PROJECT_ROOT / entry.source_file
        assert file_path.is_file(), f"Allowlist entry file does not exist: {entry.source_file}"
        assert entry.owner, f"Allowlist entry missing owner: {entry.source_file}"
        assert entry.reason, f"Allowlist entry missing reason: {entry.source_file}"
        assert entry.removal_phase.startswith("Phase "), f"Invalid removal phase: {entry.removal_phase}"
        assert entry.removal_condition, f"Allowlist entry missing removal condition: {entry.source_file}"
        imports = [imp for _, imp in _get_imports(file_path)]
        if not any(imp == entry.imported_module or imp.startswith(entry.imported_module + ".") for imp in imports):
            stale.append(f"{entry.source_file} -> {entry.imported_module} ({entry.violation_type})")
    assert not stale, "Stale/unused allowlist entries must be removed:\n" + "\n".join(stale)


def test_core_and_application_modules_are_imported_by_production_code():
    """Phase 6 Gate: No stranded modules under core/ or application/ without a production caller."""
    prod_roots = ("api", "application", "agents", "core", "tools", "schemas")
    all_prod_files: list[Path] = []
    for dir_name in prod_roots:
        base_dir = PROJECT_ROOT / dir_name
        if not base_dir.is_dir():
            continue
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for file in files:
                if file.endswith(".py"):
                    all_prod_files.append(Path(root) / file)

    imported_by: dict[str, set[str]] = {}
    for file_path in all_prod_files:
        rel_no_ext = file_path.relative_to(PROJECT_ROOT).with_suffix("")
        importer_mod = ".".join(
            rel_no_ext.parts[:-1] if rel_no_ext.parts[-1] == "__init__" else rel_no_ext.parts
        )
        pkg_parts = list(rel_no_ext.parts[:-1])
        content = file_path.read_text(encoding="utf-8-sig")
        tree = ast.parse(content, filename=str(file_path))

        targets: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    targets.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    trim = max(0, len(pkg_parts) - (node.level - 1))
                    base = pkg_parts[:trim]
                    if node.module:
                        mod_path = ".".join(base + node.module.split("."))
                        targets.add(mod_path)
                        for alias in node.names:
                            if alias.name != "*":
                                targets.add(f"{mod_path}.{alias.name}")
                    else:
                        for alias in node.names:
                            if alias.name != "*":
                                targets.add(".".join(base + [alias.name]))
                elif node.module:
                    targets.add(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            targets.add(f"{node.module}.{alias.name}")

        for target in targets:
            imported_by.setdefault(target, set()).add(importer_mod)

    stranded: list[str] = []
    for file_path in all_prod_files:
        rel = file_path.relative_to(PROJECT_ROOT)
        if rel.parts[0] not in ("core", "application") or rel.name == "__init__.py":
            continue
        mod = ".".join(rel.with_suffix("").parts)
        if mod.startswith("application.investor_essence.testing"):
            continue
        external_importers = {
            importer
            for target, importers in imported_by.items()
            if target == mod or target.startswith(mod + ".")
            for importer in importers
            if importer != mod
        }
        if not external_importers:
            stranded.append(mod)

    assert not stranded, (
        "Found core/ or application/ modules with zero production callers (wire them or remove them):\n"
        + "\n".join(sorted(stranded))
    )


def test_tracked_review_artifacts_unmodified():
    """Phase 6 Gate: Tests and CLI runs must never mutate tracked review/ artifacts."""
    review_dir = PROJECT_ROOT / "review"
    if not (PROJECT_ROOT / ".git").exists() or not review_dir.is_dir():
        pytest.skip("Not running inside a git repository with review/ directory")

    result = subprocess.run(
        ["git", "status", "--porcelain", "--", "review/"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    dirty_lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert not dirty_lines, (
        "Tracked review/ artifacts were modified or polluted (use tmp_path in tests):\n"
        + "\n".join(dirty_lines)
    )
