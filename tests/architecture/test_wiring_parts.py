"""``api.dependencies`` is the only entrance to the wiring; its parts are in ``api/composition``."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import api.dependencies as deps

ROOT = Path(__file__).resolve().parents[2]
PARTS = sorted((ROOT / "api" / "composition").glob("*.py"))


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {node.module, *(f"{node.module}.{alias.name}" for alias in node.names)}
    return found


def test_everybody_asks_the_entrance_and_not_a_part():
    allowed = {ROOT / "api" / "dependencies.py", *PARTS}
    around = [
        path.relative_to(ROOT).as_posix()
        for layer in ("agents", "api", "application", "core", "schemas", "scripts", "tools", "validators")
        for path in (ROOT / layer).rglob("*.py")
        if path not in allowed and any(name.startswith("api.composition") for name in _imports(path))
    ]
    assert not around, "ask api.dependencies instead"


def test_a_part_asks_the_wiring_only_when_it_runs():
    """An import would keep the first service it saw, and what a test puts in its place would not count."""
    for path in PARTS:
        if path.name != "entrance.py":
            assert not {name for name in _imports(path) if name.startswith("api.dependencies")}, path.name


def _raise(*_args, **_kwargs):
    raise RuntimeError("not available")


@pytest.fixture
def made_up(monkeypatch):
    """A portfolio, digests and a watchlist put in the place of the real ones."""
    holding = SimpleNamespace(symbol="ACME", asset_type="Stock", units=2, market_value_thb=50.0, avg_cost_usd=1.0)
    state = SimpleNamespace(summary=SimpleNamespace(total_value_thb=200.0), holdings=(holding,), fx_rates={}, allocation_targets=())
    portfolio = SimpleNamespace(
        get_structured_portfolio_state=lambda **_: state,
        get_structured_goals=lambda **_: ({"name": "house"},),
        get_structured_watchlist=lambda **_: SimpleNamespace(items=(SimpleNamespace(symbol="ACME", target_price=3),)),
    )
    monkeypatch.setattr(deps, "get_portfolio_service", lambda: portfolio)
    monkeypatch.setattr(deps, "_confirmed_axis_reader", lambda _id: None)
    monkeypatch.setattr(deps, "get_digest_service", lambda: SimpleNamespace(
        get_daily_digest=lambda: {"has_digest": True, "digest": {"day": 1}}, get_weekly_digest=_raise))


def test_a_replaced_service_counts_in_every_part(made_up, monkeypatch):
    assert deps._read_daily_digest_snapshot() == {"day": 1} and deps._read_weekly_digest_snapshot() is None
    assert deps._read_watchlist_item_for_ticker("acme")["target_price"] == 3
    overview = deps._portfolio_state_reader()
    assert (overview["holdings"][0]["current_weight_pct"], overview["goals_progress"][0]["name"]) == (25.0, "house")

    monkeypatch.setattr(deps, "_read_offline_portfolio_advisory", lambda **_: {"holdings_advisory": [{"symbol": "ACME", "action_code": "HOLD"}]})
    assert deps._read_holding_advisory_for_ticker("ACME")["action_code"] == "HOLD"

    monkeypatch.setattr(deps, "_read_watchlist_items", lambda **_: [])
    assert deps._read_watchlist_item_for_ticker("ACME") is None  # a reader that uses another reader


def test_a_replaced_service_counts_in_the_export_and_in_hermes(made_up, monkeypatch):
    from tools.hermes_bridge import trinity_mcp_server as tools

    monkeypatch.setattr(deps, "_read_watchlist_item_for_ticker", lambda _sym: {"symbol": "replaced"})
    reader = deps.build_equity_notebooklm_export_service()._corpus_reader._inner
    given = {name: value for name, value in vars(reader).items() if callable(value)}
    assert {"symbol": "replaced"} in [value("ACME") for name, value in given.items() if "watchlist" in name]
    held = next(value for name, value in given.items() if "portfolio" in name and "overview" not in name)("ACME")
    assert (held["is_held"], held["current_weight_pct"]) == (True, 25.0)

    connected = [name for name, value in vars(tools).items() if name.startswith("_") and name.endswith(("_provider", "_dispatcher"))]
    for name in connected:
        monkeypatch.setattr(tools, name, None)
    deps.get_manager_chat_service()
    assert len(connected) == 23 and all(getattr(tools, name) for name in connected)
    assert json.loads(tools._digest_provider()) == {"day": 1}


def test_the_economy_goes_on_without_the_feeds_that_fail(monkeypatch):
    class Feeds:
        def __getattr__(self, _name):
            return _raise

        def get_metals_cot(self, commodity):
            return SimpleNamespace(as_of_date="2026-01-02", net_managed_money=1, percentile_52w=2, open_interest=3, is_stale=False)

    monkeypatch.setattr(deps, "get_terminal_data_service", Feeds)
    monkeypatch.setattr(deps, "get_terminal_service", _raise)
    monkeypatch.setattr(deps, "get_sector_rotation_service", _raise)
    monkeypatch.setattr(deps, "get_thai_hard_data_service", lambda: SimpleNamespace(get_snapshot=lambda: {"records": [{"series_id": "x", "value": 1}, {"value": None}]}))
    found = deps._read_live_macro_observables()
    assert set(found) == {"th", "global"} and found["global"]["gold_cot"]["net_managed_money"] == 1
    assert [record["series_id"] for record in found["th"]["hard_data"]["records"]] == ["x"]

    monkeypatch.setattr(deps, "get_terminal_data_service", _raise)
    monkeypatch.setattr(deps, "get_thai_hard_data_service", _raise)
    assert deps._read_live_macro_observables() is None


def test_what_a_part_asks_for_is_at_the_entrance():
    """A name that is missing there would only show when somebody uses the service."""
    asked = {
        (path.name, node.attr)
        for path in PARTS
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig")))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Call) and ast.unparse(node.value) == "wiring()"
    }
    assert len(asked) > 100
    assert not {(part, name) for part, name in asked if not hasattr(deps, name)}


def test_one_copy_per_process_and_the_same_data_folders():
    screener, yearly = deps.get_equity_screener_service(), deps.get_yearly_report_service()
    assert deps.get_equity_screener_service() is screener and deps.get_yearly_report_service() is yearly
    assert deps.get_company_profile_service() is deps.get_company_profile_service()
    assert deps.get_fund_performance_service() is deps.get_fund_performance_service()
    assert deps.get_fund_look_through_service() is deps.get_fund_look_through_service()
    assert deps.get_portfolio_opportunity_service() is deps.get_portfolio_opportunity_service()
    assert screener._store._latest == ROOT / "data" / "screener" / "latest.json"
    assert deps.get_company_profile_service()._store._folder.parent == ROOT / "data" / "cache"
    assert deps.get_margin_cycle_service() is deps.get_margin_cycle_service()
    assert deps.get_margin_cycle_service()._store._folder == ROOT / "data" / "cache" / "margin_cycles"
    assert deps.get_second_source_service()._days._path == ROOT / "data" / "second_source.json"
    assert yearly._store._directory == ROOT / "data" / "portfolio_yearly"
