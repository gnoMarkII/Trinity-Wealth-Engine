"""Regression: PVD AI sidecar cache must live in the runtime root, never inside the Vault (§5.4)."""
from __future__ import annotations

from api.dependencies import _build_pvd_sidecar_cache_adapter
from schemas.pvd_allocation_schemas import PvdAiSidecarRecord
from tools.portfolio.adapters.pvd_sidecar_cache_adapter import PvdSidecarRuntimeCacheAdapter


def _record(pid: str) -> PvdAiSidecarRecord:
    return PvdAiSidecarRecord(
        portfolio_id=pid,
        state_hash="abc",
        generated_at="2026-12-16T00:00:00Z",
        ai_summary="สรุป",
    )


def test_composition_root_places_sidecar_outside_vault(tmp_path, monkeypatch):
    monkeypatch.delenv("INVEST_VAULT_RUNTIME_BASE", raising=False)
    monkeypatch.delenv("OBSIDIAN_CATALOG_RUNTIME_PATH", raising=False)
    vault = tmp_path / "vault"
    vault.mkdir()

    adapter = _build_pvd_sidecar_cache_adapter(vault)
    adapter.save_ai_cache(_record("port_x"), portfolio_id="port_x")

    assert not adapter.cache_dir.resolve().is_relative_to(vault.resolve())
    assert list(vault.rglob("*")) == []
    loaded = adapter.load_latest_ai_cache(portfolio_id="port_x")
    assert loaded is not None and loaded.ai_summary == "สรุป"


def test_runtime_cache_roundtrip_and_corrupt_file_is_cache_miss(tmp_path):
    adapter = PvdSidecarRuntimeCacheAdapter(cache_dir=tmp_path / "cache")
    assert adapter.load_latest_ai_cache() is None

    adapter.save_ai_cache(_record("default"))
    assert (tmp_path / "cache" / "PVD_Allocation_latest.json").exists()
    assert adapter.load_latest_ai_cache().portfolio_id == "default"

    (tmp_path / "cache" / "PVD_Allocation_latest.json").write_text("{broken", encoding="utf-8")
    assert adapter.load_latest_ai_cache() is None
