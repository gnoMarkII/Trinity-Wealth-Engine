"""A persisted certificate may skip the rebuild only while nothing it covers has changed."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pytest

import tools.macro.adapters.sector_evidence_adapter as evidence_module
from application.macro.sector_rotation_ports import SectorHistoryBatch
from application.macro.sector_rotation_service import SectorRotationApplicationService
from tools.archivist.composition import build_knowledge_write_port
from tools.archivist.vault_paths import VaultPaths
from tools.macro.adapters.sector_evidence_adapter import SectorEvidenceAdapter, SectorEvidenceError
from tools.macro.adapters.sector_snapshot_adapter import SectorSnapshotStore
from tools.macro.sector_rotation.domain.calculations import normalize_price_inputs
from tools.macro.sector_rotation.domain.universe import BENCHMARK, SECTOR_TICKERS

AS_OF = date(2026, 10, 2)


class _History:
    def fetch(self):
        days = [(AS_OF - timedelta(days=20 - i)).isoformat() for i in range(21)]
        prices = {t: {d: 100.0 + i for i, d in enumerate(days)} for t in SECTOR_TICKERS}
        prices[BENCHMARK] = {d: 100.0 + i * 0.5 for i, d in enumerate(days)}
        return SectorHistoryBatch(normalize_price_inputs(prices), {}, AS_OF, tuple(days))


@pytest.fixture
def env(tmp_path, monkeypatch):
    paths = VaultPaths(tmp_path / "vault")
    runtime = tmp_path / "runtime"
    port = build_knowledge_write_port(vault_paths=paths, runtime_base=runtime)

    class Env:
        root = tmp_path
        certificates = runtime / "sector" / "certificates"
        rebuilds = 0

        def service(self):
            """A new instance has empty memory, like a restarted backend."""
            return SectorRotationApplicationService(
                history=_History(), store=SectorSnapshotStore(runtime / "sector"),
                evidence=SectorEvidenceAdapter(write_port=port, vault_paths=paths),
                calendar=lambda: AS_OF, data_enabled=True,
            )

    current = Env()
    current.snapshot = current.service().refresh_now()
    original = evidence_module.build_snapshot

    def counted(*args, **kwargs):
        current.rebuilds += 1
        time.sleep(0.05)
        return original(*args, **kwargs)

    monkeypatch.setattr(evidence_module, "build_snapshot", counted)
    current.certificate = current.certificates / f"{current.snapshot.snapshot_id}.json"
    current.runtime_file = runtime / "sector" / "snapshots" / f"{current.snapshot.snapshot_id}.json"
    return current


def test_restart_after_publish_skips_rebuild_with_identical_output(env):
    certified = env.service().latest()["snapshot"]
    assert env.rebuilds == 0
    env.certificate.unlink()
    rebuilt = env.service().latest()["snapshot"]
    assert env.rebuilds == 1
    assert certified == rebuilt
    # The full check restores the certificate for the next restart.
    env.service().latest()
    assert env.rebuilds == 1


@pytest.mark.parametrize("content", ["", "{broken", "[]", "{}"])
def test_unusable_certificate_falls_back_to_full_check(env, content):
    env.certificate.write_text(content, encoding="utf-8")
    assert env.service().latest()["snapshot"] is not None
    assert env.rebuilds == 1


def test_formula_code_change_forces_full_check(env, monkeypatch):
    monkeypatch.setattr(evidence_module, "_FORMULA_CODE_DIGEST", "new-code")
    env.service().latest()
    assert env.rebuilds == 1


def test_edited_runtime_snapshot_is_replaced_by_archived_values(env):
    stored = json.loads(env.runtime_file.read_text(encoding="utf-8"))
    name = stored["snapshot"]["rows"][0]["name"]
    stored["snapshot"]["rows"][0]["name"] = "Tampered"
    env.runtime_file.write_text(json.dumps(stored), encoding="utf-8")
    assert env.service().latest()["snapshot"]["rows"][0]["name"] == name
    assert env.rebuilds == 1


def test_corrupted_archive_is_rejected_despite_certificate(env):
    archives = [p for p in env.root.rglob("*.md") if "normalized_prices" in p.read_text(encoding="utf-8")]
    assert archives
    for path in archives:
        path.write_text(path.read_text(encoding="utf-8").replace("100.0", "999.0", 1), encoding="utf-8")
    with pytest.raises(SectorEvidenceError):
        env.service().get_snapshot(env.snapshot.snapshot_id)


def test_certificate_write_failure_does_not_fail_refresh(env, monkeypatch):
    def fail(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(SectorSnapshotStore, "save_certificate", fail)
    service = env.service()
    assert service._refresh_once(force=True).snapshot_id == env.snapshot.snapshot_id
    assert service._store.read_state()["refresh_state"] == "idle"


def test_concurrent_cold_reads_rebuild_once(env):
    env.certificate.unlink()
    service = env.service()
    barrier = threading.Barrier(4)

    def read(_):
        barrier.wait()
        return service.get_snapshot(env.snapshot.snapshot_id)

    with ThreadPoolExecutor(4) as pool:
        assert all(result == env.snapshot for result in pool.map(read, range(4)))
    assert env.rebuilds == 1
