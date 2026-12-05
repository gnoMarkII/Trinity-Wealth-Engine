"""All retained catalyst revisions must survive the real export composition."""
from contextlib import closing
import json
from unittest.mock import patch

import pytest

from api.db.connection import get_connection, init_schema
from api.db.repositories.institutional_ledger_repository import (
    append_catalyst_revision, insert_catalyst_assessment,
    list_catalyst_revisions, list_latest_catalysts,
)
from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from tools.market.notebooklm_bundle_builder import EquityExportBundleBuilder


def test_catalyst_revisions_and_assessments_survive_export_with_unrelated_entities_excluded(tmp_path, monkeypatch):
    import api.dependencies as dependencies
    database = str(tmp_path / "state.sqlite")
    monkeypatch.setenv("WEBUI_STATE_DB_PATH", database)
    with closing(get_connection(database)) as conn:
        init_schema(conn)
        for cid, symbol, names in [("CAT-NVDA", "NVDA", ["Original plan", "Revised plan"]), ("CAT-ORCL", "ORCL", ["Unrelated event"])]:
            for name in names:
                append_catalyst_revision(conn, {"catalyst_id": cid, "entity_id": symbol,
                                              "event_name": name, "source_id": "official-ir"})
            insert_catalyst_assessment(conn, {
                "assessment_id": f"ASSESS-{symbol}", "idempotency_key": symbol, "catalyst_id": cid,
                "exception_fingerprint": symbol, "reviewer_subject_id": "hermes",
                "assessment_text": f"Review for {symbol}",
            })
        conn.commit()
        all_versions = list_catalyst_revisions(conn)
        assert [(r["catalyst_id"], r["revision"]) for r in all_versions] == [("CAT-NVDA", 1), ("CAT-NVDA", 2), ("CAT-ORCL", 1)]
        assert len(list_latest_catalysts(conn)) == 2
    reader = dependencies.build_equity_notebooklm_export_service()._corpus_reader
    payload = reader._catalyst_ledger_provider("NVDA")
    assert [r["revision"] for r in payload["catalysts"]] == [1, 2]
    assert all(r["payload"] for r in payload["catalysts"])
    assert [a["assessment_id"] for a in payload["assessments"]] == ["ASSESS-NVDA"]
    assert reader._catalyst_ledger_provider("UNKNOWN") is None
    snapshot = EquityCorpusSnapshot(ticker="NVDA", snapshot_at="today", catalyst_ledger=payload)
    builder = EquityExportBundleBuilder(tmp_path / "exports")
    directory, first_hash, inventory = builder.build_bundle("all-versions", snapshot)
    appendix = (directory / "sources/09-structured-appendix.md").read_text(encoding="utf-8")
    assert "Original plan" in appendix and "Revised plan" in appendix
    assert "Unrelated event" not in appendix
    snapshot.catalyst_ledger = {**payload, "catalysts": payload["catalysts"][1:]}
    assert builder.build_bundle("latest-only", snapshot)[1] != first_hash


def test_catalyst_read_failure_reaches_export_warnings_instead_of_silent_empty_history():
    import api.dependencies as dependencies
    reader = dependencies.build_equity_notebooklm_export_service()._corpus_reader
    warnings = []
    with patch("api.db.connection.get_connection", side_effect=RuntimeError("storage unavailable")):
        result = reader._call_provider(reader._catalyst_ledger_provider, "NVDA", warnings, "catalyst history")
    assert result is None
    assert warnings and "storage unavailable" in warnings[0]
