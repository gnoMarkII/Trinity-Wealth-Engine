"""An explicit export request revalidates ready notebooks without stale status rollback."""
from dataclasses import replace
import json
from unittest.mock import MagicMock

import pytest

from application.equity.notebooklm_export_ports import EquityCorpusSnapshot, EquityExportRecord
from application.equity.notebooklm_export_service import EquityNotebookLMExportService
from application.macro.notebooklm_export_ports import MacroCorpusSnapshot, MacroExportRecord
from application.macro.notebooklm_export_service import MacroNotebookLMExportService
from tools._atomic_io import _atomic_write_to


@pytest.mark.parametrize("kind", ["macro", "equity"])
def test_requesting_ready_export_queues_readback_and_keeps_queued_status(kind, tmp_path):
    record_type = MacroExportRecord if kind == "macro" else EquityExportRecord
    extra = {} if kind == "macro" else {"ticker": "GOOGL", "market": "US"}
    old = record_type(export_id="old-export", request_key="key", content_hash="hash",
                      state="ready", stage="completed", job_id="old-job",
                      manifest_path=str(tmp_path / "old/manifest.json"), **extra)
    _atomic_write_to(tmp_path / "old/manifest.json", json.dumps({"status": "ready"}))
    queued = replace(old, state="queued", stage="revalidating", job_id="new-job")
    reader, builder, repo, dispatcher = [MagicMock() for _ in range(4)]
    reader.capture_snapshot.return_value = (MacroCorpusSnapshot(snapshot_at="today") if kind == "macro"
        else EquityCorpusSnapshot(ticker="GOOGL", snapshot_at="today", latest_analysis={"ticker": "GOOGL"}))
    builder.build_bundle.return_value = (tmp_path / "provisional", "hash", {})
    repo.get_by_content_hash.return_value = old
    repo.update_state.return_value = queued
    repo.get_by_id.return_value = queued
    dispatcher.dispatch.return_value = "new-job"
    service_type = MacroNotebookLMExportService if kind == "macro" else EquityNotebookLMExportService
    service = service_type(reader, builder, repo, dispatcher)
    result = service.request_export() if kind == "macro" else service.request_export("GOOGL")
    assert result.state == "queued"
    assert service.get_export(old.export_id).state == "queued"
    dispatcher.dispatch.assert_called_once_with(instruction="old-export", card_id=None,
                                               flow=f"{kind}_notebooklm", scope="both")
    repo.create.assert_not_called()
