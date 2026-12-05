"""Lossless source splitting, including oversized Markdown, JSON, and Thai text."""
import hashlib
from pathlib import Path

import pytest

from application.macro.notebooklm_export_ports import MacroCorpusSnapshot
from application.equity.notebooklm_export_ports import EquityCorpusSnapshot
from tools.content.notebooklm import source_bundle
from tools.macro.notebooklm_bundle_builder import MacroExportBundleBuilder
from tools.market.notebooklm_bundle_builder import EquityExportBundleBuilder


@pytest.mark.parametrize("text", [
    "", "short source", "  first\n\nsecond\n" * 30,
    "ภาษาไทยข้อมูลครบถ้วน" * 60, "x" * 900,
    '"long-json-value": "' + "a b " * 100 + '"',
    "emoji 😀 数値 12.50 -4.00% USD\n" * 50,
])
def test_chunks_preserve_all_characters_and_respect_both_limits(text):
    chunks = source_bundle.split_source_text(text, max_words=15, max_bytes=100)
    assert "".join(chunks) == text
    assert all(len(c.encode("utf-8")) <= 100 and len(c.split()) <= 15 for c in chunks)
    assert text == "" or all(chunks)


@pytest.mark.parametrize("kind", ["macro", "equity"])
def test_both_builders_split_large_families_and_hash_every_part(kind, tmp_path, monkeypatch):
    import tools.macro.notebooklm_bundle_builder as macro
    import tools.market.notebooklm_bundle_builder as equity
    original_split = source_bundle.split_source_text
    monkeypatch.setattr(source_bundle, "split_source_text", lambda text: original_split(text, max_words=100, max_bytes=1000))
    content = "# Large Report\n" + "Complete evidence -12.50 USD ภาษาไทย\n" * 200
    if kind == "macro":
        module, formatter, family = macro, "format_structured_appendix", "structured-appendix-001"
        snapshot = MacroCorpusSnapshot(snapshot_at="2026-11-16")
        builder = MacroExportBundleBuilder(tmp_path)
    else:
        module, formatter, family = equity, "format_structured_appendix", "09-structured-appendix"
        snapshot = EquityCorpusSnapshot(ticker="GOOGL", snapshot_at="2026-11-16")
        builder = EquityExportBundleBuilder(tmp_path)
    monkeypatch.setattr(module, formatter, lambda snapshot: content)
    directory, first_hash, inventory = builder.build_bundle("first", snapshot)
    parts = [s for s in inventory["sources"] if s["file_name"].startswith(family)]
    assert len(parts) > 1
    assert "".join((directory / s["relative_path"]).read_text(encoding="utf-8") for s in parts) == content
    for source in inventory["sources"]:
        raw = (directory / source["relative_path"]).read_bytes()
        assert len(raw) <= 1000
        assert hashlib.sha256(raw).hexdigest() == source["sha256"]
    snapshot.snapshot_at = "2026-11-17"
    assert builder.build_bundle("second", snapshot)[1] == first_hash
    monkeypatch.setattr(module, "EXPORT_FORMAT_VERSION", "next-export-contract")
    assert builder.build_bundle("third", snapshot)[1] != first_hash
