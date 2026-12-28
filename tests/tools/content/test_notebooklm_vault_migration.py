import json
from pathlib import Path
import pytest

from tools.content.notebooklm.adapters.filesystem import (
    FilesystemSourceCatalogAdapter,
    FilesystemManifestAdapter,
)
from tools.content.notebooklm import manifest


def test_filesystem_source_catalog_discovers_nested_and_flat(tmp_path):
    sources_dir = tmp_path / "NotebookLM_Sources"
    sources_dir.mkdir()

    # Legacy flat file
    flat_file = sources_dir / "2026-08-01_Old Briefing_pitch-1_rev1_abcd1234_verified.md"
    flat_file.write_text("# Old Briefing", encoding="utf-8")

    # V2 nested file
    nested_dir = sources_dir / "2026" / "09"
    nested_dir.mkdir(parents=True)
    nested_file = nested_dir / "2026-09-06_New Briefing_pitch-2_rev1_efgh5678_verified.md"
    nested_file.write_text("# New Briefing", encoding="utf-8")

    # Ignored outbox / quarantine / hidden file
    outbox_dir = sources_dir / "outbox"
    outbox_dir.mkdir()
    (outbox_dir / "parking.md").write_text("Ignored", encoding="utf-8")

    catalog = FilesystemSourceCatalogAdapter(sources_dir)
    items = catalog.list_sources()

    assert len(items) == 2
    paths = [Path(item["file_path"]).resolve() for item in items]
    assert flat_file.resolve() in paths
    assert nested_file.resolve() in paths

    # Test resolve_source
    resolved_flat = catalog.resolve_source(str(flat_file))
    assert resolved_flat["file_path"] == str(flat_file.resolve())

    resolved_nested = catalog.resolve_source(str(nested_file))
    assert resolved_nested["file_path"] == str(nested_file.resolve())

    # Rejection outside sources_dir
    outside_file = tmp_path / "outside.md"
    outside_file.write_text("outside", encoding="utf-8")
    with pytest.raises(ValueError):
        catalog.resolve_source(str(outside_file))


def test_manifest_continuity_across_relocation(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "MANIFEST_DIR", tmp_path / "manifests")

    # Original file in flat directory
    flat_dir = tmp_path / "sources"
    flat_dir.mkdir()
    source_file = flat_dir / "briefing.md"
    content = "# Important Briefing Content"
    source_file.write_text(content, encoding="utf-8")

    # Compute hash and save initial manifest
    c_hash = manifest.compute_content_hash(source_file)
    mf = manifest.new_manifest(content_hash=c_hash, briefing_path=source_file)
    mf.notebook_id = "nb-12345"
    mf.status = "notebook_created"
    manifest.save_manifest(mf, base_dir=tmp_path / "manifests")

    # Verify adapter loads manifest
    adapter = FilesystemManifestAdapter()
    loaded_mf = adapter.get_for_source(str(source_file))
    assert loaded_mf is not None
    assert loaded_mf.notebook_id == "nb-12345"

    # Now simulate file moved to YYYY/MM nested location
    nested_dir = flat_dir / "2026" / "09"
    nested_dir.mkdir(parents=True)
    moved_file = nested_dir / "briefing.md"
    moved_file.write_text(content, encoding="utf-8")

    # Manifest lookup on moved file should STILL find the exact same manifest!
    loaded_moved_mf = adapter.get_for_source(str(moved_file))
    assert loaded_moved_mf is not None
    assert loaded_moved_mf.notebook_id == "nb-12345"
    assert loaded_moved_mf.content_hash == c_hash
