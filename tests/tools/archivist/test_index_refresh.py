import json
import os
import shutil
import time

import pytest

from tools.archivist import index_refresh, search
from tools.archivist.catalog_adapter import SqliteNoteCatalogAdapter
from tools.archivist.catalog_runtime import catalog_outbox_path, catalog_runtime_root, resolve_catalog_path
from tools.archivist.index_refresh import IndexRefreshError, refresh_search_index
from tools.archivist.indexing_worker import FakeEmbeddings
from tools.archivist.vector_generation import GENERATION_DATA_DIR, load_active_manifest, vector_runtime_path


class CountingEmbeddings(FakeEmbeddings):
    def __init__(self):
        super().__init__(size=16)
        self.embedded = []

    def embed_documents(self, texts):
        self.embedded.extend(texts)
        return super().embed_documents(texts)


@pytest.fixture
def vault(tmp_path, monkeypatch):
    root = tmp_path / "memories"
    (root / ".system").mkdir(parents=True)
    monkeypatch.setattr(search, "VAULT_PATH", root)
    for name in ("Inflation", "Rates"):
        write_note(root, name)
    return root


def write_note(root, name, text="body"):
    folder = root / "30_Knowledge_Base" / "Concepts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.md").write_text(
        f"---\nschema_version: 2\nnote_id: concept_{name.lower()}\n"
        f'document_key: "v1:concept:{name.lower()}:primary"\nentity_type: concept\ntitle: {name}\n---\n'
        f"# {name}\n{text}\n",
        encoding="utf-8",
    )


def indexed_titles(root):
    import chromadb

    manifest = load_active_manifest(root)
    copy = search.get_query_vector_runtime(root, vector_runtime_path(root), manifest)
    rows = chromadb.PersistentClient(path=str(copy)).get_collection(
        manifest["collection_name"], embedding_function=None
    ).get()
    return {row["title"] for row in rows["metadatas"]}


def test_new_generation_keeps_unchanged_notes_and_embeds_only_new_ones(vault):
    embeddings = CountingEmbeddings()
    refresh_search_index(vault, embeddings=embeddings)
    assert indexed_titles(vault) == {"Inflation", "Rates"}

    embeddings.embedded.clear()
    write_note(vault, "Gold")
    result = refresh_search_index(vault, embeddings=embeddings)

    assert result["vectors"]["added"] == 1
    # The index used to lose every unchanged note at this point.
    assert indexed_titles(vault) == {"Inflation", "Rates", "Gold"}
    assert len(embeddings.embedded) == 1 and "Gold" in embeddings.embedded[0]


def test_nothing_new_publishes_nothing_but_records_the_check(vault):
    refresh_search_index(vault, embeddings=CountingEmbeddings())
    catalog, vectors = resolve_catalog_path(vault), load_active_manifest(vault)

    result = refresh_search_index(vault, embeddings=CountingEmbeddings())

    assert result["changed"] is False
    assert resolve_catalog_path(vault) == catalog
    assert load_active_manifest(vault) == vectors


def test_failed_build_leaves_the_current_index_in_use(vault):
    refresh_search_index(vault, embeddings=CountingEmbeddings())
    catalog, vectors = resolve_catalog_path(vault), load_active_manifest(vault)

    class Broken(CountingEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("model error")

    write_note(vault, "Gold")
    with pytest.raises(IndexRefreshError):
        refresh_search_index(vault, embeddings=Broken())

    assert resolve_catalog_path(vault, require_exists=True) == catalog
    assert load_active_manifest(vault) == vectors
    assert indexed_titles(vault) == {"Inflation", "Rates"}


def test_missing_notes_do_not_empty_the_index(vault):
    refresh_search_index(vault, embeddings=CountingEmbeddings())
    for note in (vault / "30_Knowledge_Base" / "Concepts").glob("*.md"):
        note.unlink()

    with pytest.raises(IndexRefreshError):
        refresh_search_index(vault, embeddings=CountingEmbeddings())

    assert indexed_titles(vault) == {"Inflation", "Rates"}


def test_only_the_active_and_previous_generation_are_kept(vault):
    older_layout = vector_runtime_path(vault) / "older-layout"
    older_layout.mkdir()
    for number in range(3):
        write_note(vault, f"Note{number}")
        refresh_search_index(vault, embeddings=CountingEmbeddings())

    assert len(list((vector_runtime_path(vault) / GENERATION_DATA_DIR).iterdir())) == 2
    assert len(list((catalog_runtime_root(vault) / "catalog").iterdir())) == 2
    assert older_layout.is_dir()


def test_queue_keeps_only_notes_written_after_the_scan_started(vault):
    refresh_search_index(vault, embeddings=CountingEmbeddings())
    outbox = catalog_outbox_path(vault, create=True)
    outbox.write_text(
        "".join(json.dumps({"relative_path": name, "created_at": at}) + "\n"
                for name, at in (("old.md", "2026-01-01T00:00:00+00:00"), ("new.md", "2999-01-01T00:00:00+00:00"))),
        encoding="utf-8",
    )

    assert refresh_search_index(vault, embeddings=CountingEmbeddings())["queue_cleared"] == 1
    assert "new.md" in outbox.read_text(encoding="utf-8")


def test_search_says_when_the_index_is_old(vault):
    refresh_search_index(vault, embeddings=CountingEmbeddings())
    assert search._stale_index_notice() == ""

    status = catalog_runtime_root(vault) / index_refresh.STATUS_FILENAME
    old = time.time() - 4 * 86400
    os.utime(status, (old, old))
    assert "ดัชนีค้นหาอัปเดตล่าสุด" in search._stale_index_notice()


def test_retiring_a_stock_hides_its_old_notes_but_not_later_ones(vault):
    from tools.archivist.hybrid_retriever import HybridRetriever

    folder = vault / "30_Knowledge_Base" / "Stocks" / "NVDA" / "Analysis"
    folder.mkdir(parents=True)
    for day in ("2026-08-08", "2026-11-14"):
        (folder / f"NVDA_{day}.md").write_text(
            f"---\nschema_version: 2\nnote_id: nvda_{day}\ndocument_key: \"v1:equity_analysis:nvda:{day}\"\n"
            f"entity_type: equity_analysis\ntitle: NVDA {day}\nticker: NVDA\ndate: {day}\n---\n# NVDA\nbody\n",
            encoding="utf-8",
        )
    (vault / ".system" / "retired_notes.jsonl").write_text(
        json.dumps({"relative_path": "30_Knowledge_Base/Stocks/NVDA/NVDA.md", "ticker": "NVDA",
                    "retired_at": "2026-09-09T17:07:31+00:00"}) + "\n",
        encoding="utf-8",
    )
    refresh_search_index(vault, embeddings=CountingEmbeddings())

    database = resolve_catalog_path(vault)
    catalog = SqliteNoteCatalogAdapter(db_path=database, vault_root=vault, read_only=True)
    found = {record.title for record in HybridRetriever(vault, catalog, database).records if record.ticker == "NVDA"}
    assert found == {"NVDA 2026-11-14"}


def test_index_is_rebuilt_after_restoring_a_backup_without_it(vault):
    refresh_search_index(vault, embeddings=CountingEmbeddings())
    # The pointers come back with the vault, the index files do not.
    shutil.rmtree(catalog_runtime_root(vault))

    refresh_search_index(vault, embeddings=CountingEmbeddings())

    assert indexed_titles(vault) == {"Inflation", "Rates"}


def test_folder_move_waits_out_a_short_windows_lock(monkeypatch, tmp_path):
    source, target = tmp_path / "staging", tmp_path / "ready"
    source.mkdir()
    real, calls = search.os.replace, []

    def locked_twice(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError(5, "Access is denied")
        real(a, b)

    monkeypatch.setattr(search.os, "replace", locked_twice)
    monkeypatch.setattr(search.time, "sleep", lambda seconds: None)
    search._move_folder(source, target)
    assert target.is_dir() and len(calls) == 3
