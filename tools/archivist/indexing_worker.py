"""Incremental, manifest-backed vector indexing for the Vault V2 read model.

Indexing is deliberately a worker concern. Search only opens the active
validated generation and performs a query embedding; it never calls this
module's catalog sync, outbox, mutation, or state persistence paths.
"""
from __future__ import annotations

import json
import os
import hashlib
from pathlib import Path
from typing import Any, Callable, Optional, Union

from core.logger import get_logger
from tools.archivist.catalog_adapter import SqliteNoteCatalogAdapter
from tools.archivist.maintenance_guard import assert_write_allowed
from tools.archivist.parser import _strip_frontmatter
from tools.archivist.schema_registry import SchemaRegistry, load_default_registry
from tools.archivist.vault_paths import VaultPaths
from tools.archivist.vector_generation import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_CHUNKER_CONFIG,
    DEFAULT_CHUNKER_VERSION,
    GENERATION_DATA_DIR,
    VectorGenerationError,
    activate_manifest,
    build_manifest,
    generation_id_for,
    load_active_manifest,
    save_manifest,
    describe_chunker,
    describe_embeddings,
    vector_runtime_path,
)

logger = get_logger(__name__)


class FakeEmbeddings:
    """Deterministic fast embedding provider for tests and benchmarks only."""

    def __init__(self, size: int = 384) -> None:
        self.size = size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        import hashlib

        h = hashlib.sha256(text.encode("utf-8")).digest()
        vec = [((h[i % len(h)] + i) % 100) / 100.0 for i in range(self.size)]
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]


class IndexingWorker:
    """Synchronize the catalog into a bounded, recoverable Chroma generation."""

    READ_PAGE = 2000

    def __init__(
        self,
        catalog: SqliteNoteCatalogAdapter,
        vault_root: Optional[Union[str, Path]] = None,
        chroma_dir: Optional[Union[str, Path]] = None,
        embeddings: Optional[Any] = None,
        sync_catalog: bool = True,
    ) -> None:
        self._catalog = catalog
        vp = VaultPaths(vault_root)
        self._vault_root = vp.root
        assert_write_allowed(self._vault_root)
        self._runtime_root = (
            Path(chroma_dir).resolve()
            if chroma_dir
            else vector_runtime_path(self._vault_root)
        )
        self._runtime_root.mkdir(parents=True, exist_ok=True)
        self._state_file = self._runtime_root / "vector_index_state.json"
        self._embeddings = embeddings
        self._sync_catalog = bool(sync_catalog)
        self._schema_registry: SchemaRegistry = load_default_registry()
        # Imported on use: this package pulls in torch and takes seconds to load.
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(DEFAULT_CHUNKER_CONFIG["chunk_size"]),
            chunk_overlap=int(DEFAULT_CHUNKER_CONFIG["chunk_overlap"]),
            separators=list(DEFAULT_CHUNKER_CONFIG["separators"]),
        )

    def _load_state(self) -> dict[str, Any]:
        if not self._state_file.exists():
            return {"version": 2, "indexed_files": {}}
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("vector index state must be an object")
            indexed = data.get("indexed_files", {})
            if not isinstance(indexed, dict):
                raise ValueError("vector index indexed_files must be an object")
            data["indexed_files"] = {str(k): str(v) for k, v in indexed.items()}
            return data
        except Exception as exc:
            logger.warning("Vector index state is unreadable; rebuilding deltas: %s", exc)
            return {"version": 2, "indexed_files": {}, "state_error": str(exc)}

    def _load_indexed_hashes(self) -> dict[str, str]:
        return dict(self._load_state().get("indexed_files", {}))

    def _save_index_state(
        self,
        indexed_files: dict[str, str],
        *,
        indexed_chunks: Optional[dict[str, dict[str, Any]]] = None,
        generation: Optional[dict[str, Any]] = None,
    ) -> None:
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        state: dict[str, Any] = {
            "version": 2,
            "indexed_files": dict(indexed_files),
            "indexed_chunks": dict(indexed_chunks or {}),
        }
        if generation:
            state.update(
                {
                    "generation_id": generation.get("generation_id"),
                    "collection_name": generation.get("collection_name"),
                    "model_fingerprint": generation.get("model_fingerprint"),
                    "chunker_fingerprint": generation.get("chunker_fingerprint"),
                    "registry_digest": generation.get("registry_digest"),
                    "policy_digest": generation.get("policy_digest"),
                    "corpus_fingerprint": generation.get("corpus_fingerprint"),
                    "eligible_note_count": generation.get("eligible_note_count", 0),
                    "eligible_chunk_count": generation.get("eligible_chunk_count", 0),
                }
            )
        from tools._atomic_io import _atomic_write_to

        _atomic_write_to(
            self._state_file,
            json.dumps(state, indent=2, ensure_ascii=False),
        )

    def _iter_catalog_entries(self):
        def eligible(entry):
            try:
                metadata = json.loads(str(getattr(entry, "metadata_json", "{}") or "{}"))
            except (TypeError, ValueError, json.JSONDecodeError):
                return False
            return self._schema_registry.is_index_eligible(metadata, vector=True)

        iterator = getattr(self._catalog, "iter_notes", None)
        if iterator is not None:
            for entry in iterator(page_size=500):
                if eligible(entry):
                    yield entry
            return
        # Compatibility with a small test double or an older adapter. Keep the
        # fallback bounded and avoid the former 1,000,000-row materialization.
        offset = 0
        while True:
            page = self._catalog.find_notes(limit=500, offset=offset)
            if not page:
                return
            for entry in page:
                if eligible(entry):
                    yield entry
            if len(page) < 500:
                return
            offset += len(page)

    def _resolve_embeddings(self) -> Any:
        embeddings = self._embeddings
        if embeddings is None:
            from tools.archivist.search import get_embeddings

            embeddings = get_embeddings()
        is_test_env = os.getenv("VAULT_ALLOW_TEST_EMBEDDINGS") == "1" or "PYTEST_CURRENT_TEST" in os.environ
        if isinstance(embeddings, FakeEmbeddings) and not is_test_env:
            raise RuntimeError(
                "FakeEmbeddings is prohibited in production vector indexing. "
                "Use production embeddings or export VAULT_ALLOW_TEST_EMBEDDINGS=1 for unit benchmarks."
            )
        return embeddings

    def _generation_for(self, embeddings: Any, entries, active: Optional[dict[str, Any]]) -> dict[str, Any]:
        model = describe_embeddings(embeddings)
        chunker = describe_chunker(version=DEFAULT_CHUNKER_VERSION, config=DEFAULT_CHUNKER_CONFIG)
        # Any non-no-op build is a new immutable generation, even when the
        # model/chunker are compatible with the active one.  Reusing the active
        # manifest path would turn a failed build into a failed active pointer.
        nonce = hashlib.sha256(os.urandom(16)).hexdigest()[:8]
        generation_id = f"{generation_id_for(model, chunker, DEFAULT_COLLECTION_NAME)}_{nonce}"

        manifest = build_manifest(
            vault_root=self._vault_root,
            embeddings=embeddings,
            collection_name=f"{DEFAULT_COLLECTION_NAME}_{nonce}",
            chunker_version=DEFAULT_CHUNKER_VERSION,
            chunker_config=DEFAULT_CHUNKER_CONFIG,
            corpus_scope="active_searchable_notes",
            corpus_entries=entries,
            eligible_chunk_count=0,
            status="building",
            generation_id=generation_id,
            dimension=getattr(embeddings, "size", None),
        )
        manifest["runtime_relative_path"] = f"{GENERATION_DATA_DIR}/{generation_id}"
        return manifest

    def _stored_chunks(self, active: Optional[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, tuple[str, Any]]:
        """Return the active generation's chunks as id -> (text, vector), if this build can reuse them."""
        if active is None or any(
            active.get(field) != manifest.get(field)
            for field in ("model_identifier", "chunker_fingerprint")
        ):
            return {}
        from tools.archivist.search import get_query_vector_runtime

        import chromadb

        # Chroma writes to its database even when reading, so read the query copy.
        source = get_query_vector_runtime(self._vault_root, self._runtime_root, active)
        stored: dict[str, tuple[str, Any]] = {}
        try:
            with chromadb.PersistentClient(path=str(source)) as client:
                collection = client.get_collection(str(active["collection_name"]), embedding_function=None)
                for offset in range(0, collection.count(), self.READ_PAGE):
                    page = collection.get(
                        limit=self.READ_PAGE, offset=offset, include=["documents", "embeddings"]
                    )
                    stored.update(zip(page["ids"], zip(page["documents"], page["embeddings"])))
        except Exception as exc:
            logger.warning("Active vectors cannot be reused; every note will be embedded: %s", exc)
            return {}
        return stored

    def _add_chunks(
        self, collection: Any, embeddings: Any, chunks: list[tuple[str, str, dict[str, Any]]], stored: dict[str, tuple[str, Any]]
    ) -> None:
        """Add (id, text, metadata) chunks, embedding only text the active generation does not have."""
        vectors: dict[str, Any] = {}
        missing: list[tuple[str, str]] = []
        for chunk_id, text, _ in chunks:
            known = stored.get(chunk_id)
            if known is not None and known[0] == text:
                vectors[chunk_id] = known[1]
            else:
                missing.append((chunk_id, text))
        if missing:
            computed = embeddings.embed_documents([text for _, text in missing])
            vectors.update((chunk_id, vector) for (chunk_id, _), vector in zip(missing, computed))
        import numpy as np

        collection.add(
            ids=[chunk_id for chunk_id, _, _ in chunks],
            documents=[text for _, text, _ in chunks],
            metadatas=[metadata for _, _, metadata in chunks],
            embeddings=np.asarray([vectors[chunk_id] for chunk_id, _, _ in chunks], dtype=np.float32),
        )

    def _note_chunks(self, entry: Any) -> list[tuple[str, str, dict[str, Any]]]:
        rel = str(entry.relative_path).replace("\\", "/")
        body = _strip_frontmatter((self._vault_root / rel).read_text(encoding="utf-8"))
        try:
            entry_metadata = json.loads(str(getattr(entry, "metadata_json", "{}") or "{}"))
        except (TypeError, ValueError, json.JSONDecodeError):
            entry_metadata = {}
        metadata = {
            "note_id": entry.note_id,
            "document_key": entry.document_key,
            "relative_path": rel,
            "content_sha256": entry.content_sha256,
            "current_revision_id": getattr(entry, "current_revision_id", None),
            "current_revision": getattr(entry, "current_revision", None),
            "entity_type": entry.entity_type,
            "title": entry.title,
            "ticker": entry.ticker or "",
            "search_scope": str(entry_metadata.get("search_scope") or "included"),
            "content_status": str(entry_metadata.get("content_status") or "published"),
            "sensitivity": str(entry_metadata.get("sensitivity") or "internal"),
            "verification_status": entry_metadata.get("verification_status")
            or entry_metadata.get("content_verification_status"),
            "registry_digest": self._schema_registry.digest(),
            "policy_digest": self._schema_registry.policy_digest(),
        }
        metadata = {key: value for key, value in metadata.items() if value is not None}
        texts = self._text_splitter.split_text(body) or [entry.title]
        return [
            (f"{entry.note_id}:{entry.content_sha256}:{index}", text, {**metadata, "chunk_index": index})
            for index, text in enumerate(texts)
        ]

    def sync_index(
        self,
        batch_size: int = 128,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        limit: Optional[int] = None,
    ) -> dict[str, int]:
        """Build a complete new generation from the catalog and activate it.

        Each generation has its own folder and holds every eligible note, so it can be deleted
        or rolled back to on its own. Unchanged notes reuse the active generation's vectors.
        ``limit`` indexes only the first notes and is for benchmarks.
        """
        assert_write_allowed(self._vault_root)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        # Published R5 catalog generations are immutable; callers that already built one pass
        # a read-only catalog with sync_catalog=False.
        if self._sync_catalog:
            self._catalog.sync_from_vault(self._vault_root)

        previous = self._load_indexed_hashes()
        entries = list(self._iter_catalog_entries())
        if limit is not None:
            entries = entries[: max(0, limit)]
        current = {str(entry.relative_path).replace("\\", "/"): str(entry.content_sha256) for entry in entries}
        added = sum(rel not in previous for rel in current)
        updated = sum(rel in previous and previous[rel] != digest for rel, digest in current.items())
        deleted = sum(rel not in current for rel in previous)

        try:
            active = load_active_manifest(self._vault_root)
        except VectorGenerationError as exc:
            logger.warning("Active vector generation is unavailable; preparing a replacement: %s", exc)
            active = None
        if not (added or updated or deleted) and (active is not None or not entries):
            return {"added": 0, "updated": 0, "deleted": 0, "total_indexed": len(previous)}

        embeddings = self._resolve_embeddings()
        manifest = self._generation_for(embeddings, entries, active)
        generation_dir = self._runtime_root / str(manifest["runtime_relative_path"])
        save_manifest(self._vault_root, manifest)
        indexed_chunks: dict[str, dict[str, Any]] = {}
        try:
            import chromadb

            stored = self._stored_chunks(active, manifest)
            generation_dir.mkdir(parents=True)
            with chromadb.PersistentClient(path=str(generation_dir)) as client:
                collection = client.create_collection(str(manifest["collection_name"]), embedding_function=None)
                batch: list[tuple[str, str, dict[str, Any]]] = []
                for done, entry in enumerate(entries, 1):
                    chunks = self._note_chunks(entry)
                    indexed_chunks[str(entry.relative_path).replace("\\", "/")] = {
                        "note_id": entry.note_id,
                        "content_sha256": entry.content_sha256,
                        "chunk_count": len(chunks),
                    }
                    batch.extend(chunks)
                    while len(batch) >= batch_size:
                        self._add_chunks(collection, embeddings, batch[:batch_size], stored)
                        batch = batch[batch_size:]
                    if progress_callback:
                        progress_callback(done, len(entries))
                if batch:
                    self._add_chunks(collection, embeddings, batch, stored)
                chunk_count = sum(item["chunk_count"] for item in indexed_chunks.values())
                if collection.count() != chunk_count:
                    raise VectorGenerationError(f"stored {collection.count()} of {chunk_count} chunks")
        except Exception as exc:
            # Nothing was published: the active generation keeps serving searches.
            logger.exception("Vector generation %s failed", manifest["generation_id"])
            manifest.update(build_status="failed", validated_at=None, error=str(exc))
            save_manifest(self._vault_root, manifest)
            return {"added": 0, "updated": 0, "deleted": 0, "failed": 1, "total_indexed": len(previous)}

        manifest.update(
            eligible_chunk_count=chunk_count,
            build_status="validated",
            validated_at=manifest.get("built_at"),
            error=None,
        )
        activate_manifest(self._vault_root, manifest)
        self._save_index_state(current, indexed_chunks=indexed_chunks, generation=manifest)
        return {"added": added, "updated": updated, "deleted": deleted, "total_indexed": len(current)}
