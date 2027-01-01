"""The institutional ledger and its source documents."""
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Optional

from api.config import get_state_db_path
from api.db.adapters.base import _SqliteAdapterBase
import api.db.repositories.institutional_ledger_repository as institutional_ledger_dao
from tools._atomic_io import _atomic_write_to


class SqliteInstitutionalLedgerRepositoryAdapter(_SqliteAdapterBase):
    """Production SQLite adapter for durable routine, catalyst, source and estimate state."""

    def __init__(self, db_path: Optional[str] = None, *, conn: Optional[sqlite3.Connection] = None, artifact_root: Optional[str | Path] = None) -> None:
        super().__init__(db_path, conn=conn)
        resolved_db = Path(db_path or get_state_db_path()).resolve()
        self.artifact_root = Path(artifact_root).resolve() if artifact_root else resolved_db.parent / "source-artifacts"

    def append_routine_event(self, execution_id: str, event_type: str, payload: Dict[str, Any], portfolio_id: Optional[str] = None) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return institutional_ledger_dao.append_routine_event(
                conn, execution_id=execution_id, event_type=event_type, payload=payload, portfolio_id=portfolio_id
            )

    def list_routine_events(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return institutional_ledger_dao.list_routine_events(conn)

    def save_catalyst_revision(self, catalyst: Dict[str, Any], portfolio_id: Optional[str] = None) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return institutional_ledger_dao.append_catalyst_revision(
                conn, catalyst, portfolio_id=portfolio_id
            )

    def list_latest_catalysts(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return institutional_ledger_dao.list_latest_catalysts(conn)

    def _materialize_source(self, source: Dict[str, Any]) -> dict[str, Any]:
        content = str(source.get("content") or source.get("content_snippet") or "")
        if not content.strip():
            raise ValueError("source capture body is required; a locator alone is not evidence")
        content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        supplied_sha = str(source.get("content_sha256") or source.get("content_hash") or "").strip()
        if supplied_sha and supplied_sha != content_sha:
            raise ValueError("source capture content hash does not match the supplied body")
        relative_ref = Path("sha256") / content_sha[:2] / f"{content_sha}.txt"
        target = (self.artifact_root / relative_ref).resolve()
        if not target.is_relative_to(self.artifact_root):
            raise ValueError("source artifact path escaped the configured artifact root")
        if target.exists():
            existing = target.read_bytes()
            if hashlib.sha256(existing).hexdigest() != content_sha:
                raise ValueError("content-addressed source artifact is corrupt")
        else:
            _atomic_write_to(target, content)
            if hashlib.sha256(target.read_bytes()).hexdigest() != content_sha:
                raise IOError("source artifact failed post-write hash verification")
        captured_at = str(source.get("captured_at_utc") or "")
        source_id = str(source.get("source_id") or "").strip()
        if not source_id or not captured_at:
            raise ValueError("source_id and captured_at_utc are required")
        revision = str(source.get("revision") or source.get("source_revision") or content_sha)
        locator = str(source.get("source_locator") or source.get("source_url") or "").strip()
        if not locator:
            raise ValueError("source_locator is required")
        metadata = {
            "entity_id": source.get("entity_id"),
            "source_type": source.get("source_type"),
            "effective_period": source.get("effective_period"),
            "is_untrusted_instruction": bool(source.get("is_untrusted_instruction", False)),
        }
        return {
            "source_id": source_id,
            "revision": revision,
            "issuer_id": source.get("issuer_id") or source.get("entity_id"),
            "ticker": source.get("ticker") or source.get("entity_id"),
            "document_type": str(source.get("document_type") or source.get("source_type") or "UNKNOWN"),
            "fiscal_period": source.get("fiscal_period") or source.get("effective_period"),
            "source_locator": locator,
            "artifact_ref": relative_ref.as_posix(),
            "content_sha256": content_sha,
            "captured_at_utc": captured_at,
            "available_at_utc": source.get("available_at_utc") or captured_at,
            "metadata": metadata,
            "content_snippet": content,
        }

    def capture_source(self, source: Dict[str, Any]) -> dict[str, Any]:
        materialized = self._materialize_source(dict(source))
        stored_fields = {k: v for k, v in materialized.items() if k != "content_snippet"}
        with self._connection(write=True) as conn:
            stored = institutional_ledger_dao.insert_source_capture(conn, stored_fields)
        return {**stored, **materialized}

    def list_source_captures(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = institutional_ledger_dao.list_source_captures(conn)
        result = []
        for row in rows:
            target = (self.artifact_root / Path(row["artifact_ref"])).resolve()
            if not target.is_relative_to(self.artifact_root) or not target.is_file():
                raise FileNotFoundError(f"source artifact unavailable: {row['artifact_ref']}")
            content = target.read_bytes()
            if hashlib.sha256(content).hexdigest() != row["content_sha256"]:
                raise ValueError(f"source artifact hash mismatch: {row['artifact_ref']}")
            metadata = row.get("metadata") or {}
            result.append({
                **row,
                "entity_id": metadata.get("entity_id") or row.get("ticker") or row.get("issuer_id") or "",
                "source_type": metadata.get("source_type") or row["document_type"],
                "effective_period": metadata.get("effective_period") or row.get("fiscal_period") or "",
                "is_untrusted_instruction": bool(metadata.get("is_untrusted_instruction", False)),
                "content_snippet": content.decode("utf-8"),
                "content_hash": row["content_sha256"],
            })
        return result

    def save_catalyst_assessment(self, assessment: Dict[str, Any]) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return institutional_ledger_dao.insert_catalyst_assessment(conn, assessment)

    def list_catalyst_assessments(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return institutional_ledger_dao.list_catalyst_assessments(conn)

    def save_estimate_record(self, record: Dict[str, Any]) -> dict[str, Any]:
        with self._connection(write=True) as conn:
            return institutional_ledger_dao.insert_estimate_record(conn, record)

    def list_estimate_records(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            return institutional_ledger_dao.list_estimate_records(conn)

    def import_legacy_records(self, source_digest: str, record_family: str, records: list[Dict[str, Any]]) -> dict[str, int]:
        """Idempotently import a validated legacy JSON list in one DB transaction."""
        if record_family not in {"routine", "catalyst", "estimate", "source"}:
            raise ValueError(f"unsupported legacy record family: {record_family}")
        prepared_sources = []
        if record_family == "source":
            prepared_sources = [self._materialize_source(dict(row)) for row in records]
        imported = skipped = 0
        with self._connection(write=True) as conn:
            for index, original in enumerate(records):
                record = dict(original)
                if record_family == "routine":
                    legacy_id = str(
                        record.get("event_id") or record.get("routine_event_id")
                        or f"{record.get('execution_id', '')}:{record.get('event_sequence', index)}"
                    )
                    record.setdefault(
                        "event_id",
                        "LEGACY-" + hashlib.sha256(
                            json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
                        ).hexdigest()[:32],
                    )
                elif record_family == "source":
                    legacy_id = f"{record.get('source_id', '')}:{record.get('revision') or record.get('source_revision') or index}"
                elif record_family == "catalyst":
                    legacy_id = str(record.get("catalyst_id") or index)
                else:
                    legacy_id = str(record.get("estimate_id") or index)
                payload_json = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
                payload_sha = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
                existing = conn.execute(
                    """SELECT payload_sha256 FROM state_import_receipts
                       WHERE source_digest=? AND record_family=? AND legacy_record_id=?""",
                    (source_digest, record_family, legacy_id),
                ).fetchone()
                if existing:
                    existing_sha = existing[0]
                    if existing_sha != payload_sha:
                        raise ValueError(f"import conflict for {record_family}:{legacy_id}")
                    skipped += 1
                    continue
                if record_family == "routine":
                    institutional_ledger_dao.append_routine_event(
                        conn, execution_id=str(record["execution_id"]),
                        event_type=str(record.get("event_type") or record.get("status") or "legacy_import"), payload=record
                    )
                    target_id = legacy_id
                elif record_family == "catalyst":
                    row = institutional_ledger_dao.append_catalyst_revision(conn, record)
                    target_id = str(row["catalyst_id"])
                elif record_family == "estimate":
                    row = institutional_ledger_dao.insert_estimate_record(conn, record)
                    target_id = str(row["estimate_id"])
                else:
                    materialized = prepared_sources[index]
                    fields = {k: v for k, v in materialized.items() if k != "content_snippet"}
                    row = institutional_ledger_dao.insert_source_capture(conn, fields)
                    target_id = f"{row['source_id']}:{row['revision']}"
                institutional_ledger_dao.insert_import_receipt(
                    conn, source_digest=source_digest, record_family=record_family,
                    legacy_record_id=legacy_id, payload_sha256=payload_sha,
                    target_record_id=target_id,
                )
                imported += 1
        return {"imported": imported, "skipped": skipped}
