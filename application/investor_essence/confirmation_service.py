"""Application service for confirming investor essence with idempotent CAS pointers."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from core.investor_essence.claims import build_confirmation_snapshot
from core.investor_essence.models import (
    ConfirmedSnapshotRecord,
    SessionStatus,
)
from application.investor_essence.dto import ConfirmationView
from application.investor_essence.errors import (
    CurrentRefConflictError,
    IdempotencyConflictError,
    ResourceNotFoundError,
    RevisionConflictError,
    ValidationFailedError,
)
from application.investor_essence.ports import (
    ClockPort,
    IdGeneratorPort,
    InvestorRuntimeUowFactory,
    KnowledgePublicationPort,
    KnowledgeWritePort,
)

logger = logging.getLogger(__name__)


def _compute_request_hash(payload: Dict[str, Any]) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _confirmed_before(idempotency_key: str, uow: Any, req_hash: str) -> Optional[ConfirmationView]:
    """The answer when this command was carried out already, else None."""
    if idempotency_key:
        cached = uow.intents.get_command_receipt("workspace", "confirm_essence", idempotency_key)
        if cached:
            if cached.get("request_hash") != req_hash:
                raise IdempotencyConflictError(idempotency_key)
            res = cached["result"]
            return ConfirmationView(
                confirmation_id=res["confirmation_id"],
                status=res["status"],
                accepted_claims_count=res["accepted_claims_count"],
                artifact_ref=res.get("artifact_ref"),
                message=res.get("message", "Essence confirmed (idempotent replay)"),
            )


def _claims_hash(snapshot: Any) -> str:
    # 4. Compute Content Hash of confirmed snapshot
    serialized_claims = [
        {
            "claim_id": c.claim_id,
            "final_text": c.final_text,
            "text_revision": c.text_revision,
            "source_kind": c.source_kind.value,
            "fit_rating": c.fit_rating.value,
        }
        for c in snapshot.per_claim_snapshot
    ]
    content_hash = hashlib.sha256(
        json.dumps(serialized_claims, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return content_hash


def _essence_snapshot(
    session_id: str, summary: Any, confirmation_id: str, now_iso: str, snapshot: Any, content_hash: str,
) -> Dict[str, Any]:
    snapshot_dict = {
        "confirmation_id": confirmation_id,
        "session_id": session_id,
        "statement": summary.statement,
        "accepted_claims": [
            {
                "claim_id": c.claim_id,
                "text": c.text,
                "effective_text": c.effective_text,
                "final_text": c.effective_text,
                "source_kind": c.source_kind.value,
                "fit_rating": c.fit_rating.value if c.fit_rating else "exact",
                "text_revision": c.text_revision,
                "evidence_refs": [
                    {
                        "answer_id": er.answer_id,
                        "question_id": er.question_id,
                        "revision": er.revision,
                        "quote": er.quote,
                        "evidence_type": er.evidence_type.value,
                    }
                    for er in c.evidence_refs
                ],
            }
            for c in snapshot.accepted_claims
        ],
        "unresolved_topics": list(snapshot.unresolved_topics),
        "coverage_report": [
            {
                "topic": ci.topic,
                "status": ci.status,
                "supporting_answer_ids": ci.supporting_answer_ids,
            }
            for ci in summary.coverage_report
        ],
        "content_hash": content_hash,
        "confirmed_at_iso": now_iso,
    }
    return snapshot_dict


def _save_confirmed(
    session_id: str, uow: Any, summary: Any, confirmation_id: str, now_iso: str, content_hash: str,
    artifact_ref_str: str, snapshot_dict: Dict[str, Any],
) -> None:
    """Keeps the snapshot and points to it, unless someone else moved the pointer."""
    # 5. Persist immutable confirmed snapshot
    record = ConfirmedSnapshotRecord(
        snapshot_id=confirmation_id,
        scope="workspace",
        scope_id="workspace",
        kind="investor_essence",
        source_id=session_id,
        source_revision=summary.revision,
        content_hash=content_hash,
        snapshot_json=json.dumps(snapshot_dict, ensure_ascii=False),
        confirmed_at_iso=now_iso,
    )
    uow.planning.save_confirmed_snapshot(record)

    # 6. CAS Update on Planning Repository
    current_pointer = uow.planning.get_confirmed_pointer("workspace", "investor_essence")
    cas_ok = uow.planning.set_confirmed_pointer(
        scope="workspace",
        kind="investor_essence",
        artifact_ref=artifact_ref_str,
        expected_ref=current_pointer,
        snapshot=snapshot_dict,
    )
    if not cas_ok:
        actual_pointer = uow.planning.get_confirmed_pointer("workspace", "investor_essence")
        raise CurrentRefConflictError(
            scope="workspace",
            expected_ref=current_pointer,
            actual_ref=actual_pointer,
        )


class ConfirmationService:
    """Use cases for finalizing and confirming investor essence."""

    def __init__(
        self,
        uow_factory: InvestorRuntimeUowFactory,
        clock: ClockPort,
        id_gen: IdGeneratorPort,
        knowledge_write: Optional[KnowledgeWritePort] = None,
        knowledge_publisher: Optional[KnowledgePublicationPort] = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._clock = clock
        self._id_gen = id_gen
        self._knowledge_write = knowledge_write
        self._knowledge_publisher = knowledge_publisher

    def _publish(
        self, idempotency_key: str, req_hash: str, confirmation_id: str, snapshot: Any,
        artifact_ref_dict: Dict[str, str], snapshot_dict: Dict[str, Any], view: ConfirmationView,
    ) -> ConfirmationView:
        """External publication; a failure only changes the message."""
        publisher = self._knowledge_publisher
        if publisher is None and self._knowledge_write is not None and hasattr(self._knowledge_write, "publish_essence"):
            publisher = self._knowledge_write  # type: ignore[assignment]
        if publisher is not None:
            try:
                pub_ref = publisher.publish_essence(
                    confirmation_id=confirmation_id,
                    snapshot_dict=snapshot_dict,
                    idempotency_key=idempotency_key,
                )
                if pub_ref:
                    view = ConfirmationView(
                        confirmation_id=confirmation_id,
                        status="committed",
                        accepted_claims_count=len(snapshot.accepted_claims),
                        artifact_ref=pub_ref,
                        message="Investor essence confirmed and published successfully",
                    )
                    if idempotency_key:
                        with self._uow_factory.open() as post_uow:
                            post_uow.intents.save_command_receipt(
                                scope="workspace",
                                use_case="confirm_essence",
                                idempotency_key=idempotency_key,
                                request_hash=req_hash,
                                result=asdict(view),
                            )
                            post_uow.commit()
            except Exception as e:
                logger.warning("Post-commit knowledge publication failed for %s: %s", confirmation_id, e)
                view = ConfirmationView(
                    confirmation_id=confirmation_id,
                    status="committed",
                    accepted_claims_count=len(snapshot.accepted_claims),
                    artifact_ref=artifact_ref_dict,
                    message=f"Investor essence committed; Vault publication deferred: {e}",
                )
        return view

    def confirm_essence(
        self,
        session_id: str,
        accepted_claim_ids: Optional[List[str]] = None,
        expected_summary_revision: Optional[int] = None,
        idempotency_key: str = "",
    ) -> ConfirmationView:
        with self._uow_factory.open() as uow:
            req_payload = {
                "session_id": session_id,
                "accepted_claim_ids": sorted(accepted_claim_ids or []),
                "expected_summary_revision": expected_summary_revision,
            }
            req_hash = _compute_request_hash(req_payload)

            # 1. Idempotency Check
            earlier = _confirmed_before(idempotency_key, uow, req_hash)
            if earlier is not None:
                return earlier

            # 2. Retrieve Summary Draft
            summary = uow.sessions.get_summary(session_id)
            if not summary:
                raise ResourceNotFoundError("EssenceSummaryDraft", session_id)

            if expected_summary_revision is not None and summary.revision != expected_summary_revision:
                raise RevisionConflictError(
                    resource_id=summary.summary_id,
                    expected_revision=expected_summary_revision,
                    actual_revision=summary.revision,
                )

            # 3. Build snapshot using pure domain logic
            confirmation_id = self._id_gen.new_id()
            now_iso = self._clock.now_utc()
            try:
                snapshot = build_confirmation_snapshot(
                    confirmation_id=confirmation_id,
                    session_id=session_id,
                    claims=summary.claims,
                    unresolved_topics=summary.unresolved_topics,
                    evidence_snapshot_hash=summary.context_hash,
                    confirmed_at_iso=now_iso,
                    accepted_claim_ids=accepted_claim_ids,
                )
            except ValueError as ex:
                raise ValidationFailedError(str(ex))

            content_hash = _claims_hash(snapshot)

            doc_key = f"investor-essence-{confirmation_id}"
            artifact_ref_str = f"vault:investor_essence:{confirmation_id}:{content_hash[:16]}"
            artifact_ref_dict = {
                "document_key": doc_key,
                "note_id": confirmation_id,
                "revision_id": "1",
                "content_hash": content_hash,
                "artifact_set_hash": content_hash,
            }

            snapshot_dict = _essence_snapshot(session_id, summary, confirmation_id, now_iso, snapshot, content_hash)
            _save_confirmed(
                session_id, uow, summary, confirmation_id, now_iso, content_hash, artifact_ref_str, snapshot_dict,
            )

            # 6. Update Session Status & Commit SQLite BEFORE external Vault publication
            session = uow.sessions.get(session_id)
            if session:
                session.status = SessionStatus.CONFIRMED
                session.updated_at_iso = now_iso
                uow.sessions.save(session)

            view = ConfirmationView(
                confirmation_id=confirmation_id,
                status="committed",
                accepted_claims_count=len(snapshot.accepted_claims),
                artifact_ref=artifact_ref_dict,
                message="Investor essence confirmed and published successfully",
            )

            if idempotency_key:
                uow.intents.save_command_receipt(
                    scope="workspace",
                    use_case="confirm_essence",
                    idempotency_key=idempotency_key,
                    request_hash=req_hash,
                    result=asdict(view),
                )

            uow.commit()

        # 7. External Knowledge Publication runs strictly AFTER SQLite commit
        view = self._publish(
            idempotency_key, req_hash, confirmation_id, snapshot, artifact_ref_dict, snapshot_dict, view,
        )

        return view

    def get_current_confirmed_essence(self) -> Optional[Dict[str, Any]]:
        with self._uow_factory.open() as uow:
            pointer = uow.planning.get_confirmed_pointer("workspace", "investor_essence")
            if not pointer:
                return None
            snapshot = uow.planning.get_confirmed_snapshot("workspace", "investor_essence")
            if snapshot:
                res = dict(snapshot)
                res["scope"] = "workspace"
                res["kind"] = "investor_essence"
                res["pointer"] = pointer
                return res
            return {
                "scope": "workspace",
                "kind": "investor_essence",
                "pointer": pointer,
            }
