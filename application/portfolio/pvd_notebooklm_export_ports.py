"""Outbound Ports and Data Models for PVD Allocation NotebookLM Research Export.

Hexagonal Architecture Invariant:
This module defines application-level abstractions and contracts. It MUST NOT
import concrete adapters, database drivers, web frameworks, or CLI tools directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable


@dataclass
class PvdCorpusSnapshot:
    """Immutable in-memory snapshot of Bank PVD menu, optimization outputs, and institutional context."""

    portfolio_id: str
    plan_name: str
    snapshot_at: str
    menu: Dict[str, Any] = field(default_factory=dict)
    active_quant: Dict[str, Any] = field(default_factory=dict)
    active_ai: Optional[Dict[str, Any]] = None
    strategy_matrix: List[Dict[str, Any]] = field(default_factory=list)
    readiness: Dict[str, Any] = field(default_factory=dict)
    external_portfolios: List[Dict[str, Any]] = field(default_factory=list)
    axis_targets: Optional[Dict[str, Any]] = None
    axis_snapshot: Optional[Dict[str, Any]] = None
    macro_context: Dict[str, Any] = field(default_factory=dict)
    fund_metrics: List[Dict[str, Any]] = field(default_factory=list)
    risk_analytics: Dict[str, Any] = field(default_factory=dict)
    research_intel: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PvdExportRecord:
    """Durable record of a PVD NotebookLM research export job."""

    export_id: str
    portfolio_id: str
    request_key: str
    content_hash: str
    job_id: Optional[str] = None
    state: str = "queued"
    stage: str = "initialized"
    snapshot_at: str = ""
    notebook_id: Optional[str] = None
    notebook_url: Optional[str] = None
    manifest_path: Optional[str] = None
    inventory: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    created_at: float = 0.0
    updated_at: float = 0.0


@runtime_checkable
class PvdCorpusReaderPort(Protocol):
    """Port for capturing the full PVD allocation corpus and multi-mode simulation matrix."""

    def capture_snapshot(self, portfolio_id: str = "default") -> PvdCorpusSnapshot:
        """Capture bank menu, Quant/AI recommendations, 6-mode matrix, metrics, and macro/axis context."""
        ...


@runtime_checkable
class PvdExportBundlePort(Protocol):
    """Port for compiling a PvdCorpusSnapshot into a frozen markdown bundle with manifest."""

    def build_bundle(
        self, export_id: str, snapshot: PvdCorpusSnapshot
    ) -> Tuple[Path, str, Dict[str, Any]]:
        """Construct deterministic markdown source parts and return (bundle_path, content_hash, inventory)."""
        ...

    def cleanup_bundle(
        self, bundle_dir: Path, keep_manifest_path: Optional[str] = None
    ) -> None:
        """Delete a duplicate provisional bundle directory unless it matches keep_manifest_path."""
        ...

    def read_manifest(self, manifest_path: str) -> Optional[Dict[str, Any]]:
        """Read and parse manifest.json from disk, returning None if unavailable."""
        ...

    def resolve_bundle_dir(self, manifest_path: Optional[str]) -> Optional[Path]:
        """Verify and return the bundle directory for manifest_path, or None if missing."""
        ...


@runtime_checkable
class PvdExportRepositoryPort(Protocol):
    """Port for persistent storage of PVD export metadata."""

    def create(self, record: PvdExportRecord) -> PvdExportRecord:
        ...

    def get_by_id(self, export_id: str) -> Optional[PvdExportRecord]:
        ...

    def get_by_content_hash(self, portfolio_id: str, content_hash: str) -> Optional[PvdExportRecord]:
        ...

    def get_latest(self, portfolio_id: str) -> Optional[PvdExportRecord]:
        ...

    def claim_for_execution(
        self, export_id: str, job_id: str
    ) -> Optional[PvdExportRecord]:
        """Atomically transition an eligible export to uploading for job_id (optimistic CAS fence)."""
        ...

    def update_state(
        self,
        export_id: str,
        state: str,
        stage: str,
        *,
        job_id: Optional[str] = None,
        notebook_id: Optional[str] = None,
        notebook_url: Optional[str] = None,
        manifest_path: Optional[str] = None,
        inventory: Optional[Dict[str, Any]] = None,
        warnings: Optional[List[str]] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
        expected_states: Optional[Tuple[str, ...]] = None,
    ) -> Optional[PvdExportRecord]:
        ...


@runtime_checkable
class PvdExportDispatchPort(Protocol):
    """Port for dispatching background NotebookLM export jobs."""

    def dispatch(
        self,
        instruction: str,
        card_id: Optional[str] = None,
        flow: str = "pvd_notebooklm",
        scope: str = "both",
    ) -> str:
        ...


@runtime_checkable
class PvdExportPipelinePort(Protocol):
    """Port for uploading and verifying a frozen PVD bundle onto Google NotebookLM."""

    async def execute_export(
        self,
        export_id: str,
        bundle_dir: Path,
        title: Optional[str] = None,
        on_step: Optional[Callable[[str, str], None]] = None,
    ) -> Dict[str, Any]:
        ...
