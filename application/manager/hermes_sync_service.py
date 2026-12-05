"""Application service for managing NousResearch/hermes-agent sync status.

Hexagonal Architecture Rule (Layer 2 - Application):
Delegates all git subprocess and filesystem operations to HermesSyncPort.
"""
from __future__ import annotations

from typing import Optional

from application.manager.ports import HermesSyncPort
from core.sandbox.models import HermesSyncStatus


class HermesSyncService:
    """Orchestrates upstream status checks and updates for NousResearch/hermes-agent via port."""

    def __init__(self, sync_port: Optional[HermesSyncPort] = None) -> None:
        self._sync_port = sync_port

    def get_sync_status(self) -> HermesSyncStatus:
        if self._sync_port is None:
            return HermesSyncStatus(
                is_installed=False,
                current_commit="none",
                upstream_commit="none",
                has_updates=False,
                last_synced_at=None,
            )
        return self._sync_port.get_sync_status()

    def trigger_sync(self) -> tuple[bool, str]:
        if self._sync_port is None:
            return False, "Hermes sync adapter is not configured"
        return self._sync_port.trigger_sync()
