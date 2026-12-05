"""Atomic, FileLock-protected Markdown Vault Sync History Store Adapter.

Architecture Layer: tools/portfolio/adapters/markdown/ (Driven Infrastructure Adapter)
Replaces direct `.tmp` filesystem writes inside `tools/portfolio/services/*_sync_service.py`.
Uses `tools._atomic_io._atomic_write_to` (temp + flush + os.fsync + os.replace) + `FileLock`.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List

from filelock import FileLock

from tools._atomic_io import _atomic_write_to
from tools.archivist.maintenance_guard import assert_write_allowed
from tools.portfolio.adapters.markdown.paths import (
    get_trades_log_filepath,
    get_vault_path,
)
from tools.portfolio.ports.trade_ingestion_port import SyncHistoryStorePort

log = logging.getLogger(__name__)


def _sanitize_token(raw: Any, fallback: str = "default") -> str:
    cleaned = str(raw or fallback).strip().lower()
    sanitized = re.sub(r"[^a-zA-Z0-9_.-]", "_", cleaned)
    return sanitized or fallback


class MarkdownSyncHistoryStoreAdapter(SyncHistoryStorePort):
    """Concrete Vault-backed sync history store using atomic fsync writes."""

    def _history_file(self, broker: str, portfolio_id: str, account_email: str) -> Path:
        sync_dir = get_vault_path() / ".sync_history"
        assert_write_allowed(sync_dir)
        sync_dir.mkdir(parents=True, exist_ok=True)
        safe_broker = _sanitize_token(broker, "broker")
        safe_email = _sanitize_token(account_email, "default")
        safe_pid = _sanitize_token(portfolio_id, "default")
        return sync_dir / f"{safe_broker}_{safe_email}_{safe_pid}.json"

    def load_history(self, broker: str, portfolio_id: str, account_email: str) -> Dict[str, Any]:
        default_state: Dict[str, Any] = {
            "account_email": account_email,
            "portfolio_id": portfolio_id,
            "synced_emails": {},
        }
        history_file = self._history_file(broker, portfolio_id, account_email)
        if not history_file.exists():
            return default_state
        lock_file = history_file.with_suffix(".lock")
        try:
            with FileLock(str(lock_file), timeout=10):
                if not history_file.exists():
                    return default_state
                with history_file.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    return default_state
                data.setdefault("synced_emails", {})
                return data
        except Exception as exc:
            log.warning("Could not read %s sync history file %s: %s", broker, history_file, exc)
            return default_state

    def save_history(
        self,
        broker: str,
        portfolio_id: str,
        account_email: str,
        history: Dict[str, Any],
    ) -> None:
        history_file = self._history_file(broker, portfolio_id, account_email)
        lock_file = history_file.with_suffix(".lock")
        try:
            with FileLock(str(lock_file), timeout=10):
                _atomic_write_to(
                    history_file,
                    json.dumps(history, ensure_ascii=False, indent=2),
                )
        except Exception as exc:
            log.error("Failed to write %s sync history to %s: %s", broker, history_file, exc)

    def read_trade_log_rows(self, portfolio_id: str) -> List[Dict[str, str]]:
        fpath = get_trades_log_filepath(portfolio_id)
        if not fpath.exists():
            return []
        try:
            with fpath.open("r", encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
        except Exception as exc:
            log.warning("Could not load existing trade log rows for %s: %s", portfolio_id, exc)
            return []
