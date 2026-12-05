"""Subprocess-backed Git Sync Adapter implementing HermesSyncPort."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import subprocess
from typing import Optional

from application.manager.ports import HermesSyncPort
from core.sandbox.models import HermesSyncStatus

HERMES_DIR = Path("services/hermes_agent")


class SubprocessGitSyncAdapter(HermesSyncPort):
    """Concrete driven adapter executing git status/pull commands for NousResearch/hermes-agent."""

    def __init__(self, hermes_path: Path = HERMES_DIR) -> None:
        self._hermes_path = Path(hermes_path)
        self._last_synced_at: Optional[str] = None

    def get_sync_status(self) -> HermesSyncStatus:
        if not (self._hermes_path / ".git").is_dir():
            return HermesSyncStatus(
                is_installed=False,
                current_commit="none",
                upstream_commit="none",
                has_updates=False,
                last_synced_at=None,
            )

        upstream_commit = "upstream/main"
        has_updates = False
        try:
            head_proc = subprocess.run(
                ["git", "-C", str(self._hermes_path), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            current_commit = head_proc.stdout.strip()

            upstream_ref: str | None = None
            for candidate in ("@{u}", "upstream/main", "origin/main"):
                check_proc = subprocess.run(
                    ["git", "-C", str(self._hermes_path), "rev-parse", "--verify", "--quiet", candidate],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if check_proc.returncode == 0:
                    upstream_ref = candidate
                    break

            if upstream_ref is not None:
                up_hash_proc = subprocess.run(
                    ["git", "-C", str(self._hermes_path), "rev-parse", "--short", upstream_ref],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                )
                upstream_commit = up_hash_proc.stdout.strip()
                count_proc = subprocess.run(
                    ["git", "-C", str(self._hermes_path), "rev-list", "--count", f"HEAD..{upstream_ref}"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                )
                behind_count = int((count_proc.stdout or "0").strip() or "0")
                has_updates = behind_count > 0
        except Exception:
            current_commit = "unknown"

        return HermesSyncStatus(
            is_installed=True,
            current_commit=current_commit,
            upstream_commit=upstream_commit,
            has_updates=has_updates,
            last_synced_at=self._last_synced_at,
        )

    def trigger_sync(self) -> tuple[bool, str]:
        if not self._hermes_path.is_dir():
            return False, "services/hermes_agent directory does not exist"
        try:
            proc = subprocess.run(
                ["git", "-C", str(self._hermes_path), "pull", "--ff-only"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                self._last_synced_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            return proc.returncode == 0, proc.stdout or proc.stderr
        except Exception as exc:
            return False, str(exc)
