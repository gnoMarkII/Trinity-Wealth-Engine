"""Back up the vault and data folders into one encrypted file. Run every Sunday by the InvestAgents-Backup task.

The file opens with the web password (WEBUI_PASSWORD) of that day. Uploading it is up to the user.
Exit code: 0 done, 1 no backup was made.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from tools.desktop_notice import show_desktop_notice  # noqa: E402
from core.logger import get_logger, setup_logging  # noqa: E402
from tools.archivist.scheduled_backup import run_backup  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, default=PROJECT_ROOT.parent / "invest-agents-backups")
    parser.add_argument("--keep", type=int, default=3, help="backups kept")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    vault = Path(os.getenv("OBSIDIAN_VAULT_PATH", "./memories")).expanduser()
    try:
        result = run_backup(
            vault_root=(PROJECT_ROOT / vault).resolve(),
            data_root=PROJECT_ROOT / "data",
            backup_dir=args.backup_dir,
            passphrase=os.getenv("WEBUI_PASSWORD", ""),
            keep=args.keep,
        )
    except Exception as exc:
        get_logger(__name__).exception("Backup failed")
        show_desktop_notice("สำรองข้อมูล invest-agents ไม่สำเร็จ", str(exc)[:200])
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
