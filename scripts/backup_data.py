"""Back up the vault and data folders. Run daily by the InvestAgents-Backup task.

Exit code: 0 done, 1 no backup was made, 2 saved locally but not to the cloud folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from tools.desktop_notice import show_desktop_notice  # noqa: E402
from core.logger import get_logger, setup_logging  # noqa: E402
from tools.archivist.scheduled_backup import run_backup  # noqa: E402

PASSPHRASE_FILE = PROJECT_ROOT / "data" / "backup_passphrase.dpapi"


def read_passphrase() -> Optional[str]:
    """Read the passphrase saved by set_backup_passphrase.ps1; only this Windows user can."""
    if not PASSPHRASE_FILE.is_file():
        return None
    import win32crypt

    blob = bytes.fromhex(PASSPHRASE_FILE.read_text(encoding="ascii").strip())
    return win32crypt.CryptUnprotectData(blob, None, None, None, 0)[1].decode("utf-16-le")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, default=PROJECT_ROOT.parent / "invest-agents-backups")
    parser.add_argument("--cloud-dir", type=Path)
    parser.add_argument("--keep", type=int, default=7)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    passphrase = None
    if args.cloud_dir:
        try:
            passphrase = read_passphrase()
        except Exception:
            # The local backup must still be made; the missing passphrase is reported below.
            get_logger(__name__).exception("Backup passphrase could not be read")

    vault = Path(os.getenv("OBSIDIAN_VAULT_PATH", "./memories")).expanduser()
    try:
        result = run_backup(
            vault_root=(PROJECT_ROOT / vault).resolve(),
            data_root=PROJECT_ROOT / "data",
            backup_dir=args.backup_dir,
            cloud_dir=args.cloud_dir,
            passphrase=passphrase,
            keep=args.keep,
        )
    except Exception as exc:
        get_logger(__name__).exception("Backup failed")
        show_desktop_notice("สำรองข้อมูล invest-agents ไม่สำเร็จ", str(exc)[:200])
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["cloud_error"]:
        show_desktop_notice("สำรองข้อมูลไว้ในเครื่องแล้ว แต่ยังไม่ขึ้น Google Drive", result["cloud_error"][:200])
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
