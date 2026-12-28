"""Unpack a backup into a new folder and verify it. The live vault and data are never touched.

BACKUP is an invest-agents-....7z file, or a bundle-... folder from before 2026-12-28. A file opens with
the web password (WEBUI_PASSWORD) of the day it was made; before 2026-12-28, with the backup passphrase.
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.archivist.recovery_bundle import restore_recovery_bundle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path)
    parser.add_argument("target", type=Path, help="folder to create; it must not exist yet")
    args = parser.parse_args()

    if args.backup.is_dir():
        result = restore_recovery_bundle(bundle_root=args.backup, restore_root=args.target)
    else:
        import py7zr

        with tempfile.TemporaryDirectory(dir=args.target.resolve().parent) as unpacked:
            with py7zr.SevenZipFile(args.backup, "r", password=getpass.getpass("Password: ")) as archive:
                archive.extractall(unpacked)
            bundle = next(Path(unpacked).iterdir())
            result = restore_recovery_bundle(bundle_root=bundle, restore_root=args.target)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
