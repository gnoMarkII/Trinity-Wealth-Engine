"""Bring note search up to date. Run daily by the InvestAgents-SearchIndex task."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# Vault paths in .env are relative to the project, and are read when the modules load.
os.chdir(PROJECT_ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

from tools.desktop_notice import show_desktop_notice  # noqa: E402
from core.logger import get_logger, setup_logging  # noqa: E402
from tools.archivist.index_refresh import refresh_search_index  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    setup_logging()
    try:
        result = refresh_search_index(Path(os.getenv("OBSIDIAN_VAULT_PATH", "./memories")))
    except Exception as exc:
        get_logger(__name__).exception("Search index refresh failed")
        show_desktop_notice("อัปเดตดัชนีค้นหาโน้ตไม่สำเร็จ", str(exc)[:200])
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
