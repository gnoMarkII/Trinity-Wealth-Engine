"""Migrate legacy promise ledgers:
1. Convert 'Quietly dropped' entries with empty evidence_quote to 'Not mentioned'
   (unconfirmed absence in transcript, excluded from credibility penalty).
2. Fix two legacy NFLX records whose delta_pct was stored in percentage points
   instead of fractional ratio (with outcome_value=None).

Usage:
    .venv\\Scripts\\python scripts/migrate_promise_not_mentioned.py --dry-run
    .venv\\Scripts\\python scripts/migrate_promise_not_mentioned.py --apply
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.promise_check.scoring import compute_promise_delta_and_slip, compute_promise_scores  # noqa: E402
from tools._atomic_io import _atomic_write_to  # noqa: E402

TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "cache" / "transcripts"
BACKUPS_DIR = PROJECT_ROOT / "data" / "backups"

# Legacy NFLX entries verified against their verbatim evidence_quote:
# - P-NFLX-FY2024Q4-05: target 12-14%, evidence "We delivered 16% revenue growth" -> delta = (16-14)/14
# - P-NFLX-FY2025Q2-03: target 100 (% growth, "roughly double"), evidence "Ad sales two and a half times in 2025." -> 150% growth, delta = (150-100)/100 = 0.5
LEGACY_OUTCOME_FIXES: Dict[str, Dict[str, float]] = {
    "NFLX": {
        "P-NFLX-FY2024Q4-05": 16.0,
        "P-NFLX-FY2025Q2-03": 150.0,
    },
}


def _summarize(scores: Dict[str, Any]) -> str:
    counts = scores.get("counts", {})
    return (
        f"credibility={scores.get('credibility')} ({scores.get('grade')}) | "
        f"confidence={scores.get('confidence')} | "
        f"delivery={scores.get('delivery')} | "
        f"transparency={scores.get('transparency')} | "
        f"n_resolved={scores.get('n_resolved')} | "
        f"quietly_dropped={counts.get('Quietly dropped', 0)} | "
        f"not_mentioned={counts.get('Not mentioned', 0)}"
    )


def migrate_ledger(ticker: str, ledger: Dict[str, Any]) -> List[str]:
    """Mutate ledger dict in place; return list of human-readable change descriptions."""
    changes: List[str] = []
    outcome_fixes = LEGACY_OUTCOME_FIXES.get(ticker.upper(), {})

    for p in ledger.get("promises", []):
        pid = p.get("id", "UNKNOWN")

        # 1. Quietly dropped without positive evidence_quote -> Not mentioned
        if p.get("status") == "Quietly dropped" and not (p.get("evidence_quote") or "").strip():
            p["status"] = "Not mentioned"
            due = p.get("due") or "unknown"
            resolved_in = p.get("resolved_in") or "latest"
            p["notes"] = (
                f"Searched calls {due} through {resolved_in} transcripts; "
                "commitment was not mentioned (unconfirmed, excluded from scoring)."
            )
            p["notes_th"] = (
                f"ตรวจสอบบทสนทนาตั้งแต่ {due} ถึง {resolved_in} "
                "แล้วไม่พบการพูดถึงคำสัญญานี้ (ยังไม่ยืนยันผล จึงไม่นับหักคะแนน)"
            )
            changes.append(f"  - {pid}: Quietly dropped -> Not mentioned (empty evidence_quote)")

        # 2. Legacy NFLX delta_pct fix
        if pid in outcome_fixes and p.get("outcome_value") is None:
            old_delta = p.get("delta_pct")
            new_outcome = outcome_fixes[pid]
            p["outcome_value"] = new_outcome
            p["actual_numeric"] = new_outcome
            calc_delta, calc_slip = compute_promise_delta_and_slip(
                p, new_outcome, resolved_in=p.get("resolved_in")
            )
            p["delta_pct"] = calc_delta
            if calc_slip is not None:
                p["slip_quarters"] = calc_slip
            changes.append(
                f"  - {pid}: outcome_value None -> {new_outcome}, delta_pct {old_delta} -> {calc_delta}"
            )

    return changes


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate promise ledgers for Phase 0.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview changes without writing (default).")
    mode.add_argument("--apply", action="store_true", help="Backup and atomically write updated ledgers.")
    args = parser.parse_args()

    apply_changes = bool(args.apply)
    ledger_paths = sorted(TRANSCRIPTS_DIR.glob("*/promise_ledger.json"))
    if not ledger_paths:
        print(f"No promise_ledger.json files found under {TRANSCRIPTS_DIR}")
        return 0

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = BACKUPS_DIR / f"promise_ledgers_{timestamp}"
    affected = 0

    for path in ledger_paths:
        ticker = path.parent.name
        raw = json.loads(path.read_text(encoding="utf-8"))
        before_scores = compute_promise_scores(raw)
        changes = migrate_ledger(ticker, raw)
        if not changes:
            continue

        affected += 1
        after_scores = compute_promise_scores(raw)
        print(f"\n[{ticker}] {path.relative_to(PROJECT_ROOT)}")
        for line in changes:
            print(line)
        print(f"  BEFORE: {_summarize(before_scores)}")
        print(f"  AFTER : {_summarize(after_scores)}")

        if apply_changes:
            backup_path = backup_root / ticker / path.name
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup_path)
            serialized = json.dumps(raw, ensure_ascii=False, indent=2) + "\n"
            _atomic_write_to(path, serialized)
            print(f"  SAVED  (backup: {backup_path.relative_to(PROJECT_ROOT)})")

    mode_label = "APPLIED" if apply_changes else "DRY-RUN"
    print(f"\n[{mode_label}] Scanned {len(ledger_paths)} ledger(s); {affected} ticker(s) affected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
