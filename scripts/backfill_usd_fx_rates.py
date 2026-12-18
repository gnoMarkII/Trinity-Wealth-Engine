"""Backfill historical USD/THB rates onto active USD ledger rows that have no FX_Rate.

Review 2026-12-16 (A4): ARR Gold rows were imported as USD without FX_Rate, so replay
recorded native USD amounts as Cost_THB / Realized_PnL_THB. This script:

- finds active (non-voided, non-reversal) USD BUY/SELL rows with a missing/invalid FX_Rate
- fetches the *historical* USDTHB close for each trade date (provider "fallback" is refused)
- dry-run by default; ``--apply`` writes through ``PortfolioService.edit_transaction``
  (fx_rate only, ``adjust_cash=False``) so every change goes through the normal
  UnitOfWork + per-symbol replay + atomic commit path.

Usage:
    .venv\\Scripts\\python scripts/backfill_usd_fx_rates.py --portfolio default
    .venv\\Scripts\\python scripts/backfill_usd_fx_rates.py --portfolio default --apply
"""
from __future__ import annotations

import argparse
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _valid_fx(raw: object) -> bool:
    try:
        value = Decimal(str(raw).strip())
    except (InvalidOperation, ValueError):
        return False
    return value.is_finite() and value > 0


def find_rows_missing_fx(rows: List[Dict]) -> List[Dict]:
    """Return active USD BUY/SELL rows whose FX_Rate is missing or not a positive number."""
    voided = {
        str(r.get("Related_Transaction_ID") or "").strip()
        for r in rows
        if str(r.get("Action") or "").strip().upper().startswith("VOID_")
        or str(r.get("Action") or "").strip().upper() == "REVERSAL"
    }
    voided.discard("")
    found = []
    for r in rows:
        action = str(r.get("Action") or "").strip().upper()
        tx_id = str(r.get("Transaction_ID") or "").strip()
        if str(r.get("Currency") or "").strip().upper() != "USD" or action not in ("BUY", "SELL"):
            continue
        if tx_id in voided:
            continue
        if not _valid_fx(r.get("FX_Rate")):
            found.append(r)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--portfolio", default="default")
    parser.add_argument("--apply", action="store_true", help="write changes (default: dry-run)")
    args = parser.parse_args()

    from tools.portfolio import get_default_service

    svc = get_default_service()
    rows = svc.repo.read_trade_log(portfolio_id=args.portfolio)
    targets = find_rows_missing_fx(rows)
    if not targets:
        print(f"[FX BACKFILL] | portfolio={args.portfolio} | nothing to do")
        return 0

    plan = []
    for r in targets:
        date_str = str(r.get("Timestamp") or "")[:10]
        rate, source = svc.fetch_fx_rate(date_str=date_str, fallback_rate=None)
        if source != "historical" or not rate or rate <= 0:
            print(f"[FX BACKFILL ABORT] | {r.get('Transaction_ID')} {date_str} | source={source} — no historical rate")
            return 2
        plan.append((r, float(rate)))
        print(
            f"[FX BACKFILL PLAN] | {r.get('Transaction_ID')} {date_str} {r.get('Symbol')} {r.get('Action')} "
            f"units={r.get('Units')} net={r.get('Net_Amount')} | Cost_THB {r.get('Cost_THB') or '-'} "
            f"| FX_Rate -> {rate:.4f} ({source})"
        )

    if not args.apply:
        print(f"[FX BACKFILL DRY-RUN] | {len(plan)} rows | re-run with --apply to write")
        return 0

    for r, rate in plan:
        svc.edit_transaction(tx_id=str(r["Transaction_ID"]), fx_rate=rate, adjust_cash=False, portfolio_id=args.portfolio)
        print(f"[FX BACKFILL APPLIED] | {r['Transaction_ID']} | FX_Rate={rate:.4f}")

    remaining = find_rows_missing_fx(svc.repo.read_trade_log(portfolio_id=args.portfolio))
    print(f"[FX BACKFILL DONE] | applied={len(plan)} | remaining_missing={len(remaining)}")
    return 0 if not remaining else 1


if __name__ == "__main__":
    raise SystemExit(main())
