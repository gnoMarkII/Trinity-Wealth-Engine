"""One-off migration (review 2026-12-17, C1/C2): re-replay USD symbols so the ledger and
holdings carry THB cost at historical (buy-date) FX and FX-inclusive realized P/L.

Dry-run by default; pass --apply to write through PortfolioLedgerService (UoW, atomic commit).
Back up the portfolio files before --apply.

    .venv\\Scripts\\python scripts/replay_usd_cost_basis.py --portfolio default
    .venv\\Scripts\\python scripts/replay_usd_cost_basis.py --portfolio default --apply
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", default="default")
    parser.add_argument("--apply", action="store_true", help="write changes (default: dry-run)")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()
    from tools.portfolio import get_default_service

    svc = get_default_service()
    report = svc._ledger_service.replay_currency_symbols("USD", portfolio_id=args.portfolio, dry_run=not args.apply)
    total_before = sum(r["realized_before_thb"] for r in report)
    total_after = sum(r["realized_after_thb"] for r in report)
    for r in report:
        print(
            f"[REPLAY {r['symbol']}] | realized {r['realized_before_thb']:,.2f} -> {r['realized_after_thb']:,.2f} THB"
            f" | cost_basis_thb {r['cost_basis_thb_before']} -> {r['cost_basis_thb_after']}"
        )
    mode = "APPLIED" if args.apply else "DRY-RUN"
    print(f"[{mode}] | {len(report)} USD symbols | realized {total_before:,.2f} -> {total_after:,.2f} THB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
