"""Rebuild a portfolio's performance history from its trades and historical closing prices.

Shows the result by default; --apply writes it, after copying the old history to .backups.
Run it again after correcting old trades. Stop the backend before --apply.

    .venv\\Scripts\\python scripts/rebuild_performance_history.py --cash-from 2026-11-14
    .venv\\Scripts\\python scripts/rebuild_performance_history.py --cash-from 2026-11-14 --apply
    .venv\\Scripts\\python scripts/rebuild_performance_history.py --restore <backup file>
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--portfolio", default="default")
    parser.add_argument("--cash-from", type=date.fromisoformat, help="date from which the recorded cash is reliable")
    parser.add_argument("--through", type=date.fromisoformat, help="last day to rebuild (default: yesterday)")
    parser.add_argument("--out", type=Path, help="also write recorded and rebuilt values to this JSON file")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true", help="write the rebuilt history")
    action.add_argument("--restore", type=Path, help="put a backed-up history back")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()
    from core.market_calendar import BANGKOK_TZ
    from tools.portfolio.adapters.markdown.performance_adapter import MarkdownPerformanceAdapter
    from tools.portfolio.adapters.markdown.repository_adapter import MarkdownVaultRepositoryAdapter
    from tools.portfolio.adapters.price_history_adapter import PriceHistoryAdapter
    from tools.portfolio.adapters.thai_fund.finnomena_adapter import FinnomenaFundAdapter
    from tools.portfolio.services.history_rebuild_service import HistoryRebuildService

    history = MarkdownPerformanceAdapter()
    if args.restore:
        backup = history.restore_history(args.portfolio, args.restore)
        print(f"[RESTORED] | {args.restore} | replaced history kept at {backup}")
        return 0

    service = HistoryRebuildService(
        MarkdownVaultRepositoryAdapter(), history, PriceHistoryAdapter(FinnomenaFundAdapter())
    )
    through = args.through or datetime.now(BANGKOK_TZ).date() - timedelta(days=1)
    try:
        result = service.rebuild(args.portfolio, through, args.cash_from, apply=args.apply)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    rows = result.rebuilt.rows
    for name, days in sorted(result.rebuilt.estimated.items()):
        print(f"[ESTIMATED {name}] | {len(days)} days | {days[0]} to {days[-1]}")
    if args.out:
        fields = ("Date", "Total_NAV_THB", "Total_Cost", "Cash_Balance", "Realized_PnL_Total")
        args.out.write_text(
            json.dumps({
                "recorded": [{f: str(r.get(f) or "") for f in fields} for r in result.recorded],
                "rebuilt": [{f: str(r[f]) for f in fields} for r in rows],
            }),
            encoding="utf-8",
        )
    last = rows[-1]
    print(
        f"[{'APPLIED' if args.apply else 'DRY-RUN'}] | {len(rows)} days {rows[0]['Date']} to {last['Date']} | "
        f"last NAV {last['Total_NAV_THB']:,} cost {last['Total_Cost']:,} realized {last['Realized_PnL_Total']:,}"
        + (f" | old history kept at {result.backup}" if result.backup else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
