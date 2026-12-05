"""Deterministic Decimal portfolio rebalance drift calculator for portfolio_rebalance_check skill."""
from decimal import Decimal, ROUND_HALF_UP
import json
import trinity_tools


def audit_rebalance_drift(
    current_weights: dict[str, Decimal],
    target_weights: dict[str, Decimal],
    tolerance_pct: Decimal = Decimal("5.0"),
) -> dict[str, object]:
    all_tickers = sorted(set(current_weights) | set(target_weights))
    drifts: dict[str, dict[str, str | bool]] = {}
    breaches: list[str] = []

    for ticker in all_tickers:
        cur = current_weights.get(ticker, Decimal("0"))
        tgt = target_weights.get(ticker, Decimal("0"))
        diff = (cur - tgt).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        breach = abs(diff) > tolerance_pct
        if breach:
            breaches.append(ticker)
        drifts[ticker] = {
            "current_pct": str(cur.quantize(Decimal("0.01"))),
            "target_pct": str(tgt.quantize(Decimal("0.01"))),
            "drift_pct": str(diff),
            "needs_rebalance": breach,
        }

    return {"tolerance_pct": str(tolerance_pct), "breaches": breaches, "positions": drifts}


if __name__ == "__main__":
    args = trinity_tools.get_skill_args()
    cur_map = {k: Decimal(str(v)) for k, v in args.get("current_weights", {}).items()}
    tgt_map = {k: Decimal(str(v)) for k, v in args.get("target_weights", {}).items()}
    tol = Decimal(str(args.get("tolerance_pct", "5.0")))
    print(json.dumps(audit_rebalance_drift(cur_map, tgt_map, tol), indent=2))
