"""Deterministic Decimal DCF sensitivity grid generator for custom_dcf_sensitivity skill."""
from decimal import Decimal, ROUND_HALF_UP
import json
import trinity_tools


def compute_dcf_grid(
    fcf_series: list[Decimal],
    wacc_rates: list[Decimal],
    terminal_growth_rates: list[Decimal],
    net_debt: Decimal,
    shares_outstanding: Decimal,
) -> dict[str, dict[str, str]]:
    grid: dict[str, dict[str, str]] = {}
    n_years = len(fcf_series)
    last_fcf = fcf_series[-1]

    for wacc in wacc_rates:
        row: dict[str, str] = {}
        pv_fcfs = sum(
            fcf / ((Decimal("1") + wacc) ** idx)
            for idx, fcf in enumerate(fcf_series, start=1)
        )
        for tgr in terminal_growth_rates:
            if wacc <= tgr:
                row[f"{tgr * 100:.2f}%"] = "N/A"
                continue
            terminal_val = (last_fcf * (Decimal("1") + tgr)) / (wacc - tgr)
            pv_terminal = terminal_val / ((Decimal("1") + wacc) ** n_years)
            ev = pv_fcfs + pv_terminal
            equity_val = ev - net_debt
            per_share = (equity_val / shares_outstanding).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            row[f"{tgr * 100:.2f}%"] = str(per_share)
        grid[f"{wacc * 100:.2f}%"] = row
    return grid


if __name__ == "__main__":
    args = trinity_tools.get_skill_args()
    fcfs = [Decimal(str(x)) for x in args.get("fcfs", ["100", "115", "132", "150", "170"])]
    waccs = [Decimal(str(x)) for x in args.get("waccs", ["0.085", "0.095", "0.105"])]
    tgrs = [Decimal(str(x)) for x in args.get("tgrs", ["0.020", "0.025", "0.030"])]
    net_debt = Decimal(str(args.get("net_debt", "0")))
    shares = Decimal(str(args.get("shares", "10")))
    print(json.dumps(compute_dcf_grid(fcfs, waccs, tgrs, net_debt, shares), indent=2))
