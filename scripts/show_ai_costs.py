"""Print what the AI cost in a month: `python scripts/show_ai_costs.py [2027-01]`. Asks no AI."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.ai_usage.prices import CHECKED_ON  # noqa: E402
from core.ai_usage.recorder import BANGKOK  # noqa: E402
from core.ai_usage.summary import MonthCosts, Total  # noqa: E402
from tools.telemetry.ai_costs import AiCostLog  # noqa: E402


def _line(total: Total) -> str:
    unknown = f" | ไม่รู้ราคา {total.unpriced_calls} ครั้ง" if total.unpriced_calls else ""
    return f"  ${total.cost:.4f} | {total.calls} ครั้ง | เข้า {total.tokens_in:,} ออก {total.tokens_out:,} | {total.name}{unknown}"


def as_text(costs: MonthCosts) -> str:
    total = costs.total
    if not total.calls and not costs.unreadable_lines:
        return f"{costs.month}: ยังไม่มีบันทึกการใช้ AI"
    rows = [
        f"{costs.month}: ราว ${total.cost:.2f} | ใช้จริง ${total.real:.2f} | ทดลอง ${total.trial:.2f} | {total.calls} ครั้ง",
        f"ราคาตรวจล่าสุด {CHECKED_ON.isoformat()} เป็นยอดประมาณ ไม่ใช่บิล",
    ]
    if total.unpriced_calls:
        rows.append(f"ไม่รู้ราคาหรือจำนวน token {total.unpriced_calls} ครั้ง ไม่อยู่ในยอดเงิน")
    if costs.unreadable_lines:
        rows.append(f"อ่านบันทึกไม่ได้ {costs.unreadable_lines} บรรทัด")
    for title, totals in (("ตามงาน", costs.by_task), ("ตามรุ่น", costs.by_model), ("ตามวัน", costs.by_day)):
        rows += [title, *map(_line, totals)]
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("month", nargs="?", default=datetime.now(BANGKOK).strftime("%Y-%m"))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        print(as_text(AiCostLog().read(parser.parse_args().month)))
    except ValueError:
        print("ใส่เดือนแบบ 2027-01")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
