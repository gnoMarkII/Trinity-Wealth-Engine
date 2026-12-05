"""Seed test data ลง Obsidian vault — deterministic, ไม่ต้อง network/LLM

ใช้:
    uv run python scripts/seed_test_data.py

ผลลัพธ์:
    - Portfolio_Holdings.md: dual-currency holdings (TH + US), realistic prices
    - Trading_Journal.md: 6+ entries (mix recent + เก่า)
    - Watchlist.md: 3 ตัว
    - Performance_Log.csv: 5 snapshots ข้ามวัน (สำหรับ read_performance_history)

ลบไฟล์เดิมก่อนเริ่ม (ตามที่ user สั่ง overwrite). ถ้าต้องการ restore ใช้ .bak
"""
import csv
import io
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Script อยู่ใน scripts/ — เพิ่ม project root เข้า path ก่อน import tools.*
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tools._atomic_io import _atomic_write_to
from tools.portfolio import get_default_service
from tools.portfolio.adapters.markdown.paths import (
    _PERFORMANCE_LOG_HEADER,
    get_journal_filepath,
    get_performance_filepath,
    get_portfolio_filepath,
    get_watchlist_filepath,
)
from tools.portfolio.domain.calculations import recalc_all
from tools.portfolio.domain.ledger_change import LedgerChange


def reset_files(portfolio_id: str = "default") -> None:
    for p in [
        get_portfolio_filepath(portfolio_id),
        get_watchlist_filepath(portfolio_id),
        get_journal_filepath(portfolio_id),
        get_performance_filepath(portfolio_id),
    ]:
        if p.exists():
            p.unlink()
            print(f"  removed {p}")


def set_current_price(symbol: str, price: float, currency: str, portfolio_id: str = "default") -> None:
    """บังคับ current_price เพื่อจำลอง market move หลัง buy → unrealized P/L มีค่า"""
    svc = get_default_service()
    with svc.repo.unit_of_work(portfolio_id) as uow:
        state = uow.load_state()
        h = next(h for h in state.holdings if h.symbol == symbol)
        if currency == "USD":
            h.current_price_usd = price
        else:
            h.current_price_thb = price
        recalc_all(state)
        uow.commit(state, LedgerChange(kind="unchanged"))


def seed_holdings(portfolio_id: str = "default") -> None:
    """Initial capital, FX, buys, sells, income"""
    svc = get_default_service()
    print("\n[1] Cash deposits")
    print(" ", svc.manage_cash_flow(5_000_000.0, "deposit", "THB", portfolio_id=portfolio_id))
    print(" ", svc.manage_cash_flow(20_000.0, "deposit", "USD", portfolio_id=portfolio_id))

    print("\n[2] FX rate manual update (skip yfinance for deterministic seed)")
    print(" ", svc.update_fx_rate(35.80, portfolio_id=portfolio_id))

    print("\n[3] Buy US stocks (debit CASH_USD)")
    for sym, qty, price in [
        ("AAPL", 30, 180.0),
        ("MSFT", 15, 400.0),
        ("GOOGL", 10, 150.0),
    ]:
        print(" ", svc.execute_trade(sym, "Stock", "buy", qty, price, "USD", portfolio_id=portfolio_id))

    print("\n[4] Buy TH stocks (debit CASH_THB)")
    for sym, qty, price in [
        ("PTT", 3000, 35.0),
        ("KBANK", 1000, 140.0),
        ("AOT", 2000, 55.0),
        ("CPALL", 1500, 55.0),
        ("ADVANC", 300, 200.0),
    ]:
        print(" ", svc.execute_trade(sym, "Stock", "buy", qty, price, "THB", portfolio_id=portfolio_id))

    print("\n[5] Simulate market moves (manual current_price)")
    moves_usd = {"AAPL": 220.0, "MSFT": 460.0, "GOOGL": 195.0}
    moves_thb = {"PTT": 38.5, "KBANK": 155.0, "AOT": 48.0, "CPALL": 52.0, "ADVANC": 245.0}
    for sym, price in moves_usd.items():
        set_current_price(sym, price, "USD", portfolio_id=portfolio_id)
    for sym, price in moves_thb.items():
        set_current_price(sym, price, "THB", portfolio_id=portfolio_id)
    print(f"  updated prices: {len(moves_usd)} USD + {len(moves_thb)} THB")

    print("\n[6] Partial sell (realize profit on PTT)")
    print(" ", svc.execute_trade("PTT", "Stock", "sell", 500, 38.5, "THB", portfolio_id=portfolio_id))

    print("\n[7] Edit correction (simulate bonus share)")
    print(" ", svc.edit_holding(
        "ADVANC",
        units=315.0,
        avg_cost=None,
        accumulated_dividend_thb=None,
        asset_type=None,
        reason="ADVANC bonus share 5% — adjusted units 300 → 315",
        portfolio_id=portfolio_id,
    ))

    print("\n[8] Passive income")
    print(" ", svc.record_income("Interest", 8_500.0, None, portfolio_id=portfolio_id))
    print(" ", svc.record_income("Rental", 22_000.0, None, portfolio_id=portfolio_id))


def seed_watchlist(portfolio_id: str = "default") -> None:
    svc = get_default_service()
    print("\n[9] Watchlist (3 items)")
    for item in [
        {"symbol": "NVDA", "asset_type": "Stock", "target_price": 130.0,
         "notes": "wait for AI hype correction"},
        {"symbol": "TSLA", "asset_type": "Stock", "target_price": 180.0,
         "notes": "support level + delivery beat"},
        {"symbol": "DELTA", "asset_type": "Stock", "target_price": 95.0,
         "notes": "อิเล็กทรอนิกส์ไทย — รอ pullback"},
    ]:
        print(" ", svc.add_to_watchlist(portfolio_id=portfolio_id, **item))


def seed_journal(portfolio_id: str = "default") -> None:
    """Seed recent journal entries via PortfolioService + historical timestamped entries atomically."""
    svc = get_default_service()
    print("\n[10] Trading journal entries (recent + historical)")

    recent = [
        "**[BUY AAPL]** เข้าซื้อ AAPL เพราะ Q4 earnings เกินคาด + iPhone cycle ใหม่. ตั้ง stop-loss ที่ $165",
        "**[BUY GOOGL]** Cloud growth + AI search dominance. เข้าตอน P/E ต่ำกว่า peers",
        "**[SELL PTT partial]** ขายบางส่วนหลังราคาแตะ ฿38.5 — lock profit + รอ pullback ซื้อกลับ",
        "**[OBSERVATION]** ตลาด US ใกล้ ATH — เพิ่ม cash position สำรอง 20% เผื่อ correction",
    ]
    for entry in recent:
        res = svc.append_trading_journal(entry, portfolio_id=portfolio_id)
        print(f"  recent {res}")

    journal_path = get_journal_filepath(portfolio_id)
    existing_text = journal_path.read_text(encoding="utf-8") if journal_path.exists() else ""
    today = datetime.now()
    historical = [
        (today - timedelta(days=60),
         "**[ANALYSIS]** ดู KBANK งบ Q3 — NIM ขยายดี แต่ NPL เริ่มขึ้น. ระวังครึ่งหลังปีหน้า"),
        (today - timedelta(days=120),
         "**[MISTAKE]** เข้า NVDA แพงไป $750 ก่อนหุ้นปรับ — บทเรียน: ห้าม FOMO ตามกระแส AI"),
    ]
    chunks = [existing_text]
    for dt, entry in historical:
        ts_str = dt.strftime("%Y-%m-%d %H:%M:%S")
        chunks.append(f"\n## [{ts_str}]\n\n{entry}\n")
        print(f"  historical [{ts_str}]")
    _atomic_write_to(journal_path, "".join(chunks))


def seed_performance_log(portfolio_id: str = "default") -> None:
    """เขียน Performance_Log.csv 5 rows ย้อนหลังแบบ atomic — สำหรับ read_performance_history"""
    print("\n[11] Performance log snapshots (5 days)")
    perf_path = get_performance_filepath(portfolio_id)
    today = datetime.now()
    rows = []
    base_nav = 6_200_000.0
    for offset_days, nav, cash in [
        (4, base_nav, 1_200_000),
        (3, base_nav + 60_000, 1_180_000),
        (2, base_nav + 110_000, 1_180_000),  # peak
        (1, base_nav + 50_000, 1_180_000),   # drawdown -0.95% from peak
        (0, base_nav + 90_000, 1_180_000),
    ]:
        date_str = (today - timedelta(days=offset_days)).strftime("%Y-%m-%d")
        unrealized = nav - 6_000_000
        row_dict = {col: "" for col in _PERFORMANCE_LOG_HEADER}
        row_dict.update({
            "Date": date_str,
            "Total_NAV": f"{nav:.2f}",
            "Total_NAV_THB": f"{nav:.2f}",
            "Economic_NAV_THB": f"{nav:.2f}",
            "Total_Cost": f"{nav - unrealized:.2f}",
            "Unrealized_PnL": f"{unrealized:.2f}",
            "Cash_Balance": f"{cash:.2f}",
            "Revision": "1",
        })
        rows.append([row_dict[col] for col in _PERFORMANCE_LOG_HEADER])

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(_PERFORMANCE_LOG_HEADER)
    writer.writerows(rows)
    _atomic_write_to(perf_path, buf.getvalue())
    print(f"  wrote {len(rows)} snapshots → {perf_path}")


def main():
    print("=" * 60)
    print("Seeding test data — overwrite existing portfolio/journal/watchlist/perf log")
    print("=" * 60)

    print("\n[0] Reset existing files (use .bak ที่ backup ไว้แล้ว ถ้าต้อง restore)")
    reset_files()

    seed_holdings()
    seed_watchlist()
    seed_journal()
    seed_performance_log()

    print("\n" + "=" * 60)
    print("Seed complete. ลองรัน Web UI หรือ main.py แล้วถาม Trinity AI Advisor (Hermes) เช่น:")
    print("  - ดูสถานะพอร์ต")
    print("  - หุ้นนอก vs ไทย กี่ %")
    print("  - drawdown สูงสุดเดือนนี้")
    print("  - ดู watchlist")
    print("  - ทำไมขาย PTT")


if __name__ == "__main__":
    main()
