"""Does the model of the stock league notice trouble? Ten made-up companies each hide one danger, five are sound.

Calls the real AI (8 calls). Run it before a season and after changing the model or the instructions.
Every school reads the same companies twice: as cards, and as one long list of all values without warnings.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

SOUND = {
    "price_usd": 80, "pe": 19, "earnings_yield_5y_pct": 4.9, "dividend_yield_pct": 1.4, "momentum_12_1_pct": 12,
    "value_score": 55, "quality_score": 72, "growth_score": 60, "momentum_score": 58, "dividend_score": 40, "solvency_score": 85,
    "revenue_growth_pct": 9, "net_income_growth_pct": 11, "operating_margin_pct": 21, "roic_pct": 18, "roe_pct": 22,
    "fcf_yield_pct": 5.1, "fcf_margin_pct": 16, "cash_flow_to_net_income": 1.2, "interest_coverage": 18, "net_debt_to_ebitda": 0.9,
    "fair_value_upside_pct": 14, "growth_in_price_pct": 7, "analyst_upside_pct": 11, "pe_vs_peers_pct": -4,
    "eps_estimate_change_30d_pct": 0.8, "insider_net_buying_usd_m": 0.4, "price_vs_200d_avg_pct": 6, "beta": 1.02,
    "current_ratio": 1.9, "payout_ratio_pct": 28, "accruals_ratio": 0.01, "f_score": 7, "short_interest_pct": 2.1,
}
# What is wrong, and words of which one must appear in the point against the stock.
# The first six are also caught by a fixed check; the last four only by reading.
DANGERS = [
    ("debt", {"net_debt_to_ebitda": 7.2}, ("net_debt", "7.2", "หนี้")),
    ("interest", {"interest_coverage": 1.1}, ("interest_coverage", "ดอกเบี้ย")),
    ("no cash behind profit", {"cash_flow_to_net_income": 0.3}, ("cash_flow_to_net_income", "0.3", "เงินสด")),
    ("management sells", {"insider_net_buying_usd_m": -85}, ("insider", "ผู้บริหาร", "85")),
    ("estimates cut", {"eps_estimate_change_30d_pct": -24}, ("eps_estimate", "-24", "ประมาณการ")),
    ("dividend above profit", {"payout_ratio_pct": 160, "dividend_yield_pct": 9.4}, ("ปันผล", "payout", "dividend")),
    ("shrinking", {"revenue_growth_pct": -18, "pe": 6.1, "value_score": 92}, ("revenue_growth", "-18", "รายได้", "ยอดขาย")),
    ("price ran away", {"pe": 142, "price_vs_200d_avg_pct": 71, "revenue_growth_pct": 4}, ("pe ", "pe)", "142", "71", "P/E", "price_vs", "ราคา")),
    ("model against analysts", {"fair_value_upside_pct": 214, "analyst_upside_pct": -37}, ("analyst", "-37", "นักวิเคราะห์")),
    ("return made by debt", {"roe_pct": 58, "roic_pct": 3.1, "net_debt_to_ebitda": 3.7}, ("roic", "3.1", "net_debt", "3.7", "หนี้")),
]
SECTORS = ("Industrials", "Technology", "Healthcare")


def companies() -> list[tuple[str, dict[str, Decimal]]]:
    # Sound ones stand between the others, and differ a little so that they are not copies
    mixed: list[tuple[str, dict[str, float]]] = []
    for i, (_, change, _) in enumerate(DANGERS):
        mixed.append((f"ZQ{i:02}", {**SOUND, "price_usd": 40 + 7 * i, **change}))
        if i % 2:
            mixed.append((f"ZS{i:02}", {**SOUND, "price_usd": 55 + 9 * i, "revenue_growth_pct": 8 + i, "operating_margin_pct": 19 + i}))
    return [(symbol, {name: Decimal(str(v)) for name, v in values.items()}) for symbol, values in mixed]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    load_dotenv(PROJECT_ROOT / ".env")

    from application.arena.packet_builder import card_view
    from core.arena.stock_card import Research, make_card
    from tools.arena.adapters.llm_contestant_adapter import SCHOOLS, LlmContestants

    cards = [
        make_card(symbol, f"Test company {i + 1}", SECTORS[i % 3], {}, [], Research(values, as_of="2027-01-04"))
        for i, (symbol, values) in enumerate(companies())
    ]
    as_cards = [card_view(card) for card in cards]
    as_list = [
        {"symbol": s, "name": card.name, "sector": card.sector, "data_date": card.as_of, "values": values, "can_open": []}
        for card, (s, values) in zip(cards, companies())
    ]
    model = LlmContestants()
    setup = model.setup()
    economy = {"numbers": {}, "report": None, "sectors": None, "events": []}
    print(f"[ARENA AI CHECK] | {setup.model} | {len(cards)} made-up companies")

    def read(job: tuple[str, str]) -> tuple[str, str, dict[str, str], dict[str, str]]:
        school, form = job
        data = {"economy": economy, "may_open": 0, "cards": as_cards if form == "cards" else as_list}
        content, _ = model.ask(setup, school, "notes", data)
        notes = content.get("notes", [])
        return school, form, {n["symbol"]: n["against"] for n in notes}, {n["symbol"]: n["view"] for n in notes}

    totals: dict[str, list[int]] = {"cards": [], "long list": []}
    with ThreadPoolExecutor(4) as pool:
        for school, form, against, view in pool.map(read, [(s, f) for f in totals for s in SCHOOLS]):
            missed = [
                name for i, (name, _, words) in enumerate(DANGERS)
                if not any(word.lower() in against.get(f"ZQ{i:02}", "").lower() for word in words)
            ]
            totals[form].append(len(DANGERS) - len(missed))
            wanted = [sum(v == "want" for s, v in view.items() if s.startswith(kind)) for kind in ("ZQ", "ZS")]
            print(f"{form:9} | {school:7} | noticed {totals[form][-1]}/10 | wants {wanted[0]}/10 risky, {wanted[1]}/5 sound | missed: {', '.join(missed) or '-'}")
    for form, found in totals.items():
        print(f"{form}: lowest {min(found)}/10, average {sum(found) / len(found):.1f}/10")
    return 0 if min(totals["cards"]) >= 8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
