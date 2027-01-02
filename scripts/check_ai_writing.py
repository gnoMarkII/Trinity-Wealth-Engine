"""Checks what the AI is given and what it wrote about every saved stock, without calling the AI or changing a file.

Run it after a change to the figures, the prompt or the checks, before any AI is paid for:
    .venv\\Scripts\\python scripts/check_ai_writing.py [TICKER ...]
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from application.equity.refresh_workflow import sanitize_quant_payload_for_llm  # noqa: E402
from core.equity_analytics.ai_figures import impossible_figures  # noqa: E402
from core.equity_analytics.narrative_check import find_remarks  # noqa: E402
from schemas.micro_quant_schemas import EquityNarrativeOutput, QuantSignals  # noqa: E402
from validators.equity_verifier import EquityVerificationResult  # noqa: E402

SAVED = Path("memories/.system/sidecars")


def problems_of(saved: dict[str, Any], cyclical: Any = None) -> Iterator[str]:
    """What is wrong in the figures, then in the text, of one saved analysis."""
    signals = QuantSignals.model_validate(saved["quant_signals"])
    for name in impossible_figures(signals.model_dump()):
        yield f"ข้อมูล: {name} เป็นไปไม่ได้"
    if saved.get("narrative_status") != "available":
        return
    sent = sanitize_quant_payload_for_llm(signals)
    sent.update({key: saved[key] for key in ("thesis_delta", "portfolio_context") if saved.get(key)})
    if cyclical:
        sent["cyclical_business"] = dict(cyclical)
    text = EquityNarrativeOutput(narrative_analysis=saved["narrative_analysis"], base_case_summary=saved["base_case_summary"])
    checked = EquityVerificationResult.from_narrative(text, sent, json.dumps(sent, ensure_ascii=False))
    for issue in checked.issues:
        yield f"{'ขัดกับตัวเลข' if issue in checked.blocking_issues else 'ควรเขียนใหม่'}: {issue}"
    for note in find_remarks(f"{text.narrative_analysis}\n{text.base_case_summary}", sent):
        yield f"หมายเหตุ: {note}"


def main(tickers: list[str]) -> int:
    from dotenv import load_dotenv

    from api.dependencies import get_margin_cycle_service

    load_dotenv(".env")  # the accounts of the SEC tell which stocks are cyclical
    found = looked_at = 0
    for path in sorted(SAVED.glob("*/* latest.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if tickers and saved["ticker"] not in tickers:
            continue
        looked_at += 1
        for problem in problems_of(saved, get_margin_cycle_service().for_the_text(saved["ticker"])):
            found += not problem.startswith("หมายเหตุ")
            print(f"{saved['ticker']} | {problem[:220]}")
    print(f"[CHECK AI WRITING] | {looked_at} stocks, {found} problems | no AI called")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main([ticker.upper() for ticker in sys.argv[1:]]))
