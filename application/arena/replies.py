"""Everybody who holds a stock another school spoke against has to answer that before deciding."""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from core.arena.models import Pick
from core.arena.stock_card import wrong_citations, wrong_numbers


def objections_to(draft: Sequence[Pick], others: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Comments of others against stocks of the draft."""
    held = {p.symbol for p in draft}
    return [
        {"symbol": c["symbol"], "school": c["school"], "text": c["text"], "cites": c["cites"]}
        for c in others if c["stance"] == "against" and c["symbol"] in held
    ]


def wrong_replies(
    content: Mapping[str, Any], asked: Sequence[Mapping[str, Any]], draft: Sequence[Pick],
    known: Callable[[str], Mapping[str, Decimal]],
) -> List[str]:
    """What is wrong with the replies. Staying with a stock is always allowed, saying "you are right" and keeping it is not."""
    given: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for reply in content["replies"]:
        given.setdefault((reply["symbol"], reply["school"]), []).append(reply)
    wanted = [(a["symbol"], a["school"]) for a in asked]
    before = {p.symbol: p.weight * 100 for p in draft}
    after = before if content["keep_draft"] else {p["symbol"]: p["weight_pct"] for p in content["picks"]}
    problems = []
    if [len(given.get(key, [])) for key in wanted] != [1] * len(wanted):
        problems.append(f"replies must answer each of must_answer once: {', '.join(f'{school} on {symbol}' for symbol, school in wanted)}")
    for objection in asked:
        symbol = objection["symbol"]
        weights = {"weight.draft": before[symbol], "weight.now": after.get(symbol, Decimal(0))}
        # Numbers of the objection were checked when it was made.
        numbers = {**{c["name"]: Decimal(c["value"]) for c in objection["cites"]}, **known(symbol)}
        for reply in given.get((symbol, objection["school"]), []):
            if not reply["text"].strip():
                problems.append(f"{symbol}: no reason")
            cites = [(c["name"], Decimal(c["value"])) for c in reply["cites"]]
            problems += [
                f"{symbol}: {p}" for p in (
                    *wrong_citations(cites, numbers, 1), *wrong_numbers(reply["text"], {**numbers, **weights}, objection["text"])
                )
            ]
            if reply["convinced"] and weights["weight.now"] >= before[symbol]:
                problems.append(f"{symbol}: convinced by {objection['school']}, so it must weigh less than the {before[symbol].normalize():f}% of the draft")
    return problems


def convinced(content: Mapping[str, Any]) -> set[str]:
    return {r["symbol"] for r in content["replies"] if r["convinced"]}
