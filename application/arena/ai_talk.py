"""Reads back what the AI contestants said while choosing."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from application.arena.ai_round import read_picks
from application.arena.ports import AiAnswer, ArenaStorePort, Decision, Round, Season
from core.arena.debate import overlap
from core.arena.models import Contestant, Pick, Stock


def accepted(answers: Sequence[AiAnswer]) -> Dict[str, Dict[str, AiAnswer]]:
    found: Dict[str, Dict[str, AiAnswer]] = {}
    for answer in answers:
        if answer.status == "ok":
            found.setdefault(answer.contestant_id, {})[answer.step] = answer
    return found


def deciding(mine: Mapping[str, AiAnswer]) -> Optional[AiAnswer]:
    """The answer the portfolio came from."""
    final = mine.get("final")
    return final if final and not final.content["keep_draft"] else mine.get("draft")


def cited_values(store: ArenaStorePort, season: Season, rounds: Sequence[Round], contestant_id: str) -> Dict[str, List[Any]]:
    """The checked values behind the latest reason for each stock."""
    found: Dict[str, List[Any]] = {}
    for opened in rounds:
        used = deciding(accepted(store.answers(season.id, opened.fill_on)).get(contestant_id, {}))
        for pick in used.content["picks"] if used else ():
            found[pick["symbol"]] = pick["cites"]
    return found


def favourites(store: ArenaStorePort, season: Season, opened: Round) -> Dict[str, str]:
    """The stock each AI believed in most when it decided."""
    found = {}
    for name, mine in accepted(store.answers(season.id, opened.fill_on)).items():
        if used := deciding(mine):
            found[name] = used.content["favourite"]
    return found


def objections(store: ArenaStorePort, season: Season, opened: Round, decisions: Sequence[Decision]) -> List[Tuple[str, str]]:
    """Who kept at least as much of a stock as in the draft although somebody else spoke against it."""
    said = accepted(store.answers(season.id, opened.fill_on))
    against = {
        (other, x["symbol"]) for other, steps in said.items() if "comment" in steps
        for x in steps["comment"].content["comments"] if x["stance"] == "against"
    }
    found = []
    for d in decisions:
        draft = said.get(d.contestant_id, {}).get("draft")
        if d.round_number != opened.number or d.status != "debated" or draft is None:
            continue
        wanted = {p.symbol: p.weight for p in read_picks(draft.content)}
        found += [
            (d.contestant_id, p.symbol) for p in d.picks
            if p.weight >= wanted.get(p.symbol, Decimal(2)) and any(s == p.symbol and o != d.contestant_id for o, s in against)
        ]
    return found


def _moves(before: Sequence[Pick], after: Sequence[Pick]) -> List[Dict[str, Any]]:
    old, new = ({p.symbol: p.weight * 100 for p in book} for book in (before, after))
    return [
        {"symbol": s, "from_pct": old.get(s, Decimal(0)), "to_pct": new.get(s, Decimal(0))}
        for s in sorted(old.keys() | new.keys()) if old.get(s) != new.get(s)
    ]


def round_talk(
    store: ArenaStorePort, season: Season, opened: Round, contestants: Sequence[Contestant],
    decisions: Sequence[Decision], stocks: Mapping[str, Stock],
) -> Dict[str, Any]:
    said = accepted(store.answers(season.id, opened.fill_on))
    chosen = {d.contestant_id: d for d in decisions if d.round_number == opened.number}
    school = {c.recipe: c.id for c in contestants if c.kind == "ai"}
    players = []
    drafts, finals = [], []
    for c in contestants:
        if c.kind != "ai" or c.id not in chosen:
            continue
        mine, decision = said.get(c.id, {}), chosen[c.id]
        draft = mine.get("draft")
        before = read_picks(draft.content) if draft else ()
        if draft:
            drafts.append(before)
            finals.append(decision.picks)
        debated = decision.status == "debated"
        final = mine["final"].content if debated else None
        # They also name themselves now and then; only what somebody else really said counts here.
        heard = {
            (other, x["symbol"]) for other, steps in said.items() if other != c.id and "comment" in steps
            for x in steps["comment"].content["comments"]
        }
        players.append({
            "id": c.id,
            "name": c.name,
            "status": decision.status,
            "model": draft.model if draft else None,
            "favourite": draft.content["favourite"] if draft else None,
            "tease": draft.content["tease"] if draft else None,
            "comments": [
                {k: said_[k] for k in ("symbol", "stance", "text", "cites")} for said_ in mine["comment"].content["comments"]
            ] if "comment" in mine else [],
            "replies": [
                {"contestant": school[r["school"]], **{k: r[k] for k in ("symbol", "convinced", "text", "cites")}}
                for r in final.get("replies", []) if (school.get(r["school"]), r["symbol"]) in heard
            ] if final else [],
            "moves": _moves(before, decision.picks) if debated else [],
            "because": [
                {"symbol": x["symbol"], "contestant": school[x["school"]], "why": x["why"]}
                for x in final["changes"] if (school.get(x["school"]), x["symbol"]) in heard
            ] if final and not final["keep_draft"] else [],
        })
    debated_stocks = dict.fromkeys(x["symbol"] for p in players for x in p["comments"])
    before_pct, after_pct = overlap(drafts), overlap(finals)
    economy = (store.preparation(season.id, opened.fill_on).get("start") or {}).get("macro") or {}
    return {
        "number": opened.number,
        "month": opened.month,
        "stocks": [{"symbol": s, "name": stocks[s].name if s in stocks else s} for s in debated_stocks],
        "players": players,
        "overlap_before_pct": before_pct,
        "overlap_after_pct": after_pct,
        "too_alike": (before_pct or 0) > season.rules.alike_before or (after_pct or 0) > season.rules.alike_after,
        "economy_report_on": _day((economy.get("report") or {}).get("date")),
    }


def _day(text: Optional[str]) -> Optional[date]:
    return date.fromisoformat(text) if text else None
