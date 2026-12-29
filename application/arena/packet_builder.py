"""What the AI contestants are shown. Everything is JSON, so numbers reach them exactly as checked later."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import logging
import random
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from core.arena.models import Rules
from core.arena.stock_card import NO_DATA, SHORT_VALUES, Card, shown
from core.equity_analytics.canary_guard import scan_untrusted_text

log = logging.getLogger(__name__)

# Series of the macro report by the start of their id, the name shown, and the days after which one is too old.
# Monthly figures come out weeks after the month they are dated by, quarterly ones months after.
MACRO_SERIES = {
    "obs_country_macro_snapshot_fedfunds": ("fed_funds_rate_pct", 75),
    "obs_country_macro_snapshot_cpiaucsl": ("cpi_yoy_pct", 75),
    "obs_country_macro_snapshot_pcepilfe": ("core_pce_yoy_pct", 105),
    "obs_country_macro_snapshot_ppiaco": ("producer_prices_yoy_pct", 75),
    "obs_country_macro_snapshot_unrate": ("unemployment_pct", 75),
    "obs_country_macro_snapshot_icsa": ("jobless_claims_weekly", 21),
    "obs_country_macro_snapshot_gdpc1": ("real_gdp_yoy_pct", 220),
    "obs_country_macro_snapshot_rsafs": ("retail_sales_yoy_pct", 75),
    "obs_country_macro_snapshot_umcsent": ("consumer_sentiment", 75),
    "obs_country_macro_snapshot_dgs2": ("treasury_2y_pct", 10),
    "obs_global_macro_snapshot_tnx": ("treasury_10y_pct", 10),
    "obs_country_macro_snapshot_t10y2y": ("treasury_10y_minus_2y_pts", 10),
    "obs_country_macro_snapshot_dfii10": ("real_yield_10y_pct", 10),
    "obs_country_macro_snapshot_bamlh0a0hym2": ("high_yield_spread_pts", 10),
    "obs_global_macro_snapshot_vix": ("vix", 10),
    "obs_global_macro_snapshot_dx_y_nyb": ("dollar_index", 10),
    "obs_global_macro_snapshot_cl_f": ("oil_wti_usd", 10),
    "obs_global_macro_snapshot_gc_f": ("gold_usd_oz", 10),
}
# The funds of Sector Rotation and the names the stock list uses.
SECTOR_OF_FUND = {
    "XLK": "Technology", "XLC": "Communication Services", "XLY": "Consumer Cyclical", "XLF": "Financial Services",
    "XLI": "Industrials", "XLB": "Basic Materials", "XLE": "Energy", "XLV": "Healthcare",
    "XLP": "Consumer Defensive", "XLU": "Utilities", "XLRE": "Real Estate",
}
EVENTS_AHEAD = 35  # days: the round and a little more


# The report writes the unit behind the number. Another unit, such as thousands, would change what the number means.
_WITH_UNIT = re.compile(r"([+-]?[\d,]*\.?\d+(?:e[+-]?\d+)?)\s*(?:%(?: YoY| pts)?|persons|Index)?", re.IGNORECASE)


def _number(value: Any) -> Optional[Decimal]:
    match = _WITH_UNIT.fullmatch(str(value).strip())
    return shown(Decimal(match[1].replace(",", ""))) if match else None


def _percent(shares: Mapping[str, Any]) -> Dict[str, Decimal]:
    """The report writes its chances as parts of one, sometimes as percent."""
    found = {name: number for name, value in shares.items() if (number := _number(value)) is not None}
    return {name: value * 100 for name, value in found.items()} if sum(found.values()) <= Decimal("1.5") else found


def _day(value: Any) -> Optional[date]:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()
    except ValueError:
        return None


def macro_view(
    report: Optional[Mapping[str, Any]],
    rotation: Optional[Mapping[str, Any]],
    calendar: Optional[Mapping[str, Any]],
    today: date,
    max_age: int,
) -> Dict[str, Any]:
    """The economy as everybody sees it. No advice on how to split money, and nothing about Thailand."""
    view: Dict[str, Any] = {"numbers": {}, "report": None, "sectors": None, "events": []}
    if report:
        for key, item in report.get("observable_registry", {}).items():
            name, oldest = next((v for prefix, v in MACRO_SERIES.items() if key.startswith(prefix + "_") or key == prefix), (None, 0))
            seen, value = _day(item.get("observed_at")), _number(item.get("value"))
            if name and value is None:
                log.warning("[ARENA PACKET] | %s could not be read", name)
            if name and value is not None and seen and item.get("is_valid") and (today - seen).days <= oldest:
                view["numbers"][name] = {"value": value, "date": seen.isoformat()}
        written = _day(report.get("evaluated_at"))
        if written and 0 <= (today - written).days <= max_age:
            risks = [str(r.get("tail_risk", "")) for r in report.get("risk_scenarios", [])]
            view["report"] = {
                "date": written.isoformat(),
                "regime_probabilities_pct": _percent(report.get("regime_probabilities") or {}),
                "main_risks": [r for r in risks if r and scan_untrusted_text(r).is_safe],
            }
    snapshot = (rotation or {}).get("snapshot")
    if snapshot:
        view["sectors"] = {
            "date": str(snapshot["as_of_date"]),
            "against_sp500": [
                {
                    "sector": SECTOR_OF_FUND[row["ticker"]],
                    "stage": row.get("quadrant"),
                    "excess_1m_pts": _number((row.get("returns_pct") or {}).get("1M_excess_pp")),
                    "excess_3m_pts": _number((row.get("returns_pct") or {}).get("3M_excess_pp")),
                }
                for row in snapshot["rows"]
                if row["ticker"] in SECTOR_OF_FUND and row.get("status") == "available"
            ],
        }
    for event in (calendar or {}).get("events", []):
        when = _day(event.get("event_date"))
        if event.get("country") == "US" and when and 0 <= (when - today).days <= EVENTS_AHEAD:
            view["events"].append({"date": when.isoformat(), "event": event["title"], "importance": event.get("importance")})
    return view


def shuffled(symbols: Iterable[str], seed: int) -> List[str]:
    """One order for everybody, so that no stock gains from standing first."""
    order = sorted(symbols)
    random.Random(seed).shuffle(order)
    return order


def pool_table(order: Sequence[str], rows: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    columns = list(dict.fromkeys(name for s in order for name in rows[s]["values"]))
    return {
        "columns": ["symbol", "sector", *columns, "flags", "next_earnings"],
        "rows": [
            [s, rows[s]["sector"], *(rows[s]["values"].get(c) for c in columns), rows[s]["flags"], rows[s]["next_earnings"]]
            for s in order
        ],
    }


def card_groups(cards: Sequence[Card], count: int, turn: int) -> List[List[Card]]:
    """Whole sectors, in groups of about the same size. Which group is read first changes every round."""
    sectors: Dict[str, List[Card]] = {}
    for card in cards:
        sectors.setdefault(card.sector, []).append(card)
    groups: List[List[Card]] = [[] for _ in range(count)]
    for _, members in sorted(sectors.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        min(groups, key=len).extend(members)
    groups = [g for g in groups if g]
    turn %= max(1, len(groups))
    return groups[turn:] + groups[:turn]


def topic_shares(topics: int, groups: int) -> List[int]:
    return [topics // groups + (i < topics % groups) for i in range(groups)]


def card_view(card: Card, with_headlines: bool = True) -> Dict[str, Any]:
    view = {
        "symbol": card.symbol, "name": card.name, "sector": card.sector, "industry": card.industry or NO_DATA,
        "business": card.business or NO_DATA,
        "revenue_parts": {"year_until": card.revenue_year, **card.revenue_parts} if card.revenue_parts else NO_DATA, "data_date": card.as_of,
        "values": dict(card.values), "warnings": list(card.warnings), "can_open": list(card.topics),
        "next_earnings": card.next_earnings or NO_DATA,
    }
    if with_headlines:
        view["headlines"] = NO_DATA if card.headlines is None else [dict(h) for h in card.headlines]
    return view


def short_table(cards: Sequence[Card]) -> Dict[str, Any]:
    return {
        "columns": ["symbol", "sector", *SHORT_VALUES, "warnings", "next_earnings"],
        "rows": [[c.symbol, c.sector, *(c.values[v] for v in SHORT_VALUES), len(c.warnings), c.next_earnings or NO_DATA] for c in cards],
    }


def rules_view(rules: Rules) -> Dict[str, Any]:
    return {
        "stocks": f"{rules.min_picks}-{rules.max_picks}",
        "most_in_one_stock_pct": rules.max_weight * 100,
        "most_in_one_sector_pct": rules.max_sector * 100,
        "most_in_total_pct": 100,
        "cost_of_each_side_pct": rules.cost_rate * 100,
        "held_until": "the first session of next month",
    }
