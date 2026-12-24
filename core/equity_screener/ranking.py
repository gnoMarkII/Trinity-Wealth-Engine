"""Sector-relative scoring of every eligible stock."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List, Mapping, Optional, Sequence

from core.equity_screener.dividends import DividendRecord, dividend_record
from core.equity_screener.eligibility import select_universe
from core.equity_screener.factors import compute_metrics, growing_years, usable_years
from core.equity_screener.flags import WEAK_PRICE_PERCENTILE, compute_flags
from core.equity_screener.models import (
    AnnualHistory,
    AnnualRow,
    DividendHistory,
    MarketData,
    Membership,
    RecipeResult,
    ScreenedStock,
    ScreenResult,
)
from core.equity_screener.recipes import (
    COMPUTED_FACTORS,
    ENTER_PERCENTILE,
    EXIT_PERCENTILE,
    MIN_WEIGHT_PCT,
    PROVIDER_FACTORS,
    RECIPES,
)

MIN_DIVIDEND_YIELD = Decimal("2")
MIN_DIVIDEND_GROWTH_YEARS = 5
NO_DIVIDEND_HISTORY = "dividend_history_unknown"
MIN_QUALITY = Decimal("30")  # for Value and Dividend
QUALITY_MIN_CHEAPNESS = Decimal("20")
_HUNDRED = Decimal("100")
_CENT = Decimal("0.01")

DROPPED_KEPT = timedelta(days=30)


def _percentiles(best_first: Sequence[Sequence[str]]) -> Dict[str, Decimal]:
    """100 for the best group of symbols, 0 for the worst; symbols in one group are tied."""
    total = sum(len(group) for group in best_first)
    out: Dict[str, Decimal] = {}
    seen = 0
    for group in best_first:
        position = seen + Decimal(len(group) - 1) / 2
        value = _HUNDRED if total == 1 else _HUNDRED * (1 - position / (total - 1))
        for symbol in group:
            out[symbol] = value.quantize(_CENT, rounding=ROUND_HALF_UP)
        seen += len(group)
    return out


def _by_value(values: Mapping[str, Decimal]) -> List[List[str]]:
    groups: Dict[Decimal, List[str]] = defaultdict(list)
    for symbol, value in values.items():
        groups[value].append(symbol)
    return [sorted(groups[v]) for v in sorted(groups, reverse=True)]


def _rank_within_sectors(stocks: Mapping[str, ScreenedStock], values: Mapping[str, Decimal]) -> Dict[str, Decimal]:
    sectors: Dict[str, Dict[str, Decimal]] = defaultdict(dict)
    for symbol, value in values.items():
        sectors[stocks[symbol].member.sector][symbol] = value
    out: Dict[str, Decimal] = {}
    for members in sectors.values():
        out.update(_percentiles(_by_value(members)))
    return out


def _quality_problem(s: ScreenedStock) -> Optional[str]:
    quality = s.percentiles.get("quality")
    if quality is None:
        return "quality_unknown"
    return "low_quality" if quality <= MIN_QUALITY else None


def _gate(recipe: str, s: ScreenedStock, rows: Sequence[AnnualRow], record: Optional[DividendRecord]) -> Optional[str]:
    """Why a stock may not enter a recipe, or None."""
    financial = s.member.is_financial
    if recipe == "quality":
        cheapness = s.percentiles.get("pb" if financial else "ev_ebitda")
        if cheapness is None:
            return "price_unknown"
        return "too_expensive" if cheapness < QUALITY_MIN_CHEAPNESS else None
    if recipe == "value":
        return _quality_problem(s)
    if recipe == "growth":
        steps = growing_years(rows)
        if steps is None:
            return "revenue_unknown"
        return "growth_not_steady" if steps[1] - steps[0] > 1 else None
    if s.member.dividend_yield_pct is None or s.member.dividend_yield_pct < MIN_DIVIDEND_YIELD:
        return "yield_too_low"
    if record is None:
        return NO_DIVIDEND_HISTORY
    if record.was_cut:
        return "dividend_cut"
    if record.years_of_growth < MIN_DIVIDEND_GROWTH_YEARS:
        return "dividend_not_growing"
    cover = s.metrics.get("dividend_cover_5y")
    if cover is None:
        return "cover_unknown"
    if cover <= 1:
        return "dividend_not_covered"
    if rows[-4].revenue is None or rows[-1].revenue is None:
        return "revenue_unknown"
    if rows[-1].revenue < rows[-4].revenue:
        return "revenue_shrinking"
    return _quality_problem(s)


def weighted_score(percentiles: Mapping[str, Decimal], weights: Mapping[str, int]) -> Optional[tuple[Decimal, Decimal]]:
    """Score and the share of the weight that had data, or None when too much is missing."""
    known = {f: w for f, w in weights.items() if f in percentiles}
    weight = Decimal(sum(known.values()))
    share = _HUNDRED * weight / sum(weights.values())
    if share < MIN_WEIGHT_PCT:
        return None
    total = sum((percentiles[f] * w for f, w in known.items()), Decimal(0))
    return (total / weight).quantize(_CENT, rounding=ROUND_HALF_UP), share.quantize(_CENT)


def _update_membership(results: Dict[str, RecipeResult], previous: Membership, as_of: date) -> Membership:
    today = as_of.isoformat()
    members: Dict[str, str] = {}
    for symbol, r in results.items():
        since = previous.members.get(symbol)
        r.is_member = r.sector_percentile >= (EXIT_PERCENTILE if since else ENTER_PERCENTILE)
        if r.is_member:
            r.member_since = members[symbol] = since or today
    oldest = (as_of - DROPPED_KEPT).isoformat()
    dropped = {s: on for s, on in previous.dropped.items() if on >= oldest}
    dropped.update({s: today for s in previous.members if s not in members})
    return Membership(members, {s: on for s, on in dropped.items() if s not in members})


def screen(
    market: MarketData,
    histories: Mapping[str, AnnualHistory],
    dividends: Optional[Mapping[str, DividendHistory]],
    as_of: date,
    previous: Mapping[str, Membership] | None = None,
    usd_rates: Mapping[str, Decimal] | None = None,
) -> ScreenResult:
    """`usd_rates` gives the dollar value of one unit of each foreign currency used in the accounts.

    Without `dividends` the dividend recipe ranks nothing and its list stays as it was; the others are not affected.
    """
    rates = {**(usd_rates or {}), "USD": Decimal(1)}
    members, excluded = select_universe(market.members)
    stocks: Dict[str, ScreenedStock] = {}
    years: Dict[str, List[AnnualRow]] = {}
    records: Dict[str, Optional[DividendRecord]] = {}
    for m in members:
        history = histories.get(m.symbol)
        rows = usable_years(history.rows, as_of) if history else []
        source = history.source if history and rows else None
        currency = (history.currency if history and rows else None) or m.reporting_currency or "USD"
        dividend_rows = usable_years(history.dividend_rows, as_of) if history else []
        profit_rows = usable_years(history.profit_rows, as_of) if history else []
        metrics = compute_metrics(m, rows, rates.get(currency), as_of, dividend_rows, profit_rows)
        paid = (dividends or {}).get(m.symbol)
        records[m.symbol] = record = dividend_record(paid.payments, as_of, currency == "USD") if paid else None
        if record is not None:
            metrics["dividend_growth_years"] = Decimal(record.years_of_growth)
        flags = compute_flags(m, rows, metrics, source, currency, as_of, history.latest_assets if history else None, profit_rows)
        if rows and dividend_rows:
            flags.append("cover_from_yahoo")
        if rows and profit_rows:
            flags.append("profit_from_yahoo")
        years[m.symbol] = rows
        stocks[m.symbol] = ScreenedStock(
            member=m,
            metrics=metrics,
            flags=flags,
            fundamentals_source=source,
            accounts_currency=currency,
            fiscal_end=rows[-1].fiscal_end if rows else None,
            latest_revenue=rows[-1].revenue if rows else None,
            latest_net_income=rows[-1].net_income if rows else None,
            years_used=len(rows),
        )

    coverage: Dict[str, int] = {}
    for factor in PROVIDER_FACTORS:
        order = [s for s in market.factor_order.get(factor, []) if s in stocks]
        ranked = _rank_within_sectors(stocks, {s: Decimal(-i) for i, s in enumerate(order)})
        coverage[factor] = len(ranked)
        for symbol, value in ranked.items():
            stocks[symbol].percentiles[factor] = value
    for factor in COMPUTED_FACTORS:
        ranked = _rank_within_sectors(stocks, {s: x.metrics[factor] for s, x in stocks.items() if factor in x.metrics})
        coverage[factor] = len(ranked)
        for symbol, value in ranked.items():
            stocks[symbol].percentiles[factor] = value

    for s in stocks.values():
        if s.percentiles.get("momentum_12_1", _HUNDRED) < WEAK_PRICE_PERCENTILE:
            s.flags.append("weak_price")

    # Quality is ranked for every stock first because the other recipes use it.
    quality = {
        s: scored[0]
        for s, x in stocks.items()
        if (scored := weighted_score(x.percentiles, RECIPES["quality"].weights(x.member.is_financial))) is not None
    }
    for symbol, value in _rank_within_sectors(stocks, quality).items():
        stocks[symbol].percentiles["quality"] = value

    not_ranked: Dict[str, Dict[str, int]] = {}
    membership: Dict[str, Membership] = {}
    for name, recipe in RECIPES.items():
        if name == "dividend" and dividends is None:
            for s in stocks.values():
                s.not_ranked[name] = NO_DIVIDEND_HISTORY
            membership[name] = (previous or {}).get(name, Membership())
            not_ranked[name] = {NO_DIVIDEND_HISTORY: len(stocks)}
            continue
        results: Dict[str, RecipeResult] = {}
        for symbol, s in stocks.items():
            if not years[symbol]:
                s.not_ranked[name] = "history_too_short"
                continue
            reason = _gate(name, s, years[symbol], records[symbol])
            if reason:
                s.not_ranked[name] = reason
                continue
            scored = weighted_score(s.percentiles, recipe.weights(s.member.is_financial))
            if scored is None:
                s.not_ranked[name] = "not_enough_data"
                continue
            results[symbol] = RecipeResult(score=scored[0], sector_percentile=Decimal(0), factors_used_pct=scored[1])
        for symbol, value in _rank_within_sectors(stocks, {s: r.score for s, r in results.items()}).items():
            results[symbol].sector_percentile = value
        membership[name] = _update_membership(results, (previous or {}).get(name, Membership()), as_of)
        for rank, symbol in enumerate(sorted(results, key=lambda s: (-results[s].score, s)), start=1):
            results[symbol].rank = rank
            stocks[symbol].recipes[name] = results[symbol]
        not_ranked[name] = dict(Counter(s.not_ranked[name] for s in stocks.values() if name in s.not_ranked))

    return ScreenResult(
        stocks=list(stocks.values()),
        excluded=excluded,
        factor_coverage=coverage,
        not_ranked=not_ranked,
        membership=membership,
    )
