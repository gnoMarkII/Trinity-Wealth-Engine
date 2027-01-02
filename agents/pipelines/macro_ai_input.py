"""The figures of the economy as the AI reads them: each once, with what the scores mean."""
from __future__ import annotations

from typing import Any, Mapping

_SCALES = {
    "growth_score": "-1 to 1, above 0 = the figures of growth improve",
    "inflation_score": "-1 to 1, below 0 = inflation rises (the sign is turned)",
    "monetary_score": "-1 to 1, above 0 = money is easy, below 0 = tight",
    "global_risk_sentiment_score": "-1 to 1, above 0 = investors take risk",
    "us_recession_risk_score": "0 to 1, a score of signs, not a probability in percent",
    "confidence, coverage": "0 to 1, share of the needed data that was there",
}
# The old names of two scores say something the figures do not measure.
_OLD_NAMES = ("global_geopolitics_score", "recession_probability")
_NOT_FOR_READING = frozenset({
    "metadata", "fetched_at", "input_observable_ids", "raw_unit", "normalized_unit", "transform", "source_section",
    "chart_available", "series_key", "lookback_days",
})
_SAID_ALREADY = frozenset({"val", "prev", "ma", "numeric_value", "fetched_at"})


def _known(row: Mapping[str, Any]) -> dict[str, Any]:
    found = {k: v for k, v in row.items() if k not in _NOT_FOR_READING and v not in (None, "", [], {})}
    before = row.get("metadata") or {}
    for name, told in (("prev", "previous"), ("ma", "moving_average")):
        if before.get(name) is not None:
            found[told] = before[name]
    details = {k: v for k, v in before.items() if k not in _SAID_ALREADY and v not in (None, "", [], {})}
    return {**found, "details": details} if details else found


def macro_figures_for_ai(quant: Mapping[str, Any]) -> dict[str, Any]:
    """Works on what the quant step made and on what the allocator gets, which holds the same rows twice."""
    given = {k: v for k, v in quant.items() if k not in _OLD_NAMES}
    rows = given.get("market_observables") or []
    if "valid_observables" in given:
        by_id = {row["observable_id"]: row for row in rows if isinstance(row, Mapping) and row.get("observable_id")}
        for name in ("valid_observables", "invalid_observables"):
            given[name] = [_known({**row, "metadata": by_id.get(row["observable_id"], {}).get("metadata")})
                           for row in given.get(name) or []]
        del given["market_observables"]
    elif rows:
        given["market_observables"] = [_known(row) for row in rows if isinstance(row, Mapping)]
    return {"what_the_scores_mean": _SCALES, **given}
