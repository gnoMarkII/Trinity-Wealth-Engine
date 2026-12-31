"""How the Piotroski F-Score is written, wherever it is shown."""
from __future__ import annotations

from typing import Any, Mapping

_CRITERIA = (
    "roa_positive", "cfo_positive", "delta_roa_positive", "accrual_quality", "delta_leverage_improved",
    "delta_liquidity_improved", "no_share_dilution", "delta_gross_margin_improved", "delta_asset_turnover_improved",
)


def f_score_text(breakdown: Mapping[str, Any]) -> str:
    """'7/9', or '6/6 (partial)' when only some criteria had data: a partial score is out of what was tested."""
    score = breakdown.get("f_score")
    if score is None:
        return "N/A"
    tested = sum(breakdown.get(name) is not None for name in _CRITERIA)
    return f"{score}/{tested} (partial)" if 0 < tested < len(_CRITERIA) else f"{score}/{len(_CRITERIA)}"
