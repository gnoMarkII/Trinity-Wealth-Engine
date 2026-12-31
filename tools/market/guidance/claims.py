"""Guided figures from the note's metadata. Each one needs a verified quote that talks about it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

from schemas.micro_quant_schemas import VerifiedGuidanceClaim
from tools.market.guidance.quotes import _quote_for_metric, compute_quote_hash

Trajectory = Literal["expanding", "stable", "contracting", "unspecified"]
Tone = Literal["bullish", "neutral", "cautious"]
REVENUE = "revenue_growth_guidance_pct"
BILLINGS = "billings_growth_guidance_pct"
MARGIN = "non_gaap_operating_margin_midpoint_pct"
_MARGIN_TRAJECTORY_MAP = {
    "expand": "expanding",
    "expanding": "expanding",
    "expansion": "expanding",
    "grow": "expanding",
    "higher": "expanding",
    "increase": "expanding",
    "stable": "stable",
    "flat": "stable",
    "maintain": "stable",
    "contract": "contracting",
    "contracting": "contracting",
    "contraction": "contracting",
    "lower": "contracting",
    "decrease": "contracting",
    "compress": "contracting",
    "compression": "contracting",
}


def _parse_range_pair(raw_val: Any, *, convert_usd_to_billions: bool = False) -> Optional[Tuple[float, float]]:
    if not isinstance(raw_val, (list, tuple)) or len(raw_val) < 2:
        return None
    try:
        vals = [float(v) for v in raw_val[:2]]
    except (ValueError, TypeError):
        return None
    if convert_usd_to_billions and max(abs(vals[0]), abs(vals[1])) >= 100_000.0:
        vals = [v / 1e9 for v in vals]
    return vals[0], vals[1]


def _parse_scalar_usd_b(raw_val: Any, *, convert_usd_to_billions: bool = False) -> Optional[float]:
    if raw_val is None:
        return None
    try:
        val = float(raw_val)
    except (ValueError, TypeError):
        return None
    if convert_usd_to_billions and abs(val) >= 100_000.0:
        val /= 1e9
    return val


@dataclass(frozen=True)
class GuidanceNote:
    """What the note says about guidance, never a default of our own."""

    said: Dict[str, Any]
    quotes: List[str]
    period: str
    source: str
    flags: List[str]  # filled while the claims are checked
    claims: List[VerifiedGuidanceClaim] = field(default_factory=list)

    def drop(self, metric: str) -> None:
        flag = f"unverified_guidance_metric_dropped:{metric}"
        if flag not in self.flags:
            self.flags.append(flag)

    def claim(self, metric: str, value: float, compared_with: str, quote: str) -> None:
        self.claims.append(
            VerifiedGuidanceClaim(
                metric_name=metric,
                numeric_value=value,
                unit="%",
                denominator=compared_with,
                fiscal_period=self.period,
                quote_text=quote,
                quote_hash=compute_quote_hash(quote),
                char_start=0,
                char_end=len(quote),
                source_ref=f"vault:///{self.source}",
            )
        )

    def range_in_billions(self, name: str) -> Optional[Tuple[float, float]]:
        return _parse_range_pair(self.said.get(f"{name}_guidance_range_usd_b")) or _parse_range_pair(
            self.said.get(f"{name}_guidance_range_usd"), convert_usd_to_billions=True
        )

    def last_year_in_billions(self, name: str) -> Optional[float]:
        return (
            _parse_scalar_usd_b(self.said.get(f"fy2025_audited_{name}_usd_b"))
            or _parse_scalar_usd_b(self.said.get(f"prior_fy_{name}_usd_b"))
            or _parse_scalar_usd_b(self.said.get(f"prior_fy_{name}_usd"), convert_usd_to_billions=True)
        )

    def growth_of_the_middle(self, name: str) -> Optional[float]:
        """Of the guided range on the year before, where the note has both."""
        guided, before = self.range_in_billions(name), self.last_year_in_billions(name)
        if guided is None or before is None or not before > 0:  # also when it is not a number
            return None
        return (((guided[0] + guided[1]) / 2.0 - before) / before) * 100.0


def management_tone(said: Dict[str, Any]) -> Tone:
    tone = str(said.get("management_tone") or "neutral").lower().strip()
    if "bull" in tone or "optimist" in tone:
        return "bullish"
    if "caut" in tone or "bear" in tone or "concern" in tone:
        return "cautious"
    return "neutral"


def revenue_growth(note: GuidanceNote) -> Optional[float]:
    """The growth that the note states, else the one of the guided range."""
    quote, stated = _quote_for_metric(REVENUE, note.quotes), None
    if quote and note.said.get(REVENUE) is not None:
        try:
            stated = float(note.said[REVENUE])
        except (ValueError, TypeError):
            stated = None
    computed = note.growth_of_the_middle("revenue")
    if computed is not None and not quote:
        note.drop(REVENUE)
    elif computed is not None:
        note.claim(REVENUE, round(computed, 1), "YoY_vs_Prior_FY", quote)
        return round(computed, 1) if stated is None else stated
    elif stated is not None:
        note.claim(REVENUE, round(stated, 1), "YoY_Management_Guidance", quote)
    return stated


def add_billings_growth(note: GuidanceNote) -> None:
    quote, computed = _quote_for_metric(BILLINGS, note.quotes), note.growth_of_the_middle("billings")
    if computed is not None and not quote:
        note.drop(BILLINGS)
    elif computed is not None:
        note.claim(BILLINGS, round(computed, 1), "YoY_vs_Prior_FY", quote)


def add_operating_margin(note: GuidanceNote) -> None:
    quote = _quote_for_metric(MARGIN, note.quotes)
    guided = _parse_range_pair(note.said.get("non_gaap_operating_margin_range_pct"))
    stated = note.said.get("non_gaap_operating_margin_pct")
    if guided is None and stated is None:
        return
    if not quote:
        note.drop(MARGIN)
    elif guided is not None:
        note.claim(MARGIN, round((guided[0] + guided[1]) / 2.0, 2), note.period, quote)
    else:
        try:
            note.claim(MARGIN, round(float(stated), 2), note.period, quote)
        except (ValueError, TypeError):
            pass


def margin_trajectory(note: GuidanceNote) -> Optional[Trajectory]:
    """A direction counts as guidance only when a verified quote actually discusses margins."""
    said = note.said.get("operating_margin_trajectory") or note.said.get("margin_guidance_direction")
    trajectory = _MARGIN_TRAJECTORY_MAP.get(str(said).lower().strip()) if said else None
    if trajectory is not None and not any("margin" in quote.lower() for quote in note.quotes):
        note.flags.append("unverified_guidance_metric_dropped:operating_margin_trajectory")
        return None
    return trajectory  # type: ignore[return-value]
