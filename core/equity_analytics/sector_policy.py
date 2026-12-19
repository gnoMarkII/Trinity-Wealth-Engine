"""Which sectors the industrial-company models (FCFF DCF, Piotroski F-Score) do not apply to.

Architecture Layer: core/equity_analytics (pure domain).

Banks, insurers and REITs fund themselves through their balance sheet, so free cash flow,
leverage and asset-turnover tests read differently. One predicate keeps every model consistent.
"""
from typing import Optional

BALANCE_SHEET_SECTOR_KEYWORDS = ("bank", "financial", "insurance", "reit", "real estate")


def is_balance_sheet_sector(sector: Optional[str]) -> bool:
    """True when the Yahoo sector/industry text names a bank, insurer, financial or real-estate business."""
    if not sector:
        return False
    sec_lower = sector.strip().lower()
    return any(k in sec_lower for k in BALANCE_SHEET_SECTOR_KEYWORDS)
