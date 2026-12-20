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


# Yahoo files card networks, payment processors, exchanges and rating agencies under
# "Financial Services" next to real lenders (V/MA/PYPL share "Credit Services" with COF/SYF/AXP),
# so the sector text cannot tell them apart. These earn fees on an asset-light balance sheet and
# are not funded by deposits or a loan book, so the industrial-company models (FCFF DCF, Piotroski,
# Sloan) do apply. PYPL holds a small consumer/merchant loan book but is valued on free cash flow;
# AXP and COF are left out because card loans are their core balance sheet.
ASSET_LIGHT_FINANCIAL_TICKERS = frozenset({
    "V", "MA", "PYPL",           # card networks / payments
    "SPGI", "MCO", "MSCI",       # ratings and index providers
    "ICE", "CME", "NDAQ", "CBOE",  # exchanges
})


def is_asset_light_financial(ticker: Optional[str]) -> bool:
    """True for a fee-based financial-sector business that has no lending balance sheet."""
    return bool(ticker) and ticker.strip().upper() in ASSET_LIGHT_FINANCIAL_TICKERS


# Yahoo industry for managed-care insurers (UNH, ELV, CI, HUM, CNC, MOH, CVS). They sit in the
# Healthcare sector, so the industrial models apply, but growth needs statutory capital (equity
# tied to premiums), not operating assets: reinvestment is priced on ROE.
MANAGED_CARE_INDUSTRIES = frozenset({"healthcare plans"})


def is_managed_care(industry: Optional[str]) -> bool:
    """True for a managed-care insurer, whose growth capital is regulatory equity."""
    return bool(industry) and industry.strip().lower() in MANAGED_CARE_INDUSTRIES


def is_balance_sheet_business(sector: Optional[str], ticker: Optional[str] = None) -> bool:
    """Sector predicate, minus the named asset-light financials that are valued like industrials."""
    if is_asset_light_financial(ticker):
        return False
    return is_balance_sheet_sector(sector)
