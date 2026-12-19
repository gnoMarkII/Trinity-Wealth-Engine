"""US industry unlevered betas for bottom-up cost of equity.

Architecture Layer: core/equity_analytics (pure domain, Decimal only).

Regression betas of names that barely co-move with the index (correlation ~0) are
statistically meaningless. The standard replacement is a bottom-up beta: the industry's
unlevered beta relevered with the company's own market leverage.
"""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Optional

# Damodaran, "Betas by Sector (US)", column "Unlevered beta corrected for cash",
# data as of January 2026 (pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/Betas.html, read 2026-12-19).
# Names are kept exactly as published, including the source's own spellings.
INDUSTRY_BETA_AS_OF = date(2026, 1, 1)
INDUSTRY_BETA_SOURCE = "damodaran_us_industry_betas"
INDUSTRY_BETA_MAX_AGE_DAYS = 456  # ~15 months: the table is refreshed every January
MAX_RELEVER_DEBT_TO_EQUITY = Decimal("3.0")

US_UNLEVERED_BETA_CASH_CORRECTED: dict[str, Decimal] = {
    "Advertising": Decimal("1.01"),
    "Aerospace/Defense": Decimal("0.87"),
    "Air Transport": Decimal("0.76"),
    "Apparel": Decimal("0.79"),
    "Auto & Truck": Decimal("1.31"),
    "Auto Parts": Decimal("1.13"),
    "Bank (Money Center)": Decimal("0.44"),
    "Banks (Regional)": Decimal("0.37"),
    "Beverage (Alcoholic)": Decimal("0.63"),
    "Beverage (Soft)": Decimal("0.58"),
    "Broadcasting": Decimal("0.32"),
    "Brokerage & Investment Banking": Decimal("0.68"),
    "Building Materials": Decimal("0.96"),
    "Business & Consumer Services": Decimal("0.81"),
    "Cable TV": Decimal("0.36"),
    "Chemical (Basic)": Decimal("0.64"),
    "Chemical (Diversified)": Decimal("0.41"),
    "Chemical (Specialty)": Decimal("0.82"),
    "Coal & Related Energy": Decimal("1.18"),
    "Computer Services": Decimal("0.96"),
    "Computers/Peripherals": Decimal("1.32"),
    "Construction Supplies": Decimal("1.05"),
    "Diversified": Decimal("0.84"),
    "Drugs (Biotechnology)": Decimal("1.08"),
    "Drugs (Pharmaceutical)": Decimal("0.92"),
    "Education": Decimal("0.72"),
    "Electrical Equipment": Decimal("1.19"),
    "Electronics (Consumer & Office)": Decimal("0.93"),
    "Electronics (General)": Decimal("0.94"),
    "Engineering/Construction": Decimal("1.14"),
    "Entertainment": Decimal("0.76"),
    "Environmental & Waste Services": Decimal("0.82"),
    "Farming/Agriculture": Decimal("0.85"),
    "Financial Svcs. (Non-bank & Insurance)": Decimal("0.33"),
    "Food Processing": Decimal("0.47"),
    "Food Wholesalers": Decimal("0.65"),
    "Furn/Home Furnishings": Decimal("0.65"),
    "Green & Renewable Energy": Decimal("0.47"),
    "Healthcare Products": Decimal("0.86"),
    "Healthcare Support Services": Decimal("0.74"),
    "Heathcare Information and Technology": Decimal("1.02"),
    "Homebuilding": Decimal("0.85"),
    "Hospitals/Healthcare Facilities": Decimal("0.56"),
    "Hotel/Gaming": Decimal("0.88"),
    "Household Products": Decimal("0.74"),
    "Information Services": Decimal("0.76"),
    "Insurance (General)": Decimal("0.58"),
    "Insurance (Life)": Decimal("0.53"),
    "Insurance (Prop/Cas.)": Decimal("0.46"),
    "Investments & Asset Management": Decimal("0.59"),
    "Machinery": Decimal("0.89"),
    "Metals & Mining": Decimal("1.01"),
    "Office Equipment & Services": Decimal("1.04"),
    "Oil/Gas (Integrated)": Decimal("0.28"),
    "Oil/Gas (Production and Exploration)": Decimal("0.58"),
    "Oil/Gas Distribution": Decimal("0.47"),
    "Oilfield Svcs/Equip.": Decimal("0.79"),
    "Packaging & Container": Decimal("0.75"),
    "Paper/Forest Products": Decimal("0.77"),
    "Power": Decimal("0.31"),
    "Precious Metals": Decimal("0.83"),
    "Publishing & Newspapers": Decimal("0.51"),
    "R.E.I.T.": Decimal("0.40"),
    "Real Estate (Development)": Decimal("0.56"),
    "Real Estate (General/Diversified)": Decimal("0.63"),
    "Real Estate (Operations & Services)": Decimal("0.86"),
    "Recreation": Decimal("0.74"),
    "Reinsurance": Decimal("0.58"),
    "Restaurant/Dining": Decimal("0.78"),
    "Retail (Automotive)": Decimal("0.71"),
    "Retail (Building Supply)": Decimal("1.32"),
    "Retail (Distributors)": Decimal("0.80"),
    "Retail (General)": Decimal("0.78"),
    "Retail (Grocery and Food)": Decimal("0.85"),
    "Retail (REITs)": Decimal("0.44"),
    "Retail (Special Lines)": Decimal("1.00"),
    "Rubber& Tires": Decimal("0.15"),
    "Semiconductor": Decimal("1.50"),
    "Semiconductor Equip": Decimal("1.39"),
    "Shipbuilding & Marine": Decimal("0.66"),
    "Shoe": Decimal("1.00"),
    "Software (Entertainment)": Decimal("1.02"),
    "Software (Internet)": Decimal("1.59"),
    "Software (System & Application)": Decimal("1.25"),
    "Steel": Decimal("0.94"),
    "Telecom (Wireless)": Decimal("0.39"),
    "Telecom. Equipment": Decimal("0.89"),
    "Telecom. Services": Decimal("0.38"),
    "Tobacco": Decimal("0.69"),
    "Transportation": Decimal("0.71"),
    "Transportation (Railroads)": Decimal("0.81"),
    "Trucking": Decimal("0.87"),
    "Utility (General)": Decimal("0.15"),
    "Utility (Water)": Decimal("0.28"),
    "Total Market": Decimal("0.76"),
    "Total Market (without financials)": Decimal("0.90"),
}


@dataclass(frozen=True)
class BottomUpBeta:
    industry: str
    unlevered_beta: Decimal
    debt_to_equity: Decimal
    tax_rate: Decimal
    levered_beta: Decimal
    is_stale: bool


def relever_beta(unlevered_beta: Decimal, debt_to_equity: Decimal, tax_rate: Decimal) -> Decimal:
    """Hamada relevering: beta_L = beta_U x (1 + (1 - t) x D/E), with D/E bounded to [0, 3]."""
    de = max(Decimal("0"), min(MAX_RELEVER_DEBT_TO_EQUITY, debt_to_equity))
    t = max(Decimal("0"), min(Decimal("0.60"), tax_rate))
    return (unlevered_beta * (Decimal("1") + (Decimal("1") - t) * de)).quantize(Decimal("0.01"))


def bottom_up_beta(
    industry: str,
    debt_to_equity: Decimal,
    tax_rate: Decimal,
    today: Optional[date] = None,
) -> Optional[BottomUpBeta]:
    """Bottom-up levered beta for a Damodaran industry name, or None if the name is unknown."""
    unlevered = US_UNLEVERED_BETA_CASH_CORRECTED.get(industry)
    if unlevered is None:
        return None
    age_days = ((today or date.today()) - INDUSTRY_BETA_AS_OF).days
    return BottomUpBeta(
        industry=industry,
        unlevered_beta=unlevered,
        debt_to_equity=debt_to_equity,
        tax_rate=tax_rate,
        levered_beta=relever_beta(unlevered, debt_to_equity, tax_rate),
        is_stale=age_days > INDUSTRY_BETA_MAX_AGE_DAYS,
    )
