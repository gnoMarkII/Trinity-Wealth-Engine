"""Map Yahoo Finance industry / sector labels to Damodaran US industry names.

Architecture Layer: tools/market (provider-label adapter for the domain table in
core/equity_analytics/industry_betas.py). Industry match first; sector is the coarse fallback.
"""
from typing import Optional, Tuple

YAHOO_INDUSTRY_TO_DAMODARAN: dict[str, str] = {
    # Communication Services
    "Advertising Agencies": "Advertising",
    "Broadcasting": "Broadcasting",
    "Electronic Gaming & Multimedia": "Software (Entertainment)",
    "Entertainment": "Entertainment",
    "Internet Content & Information": "Software (Internet)",
    "Publishing": "Publishing & Newspapers",
    "Telecom Services": "Telecom. Services",
    # Consumer Cyclical
    "Apparel Manufacturing": "Apparel",
    "Apparel Retail": "Retail (Special Lines)",
    "Auto & Truck Dealerships": "Retail (Automotive)",
    "Auto Manufacturers": "Auto & Truck",
    "Auto Parts": "Auto Parts",
    "Department Stores": "Retail (General)",
    "Footwear & Accessories": "Shoe",
    "Furnishings, Fixtures & Appliances": "Furn/Home Furnishings",
    "Gambling": "Hotel/Gaming",
    "Home Improvement Retail": "Retail (Building Supply)",
    "Internet Retail": "Retail (General)",
    "Leisure": "Recreation",
    "Lodging": "Hotel/Gaming",
    "Luxury Goods": "Retail (Special Lines)",
    "Packaging & Containers": "Packaging & Container",
    "Personal Services": "Business & Consumer Services",
    "Recreational Vehicles": "Recreation",
    "Residential Construction": "Homebuilding",
    "Resorts & Casinos": "Hotel/Gaming",
    "Restaurants": "Restaurant/Dining",
    "Specialty Retail": "Retail (Special Lines)",
    "Textile Manufacturing": "Apparel",
    "Travel Services": "Business & Consumer Services",
    # Consumer Defensive
    "Beverages - Brewers": "Beverage (Alcoholic)",
    "Beverages - Non-Alcoholic": "Beverage (Soft)",
    "Beverages - Wineries & Distilleries": "Beverage (Alcoholic)",
    "Confectioners": "Food Processing",
    "Discount Stores": "Retail (General)",
    "Education & Training Services": "Education",
    "Farm Products": "Farming/Agriculture",
    "Food Distribution": "Food Wholesalers",
    "Grocery Stores": "Retail (Grocery and Food)",
    "Household & Personal Products": "Household Products",
    "Packaged Foods": "Food Processing",
    "Tobacco": "Tobacco",
    # Energy
    "Oil & Gas Drilling": "Oilfield Svcs/Equip.",
    "Oil & Gas E&P": "Oil/Gas (Production and Exploration)",
    "Oil & Gas Equipment & Services": "Oilfield Svcs/Equip.",
    "Oil & Gas Integrated": "Oil/Gas (Integrated)",
    "Oil & Gas Midstream": "Oil/Gas Distribution",
    "Oil & Gas Refining & Marketing": "Oil/Gas (Integrated)",
    "Thermal Coal": "Coal & Related Energy",
    "Uranium": "Coal & Related Energy",
    # Financial Services: mapped for completeness, but debt is operating raw material for
    # lenders, so the tool does not relever these (see BOTTOM_UP_EXCLUDED_SECTORS).
    "Asset Management": "Investments & Asset Management",
    "Banks - Diversified": "Bank (Money Center)",
    "Banks - Regional": "Banks (Regional)",
    "Capital Markets": "Brokerage & Investment Banking",
    "Credit Services": "Financial Svcs. (Non-bank & Insurance)",
    "Financial Conglomerates": "Diversified",
    "Financial Data & Stock Exchanges": "Information Services",
    "Insurance - Diversified": "Insurance (General)",
    "Insurance - Life": "Insurance (Life)",
    "Insurance - Property & Casualty": "Insurance (Prop/Cas.)",
    "Insurance - Reinsurance": "Reinsurance",
    "Insurance - Specialty": "Insurance (General)",
    "Insurance Brokers": "Insurance (General)",
    "Mortgage Finance": "Financial Svcs. (Non-bank & Insurance)",
    "Shell Companies": "Financial Svcs. (Non-bank & Insurance)",
    # Healthcare
    "Biotechnology": "Drugs (Biotechnology)",
    "Diagnostics & Research": "Healthcare Support Services",
    "Drug Manufacturers - General": "Drugs (Pharmaceutical)",
    "Drug Manufacturers - Specialty & Generic": "Drugs (Pharmaceutical)",
    "Health Information Services": "Heathcare Information and Technology",
    "Healthcare Plans": "Healthcare Support Services",
    "Medical Care Facilities": "Hospitals/Healthcare Facilities",
    "Medical Devices": "Healthcare Products",
    "Medical Distribution": "Healthcare Support Services",
    "Medical Instruments & Supplies": "Healthcare Products",
    "Pharmaceutical Retailers": "Retail (Distributors)",
    # Industrials
    "Aerospace & Defense": "Aerospace/Defense",
    "Airlines": "Air Transport",
    "Airports & Air Services": "Air Transport",
    "Building Products & Equipment": "Building Materials",
    "Business Equipment & Supplies": "Office Equipment & Services",
    "Conglomerates": "Diversified",
    "Consulting Services": "Business & Consumer Services",
    "Electrical Equipment & Parts": "Electrical Equipment",
    "Engineering & Construction": "Engineering/Construction",
    "Farm & Heavy Construction Machinery": "Machinery",
    "Industrial Distribution": "Retail (Distributors)",
    "Infrastructure Operations": "Engineering/Construction",
    "Integrated Freight & Logistics": "Transportation",
    "Marine Shipping": "Shipbuilding & Marine",
    "Metal Fabrication": "Machinery",
    "Pollution & Treatment Controls": "Environmental & Waste Services",
    "Railroads": "Transportation (Railroads)",
    "Rental & Leasing Services": "Business & Consumer Services",
    "Security & Protection Services": "Business & Consumer Services",
    "Specialty Business Services": "Business & Consumer Services",
    "Specialty Industrial Machinery": "Machinery",
    "Staffing & Employment Services": "Business & Consumer Services",
    "Tools & Accessories": "Machinery",
    "Trucking": "Trucking",
    "Waste Management": "Environmental & Waste Services",
    # Basic Materials
    "Agricultural Inputs": "Chemical (Specialty)",
    "Aluminum": "Metals & Mining",
    "Building Materials": "Building Materials",
    "Chemicals": "Chemical (Basic)",
    "Coking Coal": "Coal & Related Energy",
    "Copper": "Metals & Mining",
    "Gold": "Precious Metals",
    "Lumber & Wood Production": "Paper/Forest Products",
    "Other Industrial Metals & Mining": "Metals & Mining",
    "Other Precious Metals & Mining": "Precious Metals",
    "Paper & Paper Products": "Paper/Forest Products",
    "Silver": "Precious Metals",
    "Specialty Chemicals": "Chemical (Specialty)",
    "Steel": "Steel",
    # Real Estate
    "Real Estate - Development": "Real Estate (Development)",
    "Real Estate - Diversified": "Real Estate (General/Diversified)",
    "Real Estate Services": "Real Estate (Operations & Services)",
    "REIT - Diversified": "R.E.I.T.",
    "REIT - Healthcare Facilities": "R.E.I.T.",
    "REIT - Hotel & Motel": "R.E.I.T.",
    "REIT - Industrial": "R.E.I.T.",
    "REIT - Mortgage": "R.E.I.T.",
    "REIT - Office": "R.E.I.T.",
    "REIT - Residential": "R.E.I.T.",
    "REIT - Retail": "Retail (REITs)",
    "REIT - Specialty": "R.E.I.T.",
    # Technology
    "Communication Equipment": "Telecom. Equipment",
    "Computer Hardware": "Computers/Peripherals",
    "Consumer Electronics": "Electronics (Consumer & Office)",
    "Electronic Components": "Electronics (General)",
    "Electronics & Computer Distribution": "Retail (Distributors)",
    "Information Technology Services": "Computer Services",
    "Scientific & Technical Instruments": "Electronics (General)",
    "Semiconductor Equipment & Materials": "Semiconductor Equip",
    "Semiconductors": "Semiconductor",
    "Software - Application": "Software (System & Application)",
    "Software - Infrastructure": "Software (System & Application)",
    "Solar": "Green & Renewable Energy",
    # Utilities
    "Utilities - Diversified": "Utility (General)",
    "Utilities - Independent Power Producers": "Power",
    "Utilities - Regulated Electric": "Utility (General)",
    "Utilities - Regulated Gas": "Oil/Gas Distribution",
    "Utilities - Regulated Water": "Utility (Water)",
    "Utilities - Renewable": "Green & Renewable Energy",
}

# Hamada relevering assumes debt is financing, which does not hold for banks and insurers.
BOTTOM_UP_EXCLUDED_SECTORS = frozenset({"Financial Services"})

YAHOO_SECTOR_TO_DAMODARAN: dict[str, str] = {
    "Basic Materials": "Chemical (Basic)",
    "Communication Services": "Telecom. Services",
    "Consumer Cyclical": "Retail (General)",
    "Consumer Defensive": "Food Processing",
    "Energy": "Oil/Gas (Integrated)",
    "Financial Services": "Financial Svcs. (Non-bank & Insurance)",
    "Healthcare": "Drugs (Pharmaceutical)",
    "Industrials": "Machinery",
    "Real Estate": "R.E.I.T.",
    "Technology": "Software (System & Application)",
    "Utilities": "Utility (General)",
}


def resolve_damodaran_industry(
    yahoo_industry: Optional[str], yahoo_sector: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Return (damodaran_industry, match_level) where match_level is 'industry' or 'sector'."""
    ind = (yahoo_industry or "").strip()
    if ind in YAHOO_INDUSTRY_TO_DAMODARAN:
        return YAHOO_INDUSTRY_TO_DAMODARAN[ind], "industry"
    sec = (yahoo_sector or "").strip()
    if sec in YAHOO_SECTOR_TO_DAMODARAN:
        return YAHOO_SECTOR_TO_DAMODARAN[sec], "sector"
    return None, None
