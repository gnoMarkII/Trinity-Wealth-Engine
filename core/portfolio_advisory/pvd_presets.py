"""Pure Domain PVD Presets, Constants & Inference Helpers.

Architecture Layer: core/portfolio_advisory/ (Pure Domain)
Strict Pure Python — no pydantic, no HTTP/LLM SDKs, no filesystem I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Dict, Iterable, List, Optional, Tuple


class PvdAssetClass:
    EQUITY_GLOBAL = "EQUITY_GLOBAL"
    EQUITY_US = "EQUITY_US"
    EQUITY_THEMATIC = "EQUITY_THEMATIC"
    EQUITY_ASIA_EM = "EQUITY_ASIA_EM"
    EQUITY_TH = "EQUITY_TH"
    FIXED_INCOME = "FIXED_INCOME"
    MONEY_MARKET = "MONEY_MARKET"
    GOLD = "GOLD"
    REIT = "REIT"
    MIXED = "MIXED"

    ALL: Tuple[str, ...] = (
        EQUITY_GLOBAL,
        EQUITY_US,
        EQUITY_THEMATIC,
        EQUITY_ASIA_EM,
        EQUITY_TH,
        FIXED_INCOME,
        MONEY_MARKET,
        GOLD,
        REIT,
        MIXED,
    )


class FxHedgeMode:
    HEDGED = "hedged"
    UNHEDGED = "unhedged"
    THB = "thb"
    UNKNOWN = "unknown"

    ALL: Tuple[str, ...] = (HEDGED, UNHEDGED, THB, UNKNOWN)


@dataclass(frozen=True)
class PvdPresetFund:
    """Curated PVD sub-fund preset entry."""
    fund_code: str
    display_name: str
    proxy_symbol: Optional[str]
    asset_class: str
    region: str
    fx_hedged: str = FxHedgeMode.UNKNOWN
    risk_level: int = 6


BBLAM_SINSA_PRESET: Tuple[PvdPresetFund, ...] = (
    PvdPresetFund(
        fund_code="PVD_SINSA_GLOB",
        display_name="ตราสารทุนทั่วโลก (Wellington Quality)",
        proxy_symbol="B-GLOBAL",
        asset_class=PvdAssetClass.EQUITY_GLOBAL,
        region="Global",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_GTO",
        display_name="นวัตกรรมโลก (Global Innovation)",
        proxy_symbol="B-GTO",
        asset_class=PvdAssetClass.EQUITY_THEMATIC,
        region="Global",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=7,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_CARE",
        display_name="หุ้นกลุ่มสุขภาพโลก (Global Health Care)",
        proxy_symbol="BCARE",
        asset_class=PvdAssetClass.EQUITY_THEMATIC,
        region="Global",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=7,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_ASIA",
        display_name="หุ้นเอเชียไม่รวมญี่ปุ่น (Asia ex-Japan)",
        proxy_symbol="B-ASIA",
        asset_class=PvdAssetClass.EQUITY_ASIA_EM,
        region="Asia",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_BTP",
        display_name="หุ้นไทย (Bualuang Top Ten / Thai Equity)",
        proxy_symbol="BTP",
        asset_class=PvdAssetClass.EQUITY_TH,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_GOLD",
        display_name="ทองคำแท่ง บัวหลวงโกลด์ฟันด์ (BGOLD)",
        proxy_symbol="BGOLD",
        asset_class=PvdAssetClass.GOLD,
        region="Global",
        fx_hedged=FxHedgeMode.UNHEDGED,
        risk_level=8,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_FI",
        display_name="ตราสารหนี้สำหรับ PVD (BFPVD)",
        proxy_symbol="BFPVD",
        asset_class=PvdAssetClass.FIXED_INCOME,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=4,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA1",
        display_name="ตราสารตลาดเงิน (Money Market)",
        proxy_symbol="B-TREASURY",
        asset_class=PvdAssetClass.MONEY_MARKET,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=1,
    ),
)

BBLAM_SINSA_PRESET_BY_CODE: Dict[str, PvdPresetFund] = {
    item.fund_code: item for item in BBLAM_SINSA_PRESET
}

EXTENDED_PVD_SUBFUND_CATALOG: Tuple[PvdPresetFund, ...] = (
    PvdPresetFund(
        fund_code="PVD_SINSA_ASEN",
        display_name="หุ้นอาเซียน (Bualuang ASEAN Equity)",
        proxy_symbol="B-ASEAN",
        asset_class=PvdAssetClass.EQUITY_ASIA_EM,
        region="Asia",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_CHIN",
        display_name="หุ้นจีน (Bualuang China Equity)",
        proxy_symbol="B-CHINE-EQ",
        asset_class=PvdAssetClass.EQUITY_ASIA_EM,
        region="China",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_NIPP",
        display_name="หุ้นญี่ปุ่น (Bualuang Nippon Equity)",
        proxy_symbol="B-NIPPON",
        asset_class=PvdAssetClass.EQUITY_ASIA_EM,
        region="Japan",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_INNO",
        display_name="โกลบอลอินโนเวชั่นและเทคโนโลยี (B-INNOTECH)",
        proxy_symbol="B-INNOTECH",
        asset_class=PvdAssetClass.EQUITY_THEMATIC,
        region="Global",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=7,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_INFR",
        display_name="โครงสร้างพื้นฐานไทย (B-INFRA)",
        proxy_symbol="B-INFRA",
        asset_class=PvdAssetClass.REIT,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=7,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_GINF",
        display_name="โครงสร้างพื้นฐานโลก (B-GLOB-INFRA)",
        proxy_symbol="B-GLOB-INFRA",
        asset_class=PvdAssetClass.REIT,
        region="Global",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_VIET",
        display_name="หุ้นเวียดนาม (B-VIETNAM)",
        proxy_symbol="B-VIETNAM",
        asset_class=PvdAssetClass.EQUITY_ASIA_EM,
        region="Asia",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_BHAR",
        display_name="หุ้นอินเดีย (B-BHARATA)",
        proxy_symbol="B-BHARATA",
        asset_class=PvdAssetClass.EQUITY_ASIA_EM,
        region="Asia",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_US",
        display_name="หุ้นสหรัฐพาสซีฟ (B-USPASSIVE)",
        proxy_symbol="B-USPASSIVE",
        asset_class=PvdAssetClass.EQUITY_US,
        region="USA",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_USAL",
        display_name="หุ้นสหรัฐอัลฟ่า (B-USALPHA)",
        proxy_symbol="B-USALPHA",
        asset_class=PvdAssetClass.EQUITY_US,
        region="USA",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_EQ",
        display_name="ตราสารทุนสำหรับ PVD (BEPVD)",
        proxy_symbol="BEPVD",
        asset_class=PvdAssetClass.EQUITY_TH,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_FTUR",
        display_name="หุ้นเพื่อคนรุ่นใหม่ (B-FUTURE)",
        proxy_symbol="B-FUTURE",
        asset_class=PvdAssetClass.EQUITY_THEMATIC,
        region="Global",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_IRFO",
        display_name="โครงสร้างพื้นฐานและอสังหาริมทรัพย์ (B-IR-FOF)",
        proxy_symbol="B-IR-FOF",
        asset_class=PvdAssetClass.REIT,
        region="Asia",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=7,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_SIP",
        display_name="บัวหลวงยั่งยืน (B-SIP)",
        proxy_symbol="B-SIP",
        asset_class=PvdAssetClass.EQUITY_THEMATIC,
        region="Global",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_TNTV",
        display_name="ตราสารหนี้ บัวหลวงธนทวี (B-TNTV)",
        proxy_symbol="B-TNTV",
        asset_class=PvdAssetClass.FIXED_INCOME,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=4,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_TREA",
        display_name="ตราสารหนี้ภาครัฐสำหรับ PVD (BTPVD)",
        proxy_symbol="BTPVD",
        asset_class=PvdAssetClass.MONEY_MARKET,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=1,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_USA",
        display_name="บัวหลวงยูเอสอัลฟ่า (B-USALPHA)",
        proxy_symbol="B-USALPHA",
        asset_class=PvdAssetClass.EQUITY_US,
        region="USA",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_ESG",
        display_name="หุ้นไทยเพื่อความยั่งยืน (B-TOP-THAIESG)",
        proxy_symbol="B-TOP-THAIESG",
        asset_class=PvdAssetClass.EQUITY_TH,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=6,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_ASIAT",
        display_name="หุ้นเอเชียเทคโนโลยี (B-ASIATECH)",
        proxy_symbol="B-ASIATECH",
        asset_class=PvdAssetClass.EQUITY_THEMATIC,
        region="Asia",
        fx_hedged=FxHedgeMode.HEDGED,
        risk_level=7,
    ),
    PvdPresetFund(
        fund_code="PVD_SINSA_SENIOR",
        display_name="กองทุนผสมเพื่อวัยเกษียณ (B-SENIOR)",
        proxy_symbol="B-SENIOR",
        asset_class=PvdAssetClass.MIXED,
        region="Thailand",
        fx_hedged=FxHedgeMode.THB,
        risk_level=5,
    ),
)

ALL_KNOWN_PVD_SUBFUNDS: Tuple[PvdPresetFund, ...] = BBLAM_SINSA_PRESET + EXTENDED_PVD_SUBFUND_CATALOG

_FULL_20_ORDER: Tuple[str, ...] = (
    "PVD_SINSA1",
    "PVD_SINSA_ASEN",
    "PVD_SINSA_ASIA",
    "PVD_SINSA_BTP",
    "PVD_SINSA_CARE",
    "PVD_SINSA_CHIN",
    "PVD_SINSA_EQ",
    "PVD_SINSA_FI",
    "PVD_SINSA_FTUR",
    "PVD_SINSA_GINF",
    "PVD_SINSA_GLOB",
    "PVD_SINSA_GOLD",
    "PVD_SINSA_GTO",
    "PVD_SINSA_INNO",
    "PVD_SINSA_IRFO",
    "PVD_SINSA_NIPP",
    "PVD_SINSA_SIP",
    "PVD_SINSA_TNTV",
    "PVD_SINSA_TREA",
    "PVD_SINSA_USA",
)
_KNOWN_BY_CODE: Dict[str, PvdPresetFund] = {item.fund_code: item for item in ALL_KNOWN_PVD_SUBFUNDS}
BBLAM_SINSA_FULL_20: Tuple[PvdPresetFund, ...] = tuple(_KNOWN_BY_CODE[c] for c in _FULL_20_ORDER)

_PVD_CODE_ALIASES: Dict[str, str] = {
    "SINSA_ASEN": "PVD_SINSA_ASEN",
    "SINSA_ASEAN": "PVD_SINSA_ASEN",
    "SINSA_ASEA": "PVD_SINSA_ASEN",
    "PVD_SINSA_ASEA": "PVD_SINSA_ASEN",
    "SINSA_CHIN": "PVD_SINSA_CHIN",
    "SINSA_CHINA": "PVD_SINSA_CHIN",
    "SINSA_NIPP": "PVD_SINSA_NIPP",
    "SINSA_NIPPON": "PVD_SINSA_NIPP",
    "SINSA_JAPAN": "PVD_SINSA_NIPP",
    "SINSA_JPN": "PVD_SINSA_NIPP",
    "SINSA_INNO": "PVD_SINSA_INNO",
    "SINSA_TECH": "PVD_SINSA_INNO",
    "SINSA_INFR": "PVD_SINSA_INFR",
    "SINSA_INFRA": "PVD_SINSA_INFR",
    "SINSA_GINF": "PVD_SINSA_GINF",
    "SINSA_GINFRA": "PVD_SINSA_GINF",
    "SINSA_VIET": "PVD_SINSA_VIET",
    "SINSA_VN": "PVD_SINSA_VIET",
    "SINSA_BHAR": "PVD_SINSA_BHAR",
    "SINSA_INDIA": "PVD_SINSA_BHAR",
    "SINSA_IND": "PVD_SINSA_BHAR",
    "SINSA_US": "PVD_SINSA_US",
    "SINSA_SP500": "PVD_SINSA_US",
    "SINSA_USA": "PVD_SINSA_USA",
    "SINSA_USAL": "PVD_SINSA_USAL",
    "SINSA_USALPHA": "PVD_SINSA_USAL",
    "SINSA_EQ": "PVD_SINSA_EQ",
    "SINSA_BEPVD": "PVD_SINSA_EQ",
    "SINSA5": "PVD_SINSA_EQ",
    "BEPVD": "PVD_SINSA_EQ",
    "BFPVD": "PVD_SINSA_FI",
    "BGOLD": "PVD_SINSA_GOLD",
    "SINSA_FTUR": "PVD_SINSA_FTUR",
    "SINSA_FUTURE": "PVD_SINSA_FTUR",
    "SINSA_IRFO": "PVD_SINSA_IRFO",
    "SINSA_SIP": "PVD_SINSA_SIP",
    "SINSA_TNTV": "PVD_SINSA_TNTV",
    "SINSA_TREA": "PVD_SINSA_TREA",
    "BTPVD": "PVD_SINSA_TREA",
    "SINSA_ESG": "PVD_SINSA_ESG",
    "SINSA_THAIESG": "PVD_SINSA_ESG",
    "SINSA_ASIAT": "PVD_SINSA_ASIAT",
    "SINSA_ATECH": "PVD_SINSA_ASIAT",
    "SINSA_SENIOR": "PVD_SINSA_SENIOR",
    "SINSA_MIX": "PVD_SINSA_SENIOR",
}

_PVD_TOKEN_EXPANSIONS: Dict[str, Tuple[str, ...]] = {
    "ASEN": ("ASEAN",),
    "ASEAN": ("ASEAN",),
    "CHIN": ("CHINE", "CHINA"),
    "CHINA": ("CHINE", "CHINA"),
    "GLOB": ("GLOBAL",),
    "INNO": ("INNOTECH",),
    "INFR": ("INFRA",),
    "GINF": ("GLOB-INFRA", "INFRA"),
    "NIPP": ("NIPPON",),
    "JPN": ("NIPPON", "JAPAN"),
    "JAPAN": ("NIPPON", "JAPAN"),
    "VIET": ("VIETNAM",),
    "VN": ("VIETNAM",),
    "BHAR": ("BHARATA",),
    "IND": ("BHARATA", "INDIA"),
    "INDIA": ("BHARATA", "INDIA"),
    "US": ("US", "USPASSIVE"),
    "USA": ("US", "USPASSIVE"),
    "SP500": ("S&P500", "SP500"),
    "CARE": ("BCARE", "CARE"),
    "FIX": ("FIXED",),
    "FI": ("FIXED",),
    "TREA": ("TREASURY",),
    "GOLD": ("GOLD",),
    "PROP": ("PROP",),
    "ESG": ("THAIESG", "ESG"),
    "SENIOR": ("SENIOR",),
}


def match_known_pvd_subfunds(query: str) -> List[PvdPresetFund]:
    """Match known BBLAM SINSA / PVD sub-funds by code, alias, proxy symbol, or display name."""
    raw = (query or "").strip().upper()
    if not raw:
        return []
    compact = re.sub(r"[\s-]+", "_", raw)
    stripped = re.sub(r"^PVD_", "", compact)

    matches: List[PvdPresetFund] = []
    seen: set[str] = set()

    alias_target = _PVD_CODE_ALIASES.get(compact) or _PVD_CODE_ALIASES.get(stripped)
    for item in ALL_KNOWN_PVD_SUBFUNDS:
        code_up = item.fund_code.upper()
        code_no_prefix = re.sub(r"^PVD_", "", code_up)
        proxy_up = (item.proxy_symbol or "").upper()
        disp_up = item.display_name.upper()
        is_hit = (
            (alias_target is not None and code_up == alias_target)
            or compact in code_up
            or stripped in code_no_prefix
            or (proxy_up and raw in proxy_up)
            or raw in disp_up
        )
        if is_hit and code_up not in seen:
            seen.add(code_up)
            matches.append(item)

    matches.sort(
        key=lambda item: (
            0 if (alias_target and item.fund_code.upper() == alias_target) else 1,
            0 if compact in (item.fund_code.upper(), re.sub(r"^PVD_", "", item.fund_code.upper())) else 1,
            item.fund_code,
        )
    )
    return matches


def expand_pvd_search_queries(query: str) -> List[str]:
    """Expand abbreviated bank PVD codes (e.g. SINSA_ASEN) into Finnomena search queries."""
    raw = (query or "").strip().upper()
    if not raw:
        return []

    is_sinsa = "SINSA" in raw or raw.startswith("BBL")
    cleaned = re.sub(r"^(?:PVD[_-]|SINSA[_-]?|PLAN[_-])+", "", raw).strip("_- ")
    tokens = [t for t in re.split(r"[_\-\s]+", cleaned) if t]

    candidates: List[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        t = term.strip()
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            candidates.append(t)

    for tok in tokens:
        expanded = _PVD_TOKEN_EXPANSIONS.get(tok, (tok,))
        for exp in expanded:
            if is_sinsa:
                _add(exp if exp.startswith("B-") or exp == "BCARE" else f"B-{exp}")
            _add(exp)

    if cleaned and cleaned != raw:
        _add(cleaned)

    return candidates

DEFAULT_ASSET_CLASS_VOL_PCT: Dict[str, Decimal] = {
    PvdAssetClass.EQUITY_GLOBAL: Decimal("14.5"),
    PvdAssetClass.EQUITY_US: Decimal("16.5"),
    PvdAssetClass.EQUITY_THEMATIC: Decimal("20.0"),
    PvdAssetClass.EQUITY_ASIA_EM: Decimal("17.0"),
    PvdAssetClass.EQUITY_TH: Decimal("15.0"),
    PvdAssetClass.FIXED_INCOME: Decimal("2.5"),
    PvdAssetClass.MONEY_MARKET: Decimal("0.5"),
    PvdAssetClass.GOLD: Decimal("13.5"),
    PvdAssetClass.REIT: Decimal("12.0"),
    PvdAssetClass.MIXED: Decimal("8.5"),
}

DEFAULT_ASSET_CLASS_SECTORS: Dict[str, Dict[str, Decimal]] = {
    PvdAssetClass.EQUITY_GLOBAL: {
        "Information Technology": Decimal("25.0"),
        "Financials": Decimal("18.0"),
        "Health Care": Decimal("14.0"),
        "Industrials": Decimal("12.0"),
        "Consumer Discretionary": Decimal("11.0"),
        "Consumer Staples": Decimal("8.0"),
        "Communication Services": Decimal("7.0"),
        "Energy": Decimal("5.0"),
    },
    PvdAssetClass.EQUITY_US: {
        "Information Technology": Decimal("31.0"),
        "Financials": Decimal("13.0"),
        "Health Care": Decimal("12.0"),
        "Consumer Discretionary": Decimal("10.0"),
        "Communication Services": Decimal("9.0"),
        "Industrials": Decimal("8.5"),
        "Consumer Staples": Decimal("6.0"),
        "Energy": Decimal("4.0"),
        "Utilities": Decimal("2.5"),
        "Real Estate": Decimal("2.0"),
        "Materials": Decimal("2.0"),
    },
    PvdAssetClass.EQUITY_THEMATIC: {
        "Information Technology": Decimal("45.0"),
        "Health Care": Decimal("20.0"),
        "Communication Services": Decimal("15.0"),
        "Consumer Discretionary": Decimal("12.0"),
        "Industrials": Decimal("8.0"),
    },
    PvdAssetClass.EQUITY_ASIA_EM: {
        "Information Technology": Decimal("30.0"),
        "Financials": Decimal("24.0"),
        "Consumer Discretionary": Decimal("16.0"),
        "Communication Services": Decimal("11.0"),
        "Industrials": Decimal("8.0"),
        "Materials": Decimal("6.0"),
        "Energy": Decimal("5.0"),
    },
    PvdAssetClass.EQUITY_TH: {
        "Financials": Decimal("26.0"),
        "Energy": Decimal("22.0"),
        "Communication Services": Decimal("16.0"),
        "Consumer Staples": Decimal("14.0"),
        "Industrials": Decimal("12.0"),
        "Real Estate": Decimal("10.0"),
    },
    PvdAssetClass.FIXED_INCOME: {"Fixed Income": Decimal("100.0")},
    PvdAssetClass.MONEY_MARKET: {"Cash": Decimal("100.0")},
    PvdAssetClass.GOLD: {"Gold": Decimal("100.0")},
    PvdAssetClass.REIT: {"Real Estate": Decimal("100.0")},
    PvdAssetClass.MIXED: {
        "Fixed Income": Decimal("50.0"),
        "Information Technology": Decimal("15.0"),
        "Financials": Decimal("12.0"),
        "Health Care": Decimal("8.0"),
        "Industrials": Decimal("8.0"),
        "Consumer Staples": Decimal("7.0"),
    },
}

DEFAULT_ASSET_CLASS_EXPENSE_RATIO_PCT: Dict[str, Decimal] = {
    PvdAssetClass.MONEY_MARKET: Decimal("0.30"),
    PvdAssetClass.FIXED_INCOME: Decimal("0.45"),
    PvdAssetClass.GOLD: Decimal("0.75"),
    PvdAssetClass.EQUITY_GLOBAL: Decimal("1.10"),
    PvdAssetClass.EQUITY_US: Decimal("1.00"),
    PvdAssetClass.EQUITY_TH: Decimal("1.25"),
    PvdAssetClass.EQUITY_ASIA_EM: Decimal("1.55"),
    PvdAssetClass.EQUITY_THEMATIC: Decimal("1.50"),
    PvdAssetClass.REIT: Decimal("1.35"),
    PvdAssetClass.MIXED: Decimal("1.05"),
}

# Total Expense Ratios (% p.a.) sourced from official BBLAM SINSA fund factsheets
KNOWN_PVD_EXPENSE_RATIO_PCT: Dict[str, Decimal] = {
    "PVD_SINSA1": Decimal("0.34"),
    "PVD_SINSA_ASEN": Decimal("2.05"),
    "PVD_SINSA_ASIA": Decimal("1.70"),
    "PVD_SINSA_BTP": Decimal("1.60"),
    "PVD_SINSA_CARE": Decimal("1.38"),
    "PVD_SINSA_CHIN": Decimal("1.57"),
    "PVD_SINSA_EQ": Decimal("0.85"),
    "PVD_SINSA_FI": Decimal("0.42"),
    "PVD_SINSA_FTUR": Decimal("1.92"),
    "PVD_SINSA_GINF": Decimal("1.28"),
    "PVD_SINSA_GLOB": Decimal("1.38"),
    "PVD_SINSA_GOLD": Decimal("0.79"),
    "PVD_SINSA_GTO": Decimal("1.26"),
    "PVD_SINSA_INNO": Decimal("1.42"),
    "PVD_SINSA_IRFO": Decimal("1.40"),
    "PVD_SINSA_NIPP": Decimal("1.79"),
    "PVD_SINSA_SIP": Decimal("1.59"),
    "PVD_SINSA_TNTV": Decimal("0.50"),
    "PVD_SINSA_TREA": Decimal("0.23"),
    "PVD_SINSA_USA": Decimal("1.61"),
}


def asset_class_bucket(asset_class: str) -> str:
    """Map granular PVD asset class to top-level SAA bucket ('equity', 'fixed', 'gold', 'mixed')."""
    ac = (asset_class or "").strip().upper()
    if ac in (PvdAssetClass.FIXED_INCOME, PvdAssetClass.MONEY_MARKET):
        return "fixed"
    if ac == PvdAssetClass.GOLD:
        return "gold"
    if ac == PvdAssetClass.MIXED:
        return "mixed"
    return "equity"


def infer_fx_hedge_mode(
    code: str,
    name: str = "",
    proxy_symbol: Optional[str] = None,
    asset_class: str = "",
) -> str:
    """Infer FX hedging mode from fund code, Thai/English name, proxy symbol, and asset class."""
    norm_code = (code or "").strip().upper()
    if norm_code in BBLAM_SINSA_PRESET_BY_CODE:
        return BBLAM_SINSA_PRESET_BY_CODE[norm_code].fx_hedged

    combined = f"{code or ''} {name or ''} {proxy_symbol or ''}".upper()
    if (
        "-UH" in combined
        or "UNHEDGED" in combined
        or "ไม่ป้องกันความเสี่ยง" in combined
        or "ไม่ป้องกัน" in combined
    ):
        return FxHedgeMode.UNHEDGED

    if (
        re.search(r"(?<![A-Z0-9])H(?![A-Z0-9])", combined) is not None
        and ("-H" in combined or "(H)" in combined)
    ) or "HEDGED" in combined or "ป้องกันความเสี่ยง" in combined:
        return FxHedgeMode.HEDGED

    ac = (asset_class or "").strip().upper()
    if ac in (PvdAssetClass.EQUITY_TH, PvdAssetClass.FIXED_INCOME, PvdAssetClass.MONEY_MARKET):
        if not any(kw in combined for kw in ("GLOBAL", "WORLD", "US", "USD", "FOREIGN", "ต่างประเทศ")):
            return FxHedgeMode.THB

    return FxHedgeMode.UNKNOWN


def _extract_equity_ratio_from_allocation(
    asset_allocation: Optional[Dict[str, Decimal]],
) -> Optional[Decimal]:
    if not asset_allocation:
        return None
    eq_val = Decimal("0")
    fi_val = Decimal("0")
    total_val = Decimal("0")
    for raw_k, raw_v in asset_allocation.items():
        if raw_v is None:
            continue
        val = Decimal(str(raw_v))
        if val <= Decimal("0"):
            continue
        total_val += val
        k = str(raw_k).strip().upper()
        if any(tok in k for tok in ("EQUITY", "STOCK", "หุ้น", "ตราสารทุน")):
            eq_val += val
        elif any(tok in k for tok in ("BOND", "FIXED", "CASH", "DEPOSIT", "MONEY", "ตราสารหนี้", "เงินสด", "เงินฝาก")):
            fi_val += val
    if total_val <= Decimal("0"):
        return None
    eq_ratio = eq_val / total_val
    fi_ratio = fi_val / total_val
    if Decimal("0.15") <= eq_ratio <= Decimal("0.85") and fi_ratio >= Decimal("0.15"):
        return eq_ratio.quantize(Decimal("0.01"))
    if fi_ratio >= Decimal("0.85") and eq_ratio < Decimal("0.15"):
        return Decimal("0")
    if eq_ratio >= Decimal("0.85"):
        return Decimal("1")
    return None


def infer_asset_class_and_region(
    query: str,
    asset_allocation: Optional[Dict[str, Decimal]] = None,
    sectors: Optional[Iterable[Tuple[str, Decimal]]] = None,
) -> Tuple[str, str, Optional[Decimal]]:
    """Infer (asset_class, region, equity_ratio_if_mixed) from fund name/code and look-through."""
    upper = (query or "").strip().upper()
    if upper in BBLAM_SINSA_PRESET_BY_CODE:
        p = BBLAM_SINSA_PRESET_BY_CODE[upper]
        return p.asset_class, p.region, None

    # 1. Explicit mixed/target-date allocation check
    eq_ratio = _extract_equity_ratio_from_allocation(asset_allocation)
    if eq_ratio is not None and Decimal("0.15") <= eq_ratio <= Decimal("0.85"):
        return PvdAssetClass.MIXED, "Global", eq_ratio

    # Check mixed keywords (e.g. MIX30, Balanced 50/50)
    if any(kw in upper for kw in ("MIX", "ผสม", "สมดุล", "BALANCED", "TARGET", "MULTI ASSET", "MULTI-ASSET")):
        # Try extracting explicit ratio like MIX30 or 30/70
        m_slash = re.search(r"(\d{1,2})\s*/\s*(\d{1,2})", upper)
        if m_slash:
            first_n = int(m_slash.group(1))
            second_n = int(m_slash.group(2))
            if first_n + second_n == 100 and 10 <= first_n <= 90:
                return PvdAssetClass.MIXED, "Global", (Decimal(first_n) / Decimal("100")).quantize(Decimal("0.01"))
        m_mix = re.search(r"MIX\s*[-_]?(\d{2})", upper)
        if m_mix:
            pct = int(m_mix.group(1))
            if 10 <= pct <= 90:
                return PvdAssetClass.MIXED, "Global", (Decimal(pct) / Decimal("100")).quantize(Decimal("0.01"))
        return PvdAssetClass.MIXED, "Global", eq_ratio or Decimal("0.50")

    # 2. Gold / Commodities
    if any(kw in upper for kw in ("GOLD", "ทองคำ", "ทอง")):
        return PvdAssetClass.GOLD, "Global", None

    # 3. Money Market / Treasury
    if any(kw in upper for kw in ("TREASURY", "BTPVD", "MONEY MARKET", "MMF", "ตลาดเงิน", "SINSA1", "CASH", "SHORT TERM")):
        return PvdAssetClass.MONEY_MARKET, "Thailand", None

    # 4. Fixed Income
    if any(kw in upper for kw in ("FIXED", "BFPVD", "TNTV", "ธนทวี", "พันธบัตร", "BOND", "INCOME", "ตราสารหนี้", "DEBT", "GOV")) and not any(
        eq_kw in upper for eq_kw in ("EQUITY", "DIV", "ปันผล", "JEPQ", "PREM")
    ):
        region = "Global" if any(g in upper for g in ("GLOBAL", "WORLD", "US", "ต่างประเทศ")) else "Thailand"
        return PvdAssetClass.FIXED_INCOME, region, None

    # 5. REIT / Property
    if any(kw in upper for kw in ("REIT", "IR-FOF", "PROP", "PROPERTY", "อสังหา", "INFRA", "โครงสร้างพื้นฐาน")):
        region = "Thailand" if any(t in upper for t in ("THAI", "ไทย")) else ("Asia" if "IR-FOF" in upper else "Global")
        return PvdAssetClass.REIT, region, None

    # 6. Thematic Equity (Tech, Nasdaq, Health Care, Innovation, Clean Energy, Robotics)
    if any(kw in upper for kw in ("TECH", "NASDAQ", "NDQ", "QQQ", "INNOV", "GTO", "AI", "SEMI", "ROBOT", "CYBER")):
        return PvdAssetClass.EQUITY_THEMATIC, "USA", None
    if any(kw in upper for kw in ("HEALTH", "CARE", "BIO", "PHARMA", "สุขภาพ", "การแพทย์", "FUTURE", "คนรุ่นใหม่", "B-SIP", "ยั่งยืน", "CLEAN")):
        return PvdAssetClass.EQUITY_THEMATIC, "Global", None

    # 7. US Equity
    if any(kw in upper for kw in ("S&P", "SP500", "S&P500", "USA", "US ", "-US", "US-", "IVV", "SPY", "สหรัฐ")):
        return PvdAssetClass.EQUITY_US, "USA", None

    # 8. Asia / EM / China / India / Vietnam / Japan
    if any(kw in upper for kw in ("ASIA", "ASEAN", "อาเซียน", "CHINA", "CHINESE", "INDIA", "VIETNAM", "VNEQ", "EMERGING", "เอเชีย", "จีน", "อินเดีย", "เวียดนาม")):
        if "CHINA" in upper or "จีน" in upper:
            return PvdAssetClass.EQUITY_ASIA_EM, "China", None
        if "INDIA" in upper or "อินเดีย" in upper:
            return PvdAssetClass.EQUITY_ASIA_EM, "India", None
        return PvdAssetClass.EQUITY_ASIA_EM, "Asia", None
    if any(kw in upper for kw in ("JAPAN", "NIKKEI", "TOPIX", "ญี่ปุ่น")):
        return PvdAssetClass.EQUITY_ASIA_EM, "Japan", None
    if any(kw in upper for kw in ("EUROPE", "EURO", "ยุโรป")):
        return PvdAssetClass.EQUITY_GLOBAL, "Europe", None

    # 9. Thai Equity
    if any(kw in upper for kw in ("THAI", "SET50", "SET100", "หุ้นไทย", "BTP", "BEPVD", "ไทย")) and "THAIESG" not in upper:
        return PvdAssetClass.EQUITY_TH, "Thailand", None
    if "THAIESG" in upper:
        return PvdAssetClass.EQUITY_TH, "Thailand", None

    # 10. Pure fixed income fallback from allocation
    if eq_ratio == Decimal("0"):
        return PvdAssetClass.FIXED_INCOME, "Thailand", None

    # 11. Sector concentration heuristic
    if sectors:
        sector_list = list(sectors)
        for sec_name, pct in sector_list:
            if pct >= Decimal("45") and any(k in sec_name.upper() for k in ("TECH", "HEALTH")):
                return PvdAssetClass.EQUITY_THEMATIC, "Global", None

    return PvdAssetClass.EQUITY_GLOBAL, "Global", None


def parse_bulk_fund_lines(raw_text: str) -> List[Tuple[str, str]]:
    """Parse newline-separated bank PVD fund lines into (fund_code, display_name) pairs.

    Supports formats like:
    - `CODE | Display Name`
    - `CODE, Display Name`
    - `CODE\\tDisplay Name`
    - `Display Name or Code`
    """
    results: List[Tuple[str, str]] = []
    seen_codes: set[str] = set()
    for raw_line in (raw_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip leading bullet or numbering (e.g. "1. ", "- ", "* ")
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line:
            continue

        parts = [p.strip() for p in re.split(r"[|\t,]+", line, maxsplit=1) if p.strip()]
        if len(parts) >= 2:
            raw_code, raw_name = parts[0], parts[1]
        else:
            raw_code, raw_name = parts[0], parts[0]

        code = re.sub(r"\s+", "_", raw_code.strip().upper())
        code = re.sub(r"[^A-Z0-9_.\-&]", "", code)
        if not code:
            continue
        if code in seen_codes:
            continue
        seen_codes.add(code)
        results.append((code, raw_name.strip() or code))
    return results
