"""PVD Symbol Mapper for BBLAM Provident Funds.

Translates internal PVD fund identifiers (e.g. from port_b9daad statements)
into publicly tradable Thai Mutual Fund symbols or underlying master representations.
"""
from __future__ import annotations

from typing import Tuple

_PVD_TO_MUTUAL_FUND_MAP: dict[str, str] = {
    "PVD_SINSA_GLOB": "B-GLOBAL",
    "PVD_SINSA_CARE": "BCARE",
    "PVD_SINSA_ASIA": "B-ASIA",
    "PVD_SINSA_GTO": "B-GTO",
    "PVD_SINSA_BTP": "BTP",
    "PVD_SINSA_GOLD": "BGOLD",
    "PVD_SINSA_FI": "BFPVD",
    "PVD_SINSA1": "B-TREASURY",
    "PVD_SINSA_ASEN": "B-ASEAN",
    "PVD_SINSA_CHIN": "B-CHINE-EQ",
    "PVD_SINSA_NIPP": "B-NIPPON",
    "PVD_SINSA_INNO": "B-INNOTECH",
    "PVD_SINSA_INFR": "B-INFRA",
    "PVD_SINSA_GINF": "B-GLOB-INFRA",
    "PVD_SINSA_VIET": "B-VIETNAM",
    "PVD_SINSA_BHAR": "B-BHARATA",
    "PVD_SINSA_US": "B-USPASSIVE",
    "PVD_SINSA_USAL": "B-USALPHA",
    "PVD_SINSA_EQ": "BEPVD",
    "PVD_SINSA_ESG": "B-TOP-THAIESG",
    "PVD_SINSA_ASIAT": "B-ASIATECH",
    "PVD_SINSA_SENIOR": "B-SENIOR",
    "PVD_SINSA_FTUR": "B-FUTURE",
    "PVD_SINSA_IRFO": "B-IR-FOF",
    "PVD_SINSA_SIP": "B-SIP",
    "PVD_SINSA_TNTV": "B-TNTV",
    "PVD_SINSA_TREA": "BTPVD",
    "PVD_SINSA_USA": "B-USALPHA",
}


def is_pvd_symbol(symbol: str) -> bool:
    """Check if symbol corresponds to a known PVD scheme code."""
    norm = symbol.strip().upper()
    return norm.startswith("PVD_") or norm in _PVD_TO_MUTUAL_FUND_MAP


def resolve_pvd_symbol(symbol: str) -> Tuple[str, bool]:
    """Resolve PVD symbol to underlying Thai mutual fund symbol.
    
    Returns (resolved_symbol, is_pvd_mapped).
    If symbol is not a PVD identifier, returns (symbol, False).
    """
    clean = symbol.strip().upper()
    if clean in _PVD_TO_MUTUAL_FUND_MAP:
        return _PVD_TO_MUTUAL_FUND_MAP[clean], True
    return clean, False
