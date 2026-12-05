"""Compatibility re-export of pure sector universe from application.macro.sector_rotation_universe."""
from application.macro.sector_rotation_universe import (
    BENCHMARK,
    SECTOR_TICKERS,
    UNIVERSE_VERSION,
    _SECTOR_DISPLAY_NAMES,
    sector_name,
)

__all__ = [
    "UNIVERSE_VERSION",
    "BENCHMARK",
    "SECTOR_TICKERS",
    "sector_name",
]
