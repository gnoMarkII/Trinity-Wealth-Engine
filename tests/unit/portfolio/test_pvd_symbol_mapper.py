import pytest
from tools.portfolio.adapters.thai_fund.pvd_symbol_mapper import (
    resolve_pvd_symbol,
)


def test_resolve_pvd_symbol():
    resolved, is_mapped = resolve_pvd_symbol("PVD_SINSA_GLOB")
    assert is_mapped is True
    assert resolved == "B-GLOBAL"

    resolved, is_mapped = resolve_pvd_symbol("PVD_SINSA_CARE")
    assert is_mapped is True
    assert resolved == "BCARE"

    resolved, is_mapped = resolve_pvd_symbol("PVD_SINSA_BTP")
    assert is_mapped is True
    assert resolved == "BTP"

    resolved, is_mapped = resolve_pvd_symbol("SCBS&P500E")
    assert is_mapped is False
    assert resolved == "SCBS&P500E"
