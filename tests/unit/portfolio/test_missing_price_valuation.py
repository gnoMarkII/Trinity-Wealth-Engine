"""A9: holdings without a current price are flagged, never silently valued at 0."""
from api.schemas.portfolio import ActualPortfolioStateDTO
from tools.portfolio.domain.calculations import recalc_all
from tools.portfolio.domain.models import Holding, PortfolioState


def _state(*holdings):
    state = PortfolioState(last_updated="2026-12-17T00:00:00", holdings=list(holdings))
    state.fx_rates["USDTHB"] = 35.0
    return state


def test_unpriced_holding_is_flagged_and_listed_in_summary():
    priced = Holding(symbol="PTT", asset_type="Stock", units=100, avg_cost_thb=30, current_price_thb=35)
    unpriced = Holding(symbol="NOPX", asset_type="Stock", units=10, avg_cost_thb=50, current_price_thb=None)
    state = _state(priced, unpriced)

    recalc_all(state)

    assert unpriced.valuation_status == "MISSING_PRICE"
    assert unpriced.market_value_thb == 0.0
    assert priced.valuation_status is None
    assert state.summary.missing_price_symbols == ["NOPX"]
    assert state.summary.total_value_thb == 3500.0


def test_flag_clears_once_price_arrives():
    h = Holding(symbol="NOPX", asset_type="Stock", units=10, avg_cost_thb=50, current_price_thb=None)
    state = _state(h)
    recalc_all(state)
    assert state.summary.missing_price_symbols == ["NOPX"]

    h.current_price_thb = 60
    recalc_all(state)

    assert h.valuation_status is None
    assert h.market_value_thb == 600.0
    assert state.summary.missing_price_symbols == []


def test_zero_unit_or_archived_holdings_are_not_flagged():
    empty = Holding(symbol="ZERO", asset_type="Stock", units=0, avg_cost_thb=10)
    archived = Holding(symbol="OLD", asset_type="Stock", units=5, avg_cost_thb=10, status="archived")
    state = _state(empty, archived)

    recalc_all(state)

    assert empty.valuation_status is None
    assert archived.valuation_status is None
    assert state.summary.missing_price_symbols == []


def test_flag_reaches_api_dto():
    state = _state(Holding(symbol="NOPX", asset_type="Stock", units=10, avg_cost_thb=50))
    recalc_all(state)

    dto = ActualPortfolioStateDTO.model_validate(state.model_dump(exclude_none=True))

    assert dto.summary.missing_price_symbols == ["NOPX"]
    assert dto.holdings[0].valuation_status == "MISSING_PRICE"
