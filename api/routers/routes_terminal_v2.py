"""FastAPI Inbound Router for Terminal V2 Market Data (/api/v2/market/...).

Exposes keyless market data and institutional data engine endpoints backed by
Terminal V2 Hexagonal Architecture.
Completely decoupled from legacy V1 routes.
"""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status

from api.auth import require_session

from api.schemas.terminal_v2_schemas import (
    MarketBreadthResponse,
    MarketValuationResponse,
    OptionsChainResponse,
    OptionsMaxPainResponse,
    CryptoMacroLiquidityResponse,
    ThaiFundFlowResponse,
    ThaiPublicDebtResponse,
    ThaiRetailGoldResponse,
    ThaiYieldCurveResponse,
    TreasuryYieldCurveResponse,
    UsNationalDebtResponse,
    from_domain_breadth,
    from_domain_crypto_liquidity,
    from_domain_debt,
    from_domain_flow,
    from_domain_gold,
    from_domain_max_pain,
    from_domain_options_chain,
    from_domain_public_debt,
    from_domain_thai_yield_curve,
    from_domain_valuation,
    from_domain_yield_curve,
    FinancialStressResponse,
    GlobalPolicyRatesResponse,
    MetalsCotResponse,
    NasdaqConsensusResponse,
    map_bis_rates_to_response,
    map_cot_to_response,
    map_fsi_to_response,
    map_nasdaq_to_response,
    AuctionDemandSnapshotSchema,
    CommodityVolSnapshotSchema,
    NewsDiscoverySnapshotSchema,
    map_auction_demand_to_schema,
    map_commodity_vol_to_schema,
    map_news_discovery_to_schema,
)
from api.dependencies import (
    get_terminal_data_service,
    get_terminal_service,
)
from tools.market.terminal_v2.domain.errors import (
    DataUnavailableError,
    ProviderError,
)
from tools.market.terminal_v2.domain.models import OptionsChainSnapshot
from tools.market.terminal_v2.ports.driving_ports import (
    MarketTerminalServicePort,
    TerminalDataServicePort,
)

router = APIRouter(
    prefix="/api/v2/market",
    tags=["Terminal V2 Market Data"],
    dependencies=[Depends(require_session)],
)


# ============================================================================
# Phase 1 Routes
# ============================================================================

@router.get(
    "/thailand/flow",
    response_model=ThaiFundFlowResponse,
    summary="Fetch 4-investor-type daily net trading flow on SET/mai",
)
def get_thai_investor_flow(
    market: str = Query("SET", description="SET or mai"),
    service: MarketTerminalServicePort = Depends(get_terminal_service),
):
    try:
        domain_flow = service.get_investor_flow(market=market)
        return from_domain_flow(domain_flow)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/thailand/gold",
    response_model=ThaiRetailGoldResponse,
    summary="Fetch official Thai retail gold prices from Gold Traders Association",
)
def get_thai_retail_gold(
    service: MarketTerminalServicePort = Depends(get_terminal_service),
):
    try:
        domain_gold = service.get_retail_gold()
        return from_domain_gold(domain_gold)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/thailand/valuation",
    response_model=MarketValuationResponse,
    summary="Fetch venue aggregate valuation multiples from Settrade",
)
def get_market_valuation(
    market: str = Query("SET", description="SET or mai"),
    service: MarketTerminalServicePort = Depends(get_terminal_service),
):
    try:
        domain_val = service.get_market_valuation(market=market)
        return from_domain_valuation(domain_val)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/thailand/breadth",
    response_model=MarketBreadthResponse,
    summary="Fetch market breadth (gainers/losers/unchanged) from Settrade",
)
def get_market_breadth(
    market: str = Query("SET", description="SET or mai"),
    service: MarketTerminalServicePort = Depends(get_terminal_service),
):
    try:
        domain_breadth = service.get_market_breadth(market=market)
        return from_domain_breadth(domain_breadth)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


# ============================================================================
# Phase 2 Routes (Institutional Data Engine)
# ============================================================================

@router.get(
    "/equity/options/{symbol}",
    response_model=OptionsChainResponse,
    summary="Fetch delayed listed equity options chain from Yahoo Finance",
)
def get_equity_options_chain(
    symbol: str,
    expiry: Optional[str] = Query(None, description="Filter for specific expiry ISO YYYY-MM-DD"),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        chain = service.get_options_chain(symbol)
        if expiry:
            filtered_contracts = tuple(c for c in chain.contracts if c.expiry == expiry.strip())
            chain = OptionsChainSnapshot(
                underlying=chain.underlying,
                underlying_price=chain.underlying_price,
                iv30_decimal=chain.iv30_decimal,
                delay_minutes=chain.delay_minutes,
                contracts=filtered_contracts,
                fetched_at=chain.fetched_at,
                source=chain.source,
                is_stale=chain.is_stale,
                stale_reason=chain.stale_reason,
            )
        return from_domain_options_chain(chain)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/equity/max-pain/{symbol}",
    response_model=OptionsMaxPainResponse,
    summary="Calculate analytical Max Pain strike for a specific or nearest expiry",
)
def get_equity_max_pain(
    symbol: str,
    expiry: Optional[str] = Query(None, description="Expiry ISO YYYY-MM-DD (defaults to nearest)"),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        res = service.get_options_max_pain(symbol=symbol, expiry=expiry)
        return from_domain_max_pain(res)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/macro/treasury/yield-curve",
    response_model=TreasuryYieldCurveResponse,
    summary="Fetch US Treasury par yield curve and spreads from Treasury.gov",
)
def get_treasury_yield_curve(
    month: Optional[str] = Query(None, description="Observation month YYYYMM (defaults to current)"),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        yc = service.get_treasury_yield_curve(month_yyyymm=month)
        return from_domain_yield_curve(yc)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/macro/treasury/debt",
    response_model=List[UsNationalDebtResponse],
    summary="Fetch daily close Debt to the Penny snapshots from US Treasury",
)
def get_treasury_debt(
    limit: int = Query(5, ge=1, le=30),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        debt_snapshots = service.get_treasury_debt(limit=limit)
        return [from_domain_debt(d) for d in debt_snapshots]
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/thailand/public-debt",
    response_model=ThaiPublicDebtResponse,
    summary="Fetch monthly Thai public debt to GDP ratio and components from MOF Thailand",
)
def get_thai_public_debt(
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        debt = service.get_thai_public_debt()
        return from_domain_public_debt(debt)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/thailand/yield-curve",
    response_model=ThaiYieldCurveResponse,
    summary="Fetch Thai Government Bond Model Yield Curve from ThaiBMA",
)
def get_thai_yield_curve(
    date: Optional[str] = Query(None, description="Observation date ISO YYYY-MM-DD (defaults to latest)"),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        curve = service.get_thai_yield_curve(as_of_date=date)
        return from_domain_thai_yield_curve(curve)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/macro/crypto-liquidity",
    response_model=CryptoMacroLiquidityResponse,
    summary="Fetch synthesized Level 1 Crypto Macro Liquidity & Risk Appetite proxy",
)
def get_crypto_macro_liquidity(
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        snap = service.get_crypto_macro_liquidity()
        return from_domain_crypto_liquidity(snap)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))



# ============================================================================
# Phase 3 Endpoints (Macro Risk, Metals COT, Policy Rates, Nasdaq Consensus)
# ============================================================================

@router.get(
    "/macro/financial-stress",
    response_model=FinancialStressResponse,
    summary="Fetch US OFR Financial Stress Index with 5 categories and T-2 lag",
)
def get_financial_stress(
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        snap = service.get_financial_stress()
        return map_fsi_to_response(snap)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/commodities/metals/cot",
    response_model=MetalsCotResponse,
    summary="Fetch CFTC Disaggregated COT positioning for metals (gold, silver, etc.)",
)
def get_metals_cot(
    commodity: str = Query("gold", description="Metal name: gold, silver, copper, platinum"),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        snap = service.get_metals_cot(commodity=commodity)
        return map_cot_to_response(snap)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/macro/global-policy-rates",
    response_model=GlobalPolicyRatesResponse,
    summary="Fetch BIS central bank policy rates across 13 countries with rate spreads",
)
def get_global_policy_rates(
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        snap = service.get_global_policy_rates()
        return map_bis_rates_to_response(snap)
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/equity/consensus/{symbol}",
    response_model=NasdaqConsensusResponse,
    summary="Fetch earnings surprise history and analyst ratings from Yahoo Finance",
)
def get_nasdaq_consensus(
    symbol: str,
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        snap = service.get_nasdaq_consensus(symbol=symbol)
        return map_nasdaq_to_response(snap)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


# ============================================================================
# Phase 4 Endpoints (Commodity Vol, Treasury Demand, SEC Facts & Form 4, News)
# ============================================================================

@router.get(
    "/commodities/volatility",
    response_model=List[CommodityVolSnapshotSchema],
    summary="Fetch Cboe 30-day commodity volatility indices (GVZ, VXSLV, OVX) with 52-week percentiles",
)
def get_commodity_volatility(
    symbol: Optional[str] = Query(None, description="Optional symbol filter: GVZ, VXSLV, OVX"),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        if symbol:
            snap = service.get_commodity_volatility(symbol.strip().upper())
            return [map_commodity_vol_to_schema(snap)]
        snaps = service.get_all_commodity_volatilities()
        return [map_commodity_vol_to_schema(s) for s in snaps]
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/macro/treasury/auction-demand",
    response_model=AuctionDemandSnapshotSchema,
    summary="Fetch latest US Treasury auction demand metrics and moving average of prior 8 completed auctions",
)
def get_treasury_auction_demand(
    security_type: str = Query(..., description="Security type (e.g. Note, Bill, Bond)"),
    security_term: str = Query(..., description="Security term (e.g. 10-Year, 13-Week)"),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        snap = service.get_auction_demand_summary(
            security_type=security_type.strip(),
            security_term=security_term.strip(),
        )
        return map_auction_demand_to_schema(snap)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


@router.get(
    "/equity/news/{symbol}",
    response_model=NewsDiscoverySnapshotSchema,
    summary="Fetch normalized RSS news discovery candidates for equity symbol",
)
def get_equity_news_discovery(
    symbol: str,
    limit: int = Query(15, ge=1, le=30, description="Max news items to return"),
    service: TerminalDataServicePort = Depends(get_terminal_data_service),
):
    try:
        snap = service.get_ticker_news_discovery(symbol=symbol.strip().upper(), limit=limit)
        return map_news_discovery_to_schema(snap)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except DataUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except ProviderError as exc:
        code = exc.status_code or status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=code, detail=str(exc))


