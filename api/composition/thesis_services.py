"""Services for theses, their catalysts and the morning review."""
from functools import lru_cache
from typing import Dict

from api.composition.entrance import wiring
from core.portfolio.security_identity import bare_symbol


def get_thesis_service():
    """Dependency provider for ThesisApplicationService."""
    from application.thesis.thesis_service import ThesisApplicationService
    from tools.thesis.thesis_file_store import ThesisFileStore
    from api.db.adapters import SqliteEnteredFigureRepositoryAdapter, SqliteThesisExceptionRepositoryAdapter
    from tools.thesis.market_observation_adapter import VaultMarketObservationAdapter
    from tools.thesis.quarter_figure_adapter import QuarterFigureAdapter
    from decimal import Decimal
    from core.portfolio_advisory.guardrails import native_prices_by_symbol
    from tools.portfolio.core import get_structured_portfolio_state

    def _holding_prices() -> Dict[str, Decimal]:
        return native_prices_by_symbol(get_structured_portfolio_state(refresh_prices=False).holdings or [])

    return ThesisApplicationService(
        store=ThesisFileStore(),
        exception_store=SqliteThesisExceptionRepositoryAdapter(),
        market_observer=VaultMarketObservationAdapter(holding_prices=_holding_prices),
        quarter_figures=QuarterFigureAdapter(
            saved_statements=wiring()._read_offline_cached_financials,
            fetch_statements=lambda ticker, market: wiring().get_financials_service().get_financial_statements(ticker, market),
            entered=SqliteEnteredFigureRepositoryAdapter(),
        ),
        results_days=wiring().get_equity_analyst_service(),
    )


def get_thesis_synthesis_service():
    """Dependency provider for ThesisSynthesisApplicationService."""
    from core.equity_analytics.analysis_view import AnalysisView
    from application.thesis.thesis_synthesis_service import ThesisSynthesisApplicationService
    from tools.portfolio.adapters.advisory_vault_adapter import EquitySidecarAdapter
    from tools.portfolio.core import get_structured_portfolio_state
    from typing import Optional

    vault_path = wiring()._get_vault_path()
    sidecar_adapter = EquitySidecarAdapter(vault_path=vault_path)

    def _sidecar_reader(ticker: str) -> Optional[AnalysisView]:
        sidecars = sidecar_adapter.get_all_equity_sidecars()
        clean = ticker.strip().upper()
        return sidecars.get(clean) or sidecars.get(bare_symbol(clean))

    def _earnings_date_reader(ticker: str) -> Optional[str]:
        context = wiring().get_equity_analyst_service().get_context(ticker)
        # A saved answer can be older than the results; a day that has passed is not the next one.
        return context["next_earnings_date"] if context["days_to_earnings"] is not None else None

    return ThesisSynthesisApplicationService(
        thesis_service=wiring().get_thesis_service(),
        sidecar_reader=_sidecar_reader,
        earnings_date_reader=_earnings_date_reader,
        portfolio_reader=lambda portfolio_id="default", refresh_prices=False: get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=refresh_prices
        ),
    )


def get_pm_review_service():
    """Dependency provider for PMReviewApplicationService (Chapters 6, 8, 9, 10)."""
    from application.manager.pm_review_service import PMReviewApplicationService
    from api.db.adapters import SqlitePMReviewSignoffRepositoryAdapter
    from tools.portfolio.core import get_structured_portfolio_state
    portfolio_application = wiring().get_portfolio_application()

    def _macro_reader():
        try:
            macro_svc = wiring().get_macro_service()
            dash = macro_svc.dashboard()
            if isinstance(dash, dict):
                by_id = {}
                indicators_list = dash.get("dashboard_indicators", [])
                if isinstance(indicators_list, list):
                    for item in indicators_list:
                        if isinstance(item, dict):
                            i_id = item.get("indicator_id") or item.get("observable_id")
                            if i_id:
                                by_id[i_id] = item.get("value")
                if not by_id and isinstance(dash.get("indicators"), dict):
                    by_id = dash["indicators"]

                strat = dash.get("strategy", {}) or {}
                regime = (
                    dash.get("overall_regime")
                    or strat.get("regime_label")
                    or strat.get("macro_regime_label")
                    or "Unavailable"
                )
                shift_risk = (
                    dash.get("regime_shift_risk")
                    or strat.get("regime_shift_risk")
                    or "Unavailable"
                )

                # Helper for selecting first non-None value (preserving valid 0.0)
                def _first_non_none(*vals):
                    for v in vals:
                        if v is not None:
                            return v
                    return None

                # Map OFR Stress Index (canonical: obs_ofr_financial_stress)
                ofr_stress = _first_non_none(
                    by_id.get("obs_ofr_financial_stress"),
                    by_id.get("ofr_stress_index"),
                    by_id.get("ofr_financial_stress_index"),
                )

                # Map 10Y-2Y Yield Spread (canonical: obs_ust_10y_yield, obs_ust_2y_yield)
                spread_bps = _first_non_none(
                    by_id.get("yield_spread_10y_2y_bps"),
                    by_id.get("yield_spread_10y_2y"),
                )
                if spread_bps is None:
                    y10 = by_id.get("obs_ust_10y_yield")
                    y2 = by_id.get("obs_ust_2y_yield")
                    if y10 is not None and y2 is not None:
                        try:
                            from decimal import Decimal
                            spread_bps = float((Decimal(str(y10)) - Decimal(str(y2))) * Decimal("100"))
                        except Exception:
                            spread_bps = None

                return {
                    "yield_spread_10y_2y_bps": float(spread_bps) if spread_bps is not None else None,
                    "yield_spread_24h_change_bps": float(by_id["yield_spread_24h_change_bps"]) if by_id.get("yield_spread_24h_change_bps") is not None else None,
                    "ofr_stress_index": float(ofr_stress) if ofr_stress is not None else None,
                    "macro_regime_label": regime,
                    "regime_shift_risk": shift_risk,
                }
        except Exception:
            pass
        return {}

    return PMReviewApplicationService(
        signoff_repo=SqlitePMReviewSignoffRepositoryAdapter(),
        thesis_service=wiring().get_thesis_service(),
        portfolio_reader=lambda portfolio_id="default", refresh_prices=False: get_structured_portfolio_state(
            portfolio_id=portfolio_id, refresh_prices=refresh_prices
        ),
        performance_reader=lambda days=5, portfolio_id="default", as_of_utc=None: portfolio_application.performance_service.get_structured_performance_history(
            days=days, portfolio_id=portfolio_id, as_of_utc=as_of_utc
        ),
        advisory_reader=lambda portfolio_id="default": wiring().get_portfolio_advisory_service().get_portfolio_advisory(
            portfolio_id=portfolio_id, refresh_prices=False
        ),
        macro_reader=_macro_reader,
        macro_vintage_service=wiring().get_macro_vintage_service(),
        catalyst_service=wiring().get_catalyst_service(),
        routine_monitor_service=wiring().get_routine_monitor_service(),
    )


@lru_cache(maxsize=1)
def get_catalyst_service():
    """Dependency provider for CatalystApplicationService (Chapter 7)."""
    from application.thesis.catalyst_service import CatalystApplicationService
    from api.db.adapters import SqliteInstitutionalLedgerRepositoryAdapter
    return CatalystApplicationService(ledger_repository=SqliteInstitutionalLedgerRepositoryAdapter())
